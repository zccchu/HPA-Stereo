"""Train or evaluate the WHU HPA-Stereo model."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from hpa.data import WHUPairs, training_set
from hpa.network import build_stereo
from hpa.optimization import make_optimizer
from hpa.settings import BEST, DEFAULT, load_settings, restore_weights


@torch.no_grad()
def validate(net, cfg, rank, world):
    test = cfg.TEST
    data = WHUPairs(root=cfg.DATASETS.WHU_ROOT, split="test")
    subset = torch.utils.data.Subset(data, range(rank, len(data), world))
    net.eval()
    thresholds = test.EVAL_THRESH[0]
    keys = ["epe", "rmse", "median_epe", "p95_epe", "d1_pct"] + [
        f"bad_{t}_pct" for t in thresholds
    ]
    sums = torch.zeros(len(keys) + 1, device=net.device, dtype=torch.float64)
    for batch in DataLoader(
        subset, batch_size=1, num_workers=cfg.DATALOADER.NUM_WORKERS
    ):
        pred = net(batch)["disp"]
        gt = batch["disp"].to(net.device)
        valid = (gt >= test.EVAL_MIN_DISP[0]) & (gt < test.EVAL_MAX_DISP[0])
        if test.EVAL_ONLY_VALID[0]:
            valid &= batch["valid"].to(net.device)
        err = (pred - gt).abs()[valid]
        if not err.numel():
            continue
        d1 = (err > 3) & (err / gt[valid].abs().clamp_min(1e-6) > 0.05)
        sums += torch.stack(
            [
                err.mean(),
                err.square().mean().sqrt(),
                err.quantile(0.5),
                err.quantile(0.95),
                100 * d1.float().mean(),
                *[100 * (err > float(t)).float().mean() for t in thresholds],
                err.new_tensor(1.0),
            ]
        )
    if world > 1:
        dist.all_reduce(sums)
    if not sums[-1]:
        raise ValueError("No valid WHU test disparities")
    return dict(zip(keys, (sums[:-1] / sums[-1]).tolist()))


def run_whu(args, cfg, device, rank, world):
    seed = cfg.SEED + rank
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = cfg.CUDNN_BENCHMARK
    net, objective = build_stereo(cfg)
    net.to(device)
    objective.to(device)
    state = {}
    if args.weights or args.resume or args.eval_only:
        weights = args.weights or args.resume or BEST
        state = restore_weights(net, weights)
        if not rank:
            print("Loaded", weights, "step", state.get("step"))
    if args.eval_only:
        result = validate(net, cfg, rank, world)
        if not rank:
            print(json.dumps(result))
        return
    solver = cfg.SOLVER
    if solver.IMS_PER_BATCH % world or solver.IMS_PER_BATCH < world:
        raise ValueError("Global batch size must be divisible by world size")
    dataset = training_set(cfg)
    sampler = DistributedSampler(dataset) if world > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=solver.IMS_PER_BATCH // world,
        sampler=sampler,
        drop_last=True,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    if not len(loader):
        raise ValueError("Not enough WHU training pairs for one batch")
    opt = make_optimizer(net, cfg)
    step = epoch = offset = 0
    best = float("inf")
    if args.resume:
        if "optimizer" not in state:
            raise ValueError("Use --weights for model-only files")
        step = state["step"]
        epoch = state["epoch"]
        offset = state.get("next_batch", 0)
        best = state.get("best_val_epe", best)
        if step >= solver.MAX_ITER:
            raise ValueError("Checkpoint has already reached MAX_ITER")
        opt.load_state_dict(state["optimizer"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        solver.BASE_LR,
        solver.MAX_ITER + 100,
        pct_start=0.05,
        cycle_momentum=False,
        anneal_strategy="cos",
        last_epoch=step - 1 if step else -1,
    )
    if (
        args.resume
        and "scheduler" in state
        and state["scheduler"]["total_steps"] == solver.MAX_ITER + 100
    ):
        schedule.load_state_dict(state["scheduler"])
        for g, lr in zip(opt.param_groups, schedule.get_last_lr()):
            g["lr"] = lr
    del state
    model = (
        DistributedDataParallel(
            net,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
        if world > 1
        else net
    )
    if not rank:
        from torch.utils.tensorboard import SummaryWriter

        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "whu.yaml").write_text(cfg.dump(), encoding="utf8")
        writer = SummaryWriter(str(args.output))

    def record(split, metrics):
        row = dict(step=step, epoch=epoch, split=split, **metrics)
        with (args.output / "metrics.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(row), file=f)
        for key, value in metrics.items():
            writer.add_scalar(f"{split}/{key}", value, step)
        if step % 10 == 0 or step == 1 or split == "test" or step == solver.MAX_ITER:
            print(row, flush=True)

    while step < solver.MAX_ITER:
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        for index, batch in enumerate(loader):
            if index < offset:
                continue
            opt.zero_grad(set_to_none=True)
            terms = objective(model(batch), batch, log=True)
            loss = sum(
                v * objective.weight_dict[k]
                for k, v in terms.items()
                if k in objective.weight_dict
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), solver.GRAD_CLIP, error_if_nonfinite=True
            )
            opt.step()
            schedule.step()
            step += 1
            if not rank:
                record(
                    "train",
                    dict(
                        loss=loss.item(),
                        lr=schedule.get_last_lr()[0],
                        **{
                            k: v.item()
                            for k, v in terms.items()
                            if k in objective.weight_dict
                        },
                    ),
                )
            improved = False
            if cfg.TEST.EVAL_PERIOD and step % cfg.TEST.EVAL_PERIOD == 0:
                metrics = validate(net, cfg, rank, world)
                model.train()
                if not rank:
                    record("test", metrics)
                improved = metrics["epe"] < best
                best = min(best, metrics["epe"])
            if not rank:
                targets = []
                if improved and cfg.TEST.SAVE_BEST_CHECKPOINT:
                    targets.append("checkpoint_best.pth")
                if step == solver.MAX_ITER or (
                    solver.CHECKPOINT_PERIOD and step % solver.CHECKPOINT_PERIOD == 0
                ):
                    targets.append(f"step_{step:06d}.pth")
                if step == solver.MAX_ITER or (
                    solver.LATEST_CHECKPOINT_PERIOD
                    and step % solver.LATEST_CHECKPOINT_PERIOD == 0
                ):
                    targets.append("checkpoint_latest.pth")
                for filename in targets:
                    tmp = args.output / (filename + ".tmp")
                    torch.save(
                        dict(
                            model=net.state_dict(),
                            optimizer=opt.state_dict(),
                            scheduler=schedule.state_dict(),
                            step=step,
                            epoch=epoch,
                            next_batch=index + 1,
                            best_val_epe=best,
                        ),
                        tmp,
                    )
                    tmp.replace(args.output / filename)
            if step >= solver.MAX_ITER:
                break
        epoch += 1
        offset = 0
    if not rank:
        writer.close()


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--root")
    parser.add_argument("--output", type=Path, default=Path("runs/whu"))
    parser.add_argument("--eval-only", action="store_true")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--weights")
    start.add_argument("--resume")
    start.add_argument("--scratch", action="store_true")
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not (args.weights or args.resume or args.scratch or args.eval_only):
        parser.error("Choose --weights PATH, --resume PATH or --scratch")
    if args.scratch and args.eval_only:
        parser.error("--scratch cannot be evaluated")
    cfg = load_settings(
        args.config, (["DATASETS.WHU_ROOT", args.root] if args.root else []) + args.opts
    )
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group(
            "nccl" if device.type == "cuda" and dist.is_nccl_available() else "gloo"
        )
    try:
        run_whu(args, cfg, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    launch()
