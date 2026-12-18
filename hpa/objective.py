import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class StereoObjective(nn.Module):
    """This class computes the loss for disparity proposal extraction.
    The process happens in two steps:
        1) we compute a one-to-one matching between ground truth disparities and the outputs of the model
        2) we supervise each output to be closer to the ground truth disparity it was matched to

    Note: to avoid trivial solution, we add a prior term in the loss computation that we favor positive output.
    """

    def __init__(self, weight_dict, cfg):
        """Create the criterion.
        Parameters:
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
        """
        super().__init__()
        self.weight_dict = weight_dict
        self.min_disp = cfg.SOLVER.MIN_DISP
        self.max_disp = cfg.SOLVER.MAX_DISP
        self.loss_prop_mask_invalid = cfg.SOLVER.LOSS_PROP_MASK_INVALID
        assert cfg.SOLVER.LOSS_TYPE in ["L1", "SMOOTH_L1"], (
            f"unrecognized loss type {cfg.SOLVER.LOSS_TYPE}"
        )
        if cfg.SOLVER.LOSS_TYPE == "SMOOTH_L1":
            self.loss_fn = F.smooth_l1_loss
        else:
            self.loss_fn = F.l1_loss
        self.reliable_candidate_enabled = bool(cfg.NMP.RELIABLE_CANDIDATE_ENABLED)
        self.reliable_spmc_threshold = float(cfg.NMP.RELIABLE_SPMC_THRESHOLD)
        self.reliable_spmc_margin = float(cfg.NMP.RELIABLE_SPMC_MARGIN)
        self.reliable_rep_rank_temperature = float(
            cfg.NMP.RELIABLE_REP_RANK_TEMPERATURE
        )
        self.reliable_modal_radius_px = float(cfg.NMP.RELIABLE_MODAL_RADIUS_PX)
        self.reliable_modal_probability_temperature = float(
            cfg.NMP.RELIABLE_MODAL_TEMPERATURE
        )
        self.reliable_modal_target_temperature = float(
            cfg.NMP.RELIABLE_MODAL_TARGET_TEMPERATURE_PX
        )
        self.reliable_modal_center_temperature = float(
            cfg.NMP.RELIABLE_MODAL_CENTER_TEMPERATURE
        )
        self.reliable_modal_max_train_samples = int(
            cfg.NMP.RELIABLE_MODAL_MAX_TRAIN_SAMPLES
        )
        self.reliable_modal_loss_chunk_size = int(
            cfg.NMP.RELIABLE_MODAL_LOSS_CHUNK_SIZE
        )
        self.num_infer_layers = cfg.NMP.NUM_INFER_LAYERS

    def _in_range(self, disp):
        return (disp >= self.min_disp) & (disp < self.max_disp)

    def anchor_objective(self, disp_prop, gt_disp):
        """
        disp_prop: [B,hw,N]
        gt_disp: [B,H,W], where H=8*h, W=8*w
        """
        tgt_disp = rearrange(gt_disp, "b (h m) (w n) -> b (h w) (m n)", m=8, n=8)
        mask = self._in_range(tgt_disp)
        tgt_disp = tgt_disp.masked_fill(~mask, 0.0)
        if not self.loss_prop_mask_invalid:
            # Legacy behavior includes zero-filled targets when zero is in range.
            mask = self._in_range(tgt_disp)

        dist = (tgt_disp[:, :, :, None] - disp_prop[:, :, None, :]).abs()
        _, indices = torch.min(dist, dim=-1, keepdim=False)
        src_disp = torch.gather(disp_prop, dim=-1, index=indices)

        if not torch.any(mask):
            dummy = F.smooth_l1_loss(disp_prop, disp_prop.detach(), reduction="mean")
            return {"loss_prop": dummy}
        total_gts = torch.sum(mask)
        # disparity loss for matched predictions
        refinement_objective = F.smooth_l1_loss(
            src_disp[mask], tgt_disp[mask], reduction="sum"
        )
        losses = {"loss_prop": refinement_objective / (total_gts + 1e-6)}

        return losses

    def distribution_objective(self, prob, gt_disp):
        nd = prob.shape[-1]
        bs, ht, wd = gt_disp.shape
        valid = self._in_range(gt_disp)

        ref = (
            torch.arange(0, wd, dtype=torch.int64, device=prob.device)
            .reshape(1, 1, -1)
            .repeat(bs, ht, 1)
        )
        coord = ref - gt_disp  # corresponding coordinate in the right view
        valid = (
            valid & (coord >= 0) & (coord < wd)
        )  # correspondence should remain in the right image

        # scale ground-truth disparities
        coarse_disp = gt_disp / 8.0
        disp_offset = float(self.min_disp // 8)
        tgt_disp = coarse_disp - disp_offset

        weights = torch.ones_like(tgt_disp)
        weights[~valid] = 0

        tgt_disp = rearrange(tgt_disp, "b (h m) (w n) -> (b h w) (m n)", m=8, n=8)
        weights = rearrange(weights, "b (h m) (w n) -> (b h w) (m n)", m=8, n=8)
        valid = rearrange(valid, "b (h m) (w n) -> (b h w) (m n)", m=8, n=8)

        lower_bound = torch.floor(tgt_disp).to(torch.int64)
        high_bound = lower_bound + 1
        high_prob = tgt_disp - lower_bound
        lower_bound = torch.clamp(lower_bound, min=0, max=nd - 1)
        high_bound = torch.clamp(high_bound, min=0, max=nd - 1)

        lower_prob = (1 - high_prob) * weights
        high_prob = high_prob * weights

        label = torch.zeros_like(prob)
        label.scatter_reduce_(dim=-1, index=lower_bound, src=lower_prob, reduce="sum")
        label.scatter_reduce_(dim=-1, index=high_bound, src=high_prob, reduce="sum")

        # normalize weights
        normalizer = torch.clamp(torch.sum(label, dim=-1, keepdim=True), min=1e-3)
        label = label / normalizer

        mask = label > 0
        if not torch.any(mask):
            dummy = F.smooth_l1_loss(prob, prob.detach(), reduction="mean")
            return {"init": dummy}
        log_prob = -(torch.log(torch.clamp(prob[mask], min=1e-6)) * label[mask]).sum()
        valid_pixs = (valid.float().sum(dim=-1) > 0).sum()

        losses = {"init": log_prob / (valid_pixs + 1e-6)}
        assert not torch.any(torch.isnan(losses["init"]))
        return losses

    def hypothesis_objective(self, disp_pred, logits_pred, disp_gt):
        mask = self._in_range(disp_gt)
        prob = F.softmax(logits_pred, dim=-1)
        disp_gt = disp_gt.unsqueeze(-1).expand_as(disp_pred)
        error = self.loss_fn(disp_pred, disp_gt, reduction="none")
        if torch.any(mask):
            loss = torch.sum(prob * error, dim=-1, keepdim=False)[mask].mean()
        else:  # dummy loss
            loss = F.smooth_l1_loss(
                disp_pred, disp_pred.detach(), reduction="mean"
            ) + F.smooth_l1_loss(logits_pred, logits_pred.detach(), reduction="mean")
        return {"loss_coarse_disp": loss}

    def refinement_objective(self, disp_pred, disp_gt):
        mask = self._in_range(disp_gt)
        if torch.any(mask):
            loss = self.loss_fn(disp_pred[mask], disp_gt[mask], reduction="mean")
        else:
            loss = F.smooth_l1_loss(disp_pred, disp_pred.detach(), reduction="mean")
        return {"loss_disp": loss}

    def coverage_objective(
        self, candidates, logits, dustbin_logits, candidate_valid, disp_gt
    ):
        """Sparse probabilistic mode concentration over the same candidates.

        ``candidates`` are coarse-grid disparity coordinates while each of the
        64 logits corresponds to one full-resolution pixel in the 8x8 block.
        Pixels without any candidate inside the hit threshold are excluded:
        coverage is trained by proposal losses, whereas SPMC trains candidate
        identification only when a valid choice exists.
        """
        candidates = candidates * 8.0
        target = rearrange(disp_gt, "b (h hs) (w ws) -> b (h w) (hs ws)", hs=8, ws=8)
        valid = self._in_range(target)
        # [B,HW,N,64] -> [B,HW,64,N]
        logits = logits.permute(0, 1, 3, 2).contiguous()
        probability = torch.softmax(logits, dim=-1)
        error = (target.unsqueeze(-1) - candidates.unsqueeze(2)).abs()
        candidate_valid = candidate_valid.unsqueeze(2)
        hit = (error < self.reliable_spmc_threshold) & candidate_valid
        eligible = valid & hit.any(dim=-1)
        dummy = logits.sum() * 0.0
        dustbin_target = (~hit.any(dim=-1)).to(dustbin_logits.dtype)
        dustbin_logits = dustbin_logits.squeeze(2)
        if torch.any(valid):
            dustbin_loss = F.binary_cross_entropy_with_logits(
                dustbin_logits[valid], dustbin_target[valid], reduction="mean"
            )
        else:
            dustbin_loss = dummy
        if not torch.any(eligible):
            return {
                "loss_reliable_spmc": dummy,
                "loss_reliable_dustbin": dustbin_loss,
                "reliable_selection_regret_train": dummy.detach(),
                "reliable_selection_acc_train": dummy.detach(),
            }

        valid_mass = (probability * hit.to(probability.dtype)).sum(dim=-1)
        loss = F.relu(1.0 - self.reliable_spmc_margin - valid_mass[eligible]).mean()

        selected_index = torch.argmax(logits, dim=-1, keepdim=True)
        selected_error = torch.gather(error, dim=-1, index=selected_index).squeeze(-1)
        oracle_error, oracle_index = error.min(dim=-1)
        regret = (selected_error - oracle_error).clamp_min(0.0)
        selection_acc = selected_index.squeeze(-1).eq(oracle_index)
        return {
            "loss_reliable_spmc": loss,
            "loss_reliable_dustbin": dustbin_loss,
            "reliable_selection_regret_train": regret[valid].mean().detach(),
            "reliable_selection_acc_train": (
                selection_acc[valid].float().mean() * 100.0
            ).detach(),
        }

    def ranking_objective(self, candidates, logits, candidate_valid, disp_gt):
        """Rank Representation candidates using their corrected positions."""
        target = rearrange(disp_gt, "b (h hs) (w ws) -> b (h w) (hs ws)", hs=8, ws=8)
        valid_pixel = self._in_range(target)
        # [B,HW,N,64] -> [B,HW,64,N], all disparities in full-res pixels.
        candidates = candidates.permute(0, 1, 3, 2).contiguous() * 8.0
        logits = logits.permute(0, 1, 3, 2).contiguous()
        error = (target.unsqueeze(-1) - candidates).abs()
        candidate_valid = candidate_valid.unsqueeze(2)
        temperature = max(self.reliable_rep_rank_temperature, 1e-6)
        target_logit = -error / temperature
        target_logit = target_logit.masked_fill(~candidate_valid, -1e4)
        target_probability = torch.softmax(target_logit, dim=-1).detach()
        log_probability = F.log_softmax(
            logits.masked_fill(~candidate_valid, -1e4), dim=-1
        )
        rank = -(target_probability * log_probability).sum(dim=-1)
        if not torch.any(valid_pixel):
            return {"loss_reliable_rep_rank": logits.sum() * 0.0}
        return {"loss_reliable_rep_rank": rank[valid_pixel].mean()}

    def support_objective(self, candidates, logits, disp_gt):
        """Supervise the same sparse disparity modes used during inference.

        V3 optimized an expectation over individual candidates, whereas the
        decoder selects a centre by its accumulated neighbourhood mass.  This
        V4 objective constructs those modal masses explicitly.  Candidate
        coordinates and Gaussian affinities are detached so the loss improves
        identification without moving the already-supervised candidates.

        A bounded, uniformly sampled set of valid pixels keeps the N-by-N
        candidate affinity tractable for megapixel training crops.
        """
        target = rearrange(
            disp_gt, "b (h hs) (w ws) -> b (h w) (hs ws)", hs=8, ws=8
        ).reshape(-1)
        candidates = (
            candidates.permute(0, 1, 3, 2).contiguous().reshape(-1, candidates.shape[2])
            * 8.0
        )
        logits = logits.permute(0, 1, 3, 2).contiguous().reshape(-1, logits.shape[2])
        candidate_valid = (
            torch.isfinite(candidates) & torch.isfinite(logits) & (logits > -1e3)
        )
        valid_pixel = self._in_range(target) & candidate_valid.any(-1)
        valid_indices = torch.nonzero(valid_pixel, as_tuple=False).squeeze(1)
        dummy = logits.sum() * 0.0
        if valid_indices.numel() == 0:
            return {
                "loss_reliable_modal_ce": dummy,
                "loss_reliable_modal_aligned_regret": dummy,
                "reliable_modal_selection_acc_train": dummy.detach(),
                "reliable_modal_selection_regret_train": dummy.detach(),
                "reliable_modal_selected_epe_train": dummy.detach(),
                "reliable_modal_correct_mass_train": dummy.detach(),
                "reliable_modal_switch_rate_train": dummy.detach(),
            }

        max_samples = self.reliable_modal_max_train_samples
        if valid_indices.numel() > max_samples:
            # Random subsampling is unbiased across different crops and avoids
            # retaining a full-image N-by-N affinity graph until backward.
            choice = torch.randperm(valid_indices.numel(), device=valid_indices.device)[
                :max_samples
            ]
            valid_indices = valid_indices[choice]

        candidates = candidates[valid_indices].detach().float()
        logits = logits[valid_indices]
        candidate_valid = candidate_valid[valid_indices]
        target = target[valid_indices].float()

        ce_sum = dummy
        aligned_regret_sum = dummy
        accuracy_sum = target.new_zeros(())
        regret_sum = target.new_zeros(())
        selected_epe_sum = target.new_zeros(())
        correct_mass_sum = target.new_zeros(())
        switch_sum = target.new_zeros(())
        num_samples = target.new_zeros(())
        eps = 1e-6
        chunk_size = self.reliable_modal_loss_chunk_size

        for start in range(0, target.shape[0], chunk_size):
            end = min(start + chunk_size, target.shape[0])
            candidate_chunk = candidates[start:end]
            logit_chunk = logits[start:end]
            valid_chunk = candidate_valid[start:end]
            target_chunk = target[start:end]

            probability = torch.softmax(
                (logit_chunk / self.reliable_modal_probability_temperature).masked_fill(
                    ~valid_chunk, -1e4
                ),
                dim=-1,
            ).float()
            distance = (
                candidate_chunk.unsqueeze(-1) - candidate_chunk.unsqueeze(-2)
            ).abs()
            affinity = torch.exp(
                -0.5 * (distance / self.reliable_modal_radius_px).square()
            )
            pair_valid = valid_chunk.unsqueeze(-1) & valid_chunk.unsqueeze(-2)
            affinity = (affinity * pair_valid.float()).detach()

            member_weight = affinity * probability.unsqueeze(-2)
            modal_mass = member_weight.sum(-1)
            modal_disp = (member_weight * candidate_chunk.unsqueeze(-2)).sum(
                -1
            ) / modal_mass.clamp_min(eps)
            modal_logit = (
                torch.log(modal_mass.clamp_min(eps))
                / self.reliable_modal_center_temperature
            ).masked_fill(~valid_chunk, -1e4)
            modal_probability = torch.softmax(modal_logit, dim=-1)

            modal_error = (modal_disp.detach() - target_chunk.unsqueeze(-1)).abs()
            centre_error = (candidate_chunk - target_chunk.unsqueeze(-1)).abs()
            target_probability = torch.softmax(
                (-centre_error / self.reliable_modal_target_temperature).masked_fill(
                    ~valid_chunk, -1e4
                ),
                dim=-1,
            ).detach()
            ce = -(target_probability * F.log_softmax(modal_logit, dim=-1)).sum(-1)
            best_modal_error = modal_error.masked_fill(~valid_chunk, float("inf")).amin(
                -1
            )
            expected_modal_error = (
                modal_probability * modal_error.masked_fill(~valid_chunk, 0.0)
            ).sum(-1)
            aligned_regret = (expected_modal_error - best_modal_error).clamp_min(0.0)

            hard_index = modal_mass.masked_fill(~valid_chunk, -1.0).argmax(
                -1, keepdim=True
            )
            selected_error = torch.gather(modal_error, -1, hard_index).squeeze(-1)
            selected_modal_disp = torch.gather(
                modal_disp.detach(), -1, hard_index
            ).squeeze(-1)
            oracle_candidate_error = (
                (candidate_chunk - target_chunk.unsqueeze(-1))
                .abs()
                .masked_fill(~valid_chunk, float("inf"))
                .amin(-1)
            )
            hard_regret = (selected_error - oracle_candidate_error).clamp_min(0.0)
            raw_index = logit_chunk.masked_fill(~valid_chunk, -1e4).argmax(-1)
            raw_selected_disp = torch.gather(
                candidate_chunk, -1, raw_index.unsqueeze(-1)
            ).squeeze(-1)
            correct_mass = (modal_probability * (modal_error <= 1.0).float()).sum(-1)

            ce_sum = ce_sum + ce.sum()
            aligned_regret_sum = aligned_regret_sum + aligned_regret.sum()
            accuracy_sum = (
                accuracy_sum
                + (selected_error <= (best_modal_error + 0.05)).float().sum()
            )
            regret_sum = regret_sum + hard_regret.sum()
            selected_epe_sum = selected_epe_sum + selected_error.sum()
            correct_mass_sum = correct_mass_sum + correct_mass.sum()
            switch_sum = (
                switch_sum
                + ((selected_modal_disp - raw_selected_disp).abs() > 0.25).float().sum()
            )
            num_samples = num_samples + float(end - start)

        denominator = num_samples.clamp_min(1.0)
        return {
            "loss_reliable_modal_ce": ce_sum / denominator,
            "loss_reliable_modal_aligned_regret": (aligned_regret_sum / denominator),
            "reliable_modal_selection_acc_train": (
                100.0 * accuracy_sum / denominator
            ).detach(),
            "reliable_modal_selection_regret_train": (
                regret_sum / denominator
            ).detach(),
            "reliable_modal_selected_epe_train": (
                selected_epe_sum / denominator
            ).detach(),
            "reliable_modal_correct_mass_train": (
                100.0 * correct_mass_sum / denominator
            ).detach(),
            "reliable_modal_switch_rate_train": (
                100.0 * switch_sum / denominator
            ).detach(),
        }

    def forward(self, outputs, targets, log=True):
        """This performs the loss computation.
        outputs: dict of tensors, see the output specification of the model for the format
        targets: dict of tensors, the expected keys in each dict depends on the losses applied.
            - "disp": [batch_size, H_I, W_I],
            - "occlusion_map": boolean tensor [batch_size, H_I, W] occlusion map of left image,
            - "occlusion_map_2": boolean tensor [batch_size, H_I, W] occlusion map of right image.
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}

        prob = outputs_without_aux["prob"]  # [B*H*W,D]
        disp_prop = outputs_without_aux["proposal"] * 8  # [B,H*W,N]
        disp = outputs_without_aux["disp"]
        device = disp.device

        tgt_disp = targets["disp"].to(device)
        valid = targets["valid"].to(device)
        # Keep invalid pixels outside the configured disparity interval. Using
        # zero here makes them valid again whenever MIN_DISP <= 0.
        tgt_disp[~valid] = self.min_disp - 1

        losses = self.anchor_objective(disp_prop, tgt_disp)
        losses.update(self.distribution_objective(prob, tgt_disp))
        if "disp_pred" in outputs_without_aux:
            disp_pred = outputs_without_aux["disp_pred"] * 4
            losses.update(self.refinement_objective(disp_pred, tgt_disp))
        if (
            self.reliable_candidate_enabled
            and "reliable_candidate_proposal" in outputs_without_aux
        ):
            losses.update(
                self.coverage_objective(
                    outputs_without_aux["reliable_candidate_proposal"],
                    outputs_without_aux["reliable_candidate_logits"],
                    outputs_without_aux["reliable_dustbin_logits"],
                    outputs_without_aux["reliable_candidate_valid"],
                    tgt_disp,
                )
            )
            if "reliable_representation_candidates" in outputs_without_aux:
                losses.update(
                    self.ranking_objective(
                        outputs_without_aux["reliable_representation_candidates"],
                        outputs_without_aux["reliable_representation_logits"],
                        outputs_without_aux["reliable_candidate_valid"],
                        tgt_disp,
                    )
                )
            if "reliable_modal_candidates" in outputs_without_aux:
                losses.update(
                    self.support_objective(
                        outputs_without_aux["reliable_modal_candidates"],
                        outputs_without_aux["reliable_modal_logits"],
                        tgt_disp,
                    )
                )
        if log:
            valid = self._in_range(tgt_disp)
            err = torch.abs(disp - tgt_disp)
            losses["epe_train"] = err[valid].mean()
        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                if "logits_pred" in aux_outputs:
                    disp_pred = aux_outputs["disp_pred"] * 8
                    logits_pred = aux_outputs["logits_pred"]
                    l_dict = self.hypothesis_objective(disp_pred, logits_pred, tgt_disp)
                else:
                    disp_pred = aux_outputs["disp_pred"] * 4
                    l_dict = self.refinement_objective(disp_pred, tgt_disp)
                l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                losses.update(l_dict)

        return losses
