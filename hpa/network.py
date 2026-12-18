import torch
import torch.nn as nn
from einops import rearrange
from timm.models.layers import trunc_normal_

from .aggregation import LocalProbabilityAggregation
from .correlation import stereo_cost_volume
from .encoder import make_encoder
from .epipolar import EpipolarEncoder, HypothesisExcitation
from .expansion import AnchorPreservingExpansion
from .frames import StereoPadding
from .graph import (
    HighResolutionRefinement,
    HypothesisGraph,
    HypothesisLayer,
    PredictionHead,
    RefinementBlock,
)
from .objective import StereoObjective
from .proposals import AnchorProposalNetwork


class HPAStereo(nn.Module):
    def __init__(self, cfg):
        backbone = make_encoder(cfg)
        dpn = AnchorProposalNetwork(**AnchorProposalNetwork.proposal_options(cfg))
        reliable_cfg = {
            key[9:].lower(): value
            for key, value in cfg.NMP.items()
            if key.startswith("RELIABLE_")
        }
        num_proposals = cfg.DPN.NUM_PROPOSALS
        min_disp = cfg.DPN.MIN_DISP
        max_disp = cfg.DPN.MAX_DISP
        aux_loss = cfg.SOLVER.AUX_LOSS
        num_infer_layers = cfg.NMP.NUM_INFER_LAYERS
        num_refine_layers = cfg.NMP.NUM_REFINE_LAYERS
        infer_embed_dim = cfg.NMP.INFER_EMBED_DIM
        infer_n_heads = cfg.NMP.INFER_N_HEADS
        mlp_ratio = cfg.NMP.MLP_RATIO
        window_size = cfg.NMP.WINDOW_SIZE
        refine_window_size = cfg.NMP.REFINE_WINDOW_SIZE
        ttt_rank = cfg.NMP.TTT_RANK
        ttt_base_lr = cfg.NMP.TTT_BASE_LR
        ttt_mini_batch_size = cfg.NMP.TTT_MINI_BATCH_SIZE
        ttt_max_chunks = cfg.NMP.TTT_MAX_CHUNKS
        ttt_hard_token_ratio = cfg.NMP.TTT_HARD_TOKEN_RATIO
        ttt_use_spatial_fusion = cfg.NMP.TTT_USE_SPATIAL_FUSION
        ttt_fusion_kernels = tuple(cfg.NMP.TTT_FUSION_KERNELS)
        ttt_dropout = cfg.NMP.TTT_DROPOUT
        ttt_use_diag = cfg.NMP.TTT_USE_DIAG
        ttt_target_mode = cfg.NMP.TTT_TARGET_MODE
        ttt_stop_grad_target = cfg.NMP.TTT_STOP_GRAD_TARGET
        ttt_use_confidence_weight = cfg.NMP.TTT_USE_CONFIDENCE_WEIGHT
        ttt_use_residual = cfg.NMP.TTT_USE_RESIDUAL
        ttt_epipolar_target_style = cfg.NMP.TTT_EPIPOLAR_TARGET_STYLE
        ttt_corr_lambda = cfg.NMP.TTT_CORR_LAMBDA
        ttt_loss_type = cfg.NMP.TTT_LOSS_TYPE
        ttt_smooth_l1_beta = cfg.NMP.TTT_SMOOTH_L1_BETA
        ttt_router_loss_weight_conf = cfg.NMP.TTT_ROUTER_LOSS_WEIGHT_CONF
        proposal_ttt_trust_weight = cfg.NMP.PROPOSAL_TTT_TRUST_WEIGHT
        proposal_ttt_corr_weight = cfg.NMP.PROPOSAL_TTT_CORR_WEIGHT
        proposal_ttt_conf_temp = cfg.NMP.PROPOSAL_TTT_CONF_TEMP
        proposal_ttt_conf_floor = cfg.NMP.PROPOSAL_TTT_CONF_FLOOR
        proposal_ttt_diversity_radius = cfg.NMP.PROPOSAL_TTT_DIVERSITY_RADIUS
        proposal_ttt_energy_temp = cfg.NMP.PROPOSAL_TTT_ENERGY_TEMP
        proposal_ttt_sigma_min = cfg.NMP.PROPOSAL_TTT_SIGMA_MIN
        proposal_ttt_sigma_max = cfg.NMP.PROPOSAL_TTT_SIGMA_MAX
        proposal_anchor_steps = cfg.NMP.PROPOSAL_ANCHOR_STEPS
        proposal_anchor_lr = cfg.NMP.PROPOSAL_ANCHOR_LR
        proposal_anchor_max_step = cfg.NMP.PROPOSAL_ANCHOR_MAX_STEP
        proposal_anchor_gradient_candidates = (
            cfg.NMP.PROPOSAL_ANCHOR_GRADIENT_CANDIDATES
        )
        proposal_anchor_neighbor_candidates = (
            cfg.NMP.PROPOSAL_ANCHOR_NEIGHBOR_CANDIDATES
        )
        proposal_anchor_accept_margin = cfg.NMP.PROPOSAL_ANCHOR_ACCEPT_MARGIN
        proposal_anchor_uncertainty_threshold = (
            cfg.NMP.PROPOSAL_ANCHOR_UNCERTAINTY_THRESHOLD
        )
        proposal_diverse_topk = cfg.NMP.PROPOSAL_DIVERSE_TOPK
        attn_drop = cfg.NMP.ATTN_DROP
        proj_drop = cfg.NMP.PROJ_DROP
        drop_path = cfg.NMP.DROP_PATH
        dropout = cfg.NMP.DROPOUT
        normalize_before = cfg.NMP.NORMALIZE_BEFORE
        return_intermediate = cfg.NMP.RETURN_INTERMEDIATE
        divis_by = cfg.DATASETS.DIVIS_BY

        super().__init__()
        self.num_proposals = num_proposals
        self.min_disp = min_disp
        self.max_disp = max_disp
        self.aux_loss = aux_loss
        self.divis_by = divis_by
        feat_dim = backbone.output_dim
        self.concatconv = nn.Sequential(
            nn.Conv2d(feat_dim, 128, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 1, 1, 0, bias=False),
        )
        self.gw = nn.Sequential(
            nn.Conv2d(feat_dim, 128, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 1, 1, 0, bias=False),
        )

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path, num_infer_layers)]
        infer_layers = nn.ModuleList(
            [
                HypothesisLayer(
                    infer_embed_dim,
                    mlp_ratio=mlp_ratio,
                    window_size=window_size,
                    shift_size=0 if i % 2 == 0 else window_size // 2,
                    n_heads=infer_n_heads,
                    activation="gelu",
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                    drop_path=dpr[i],
                    dropout=dropout,
                    normalize_before=normalize_before,
                    ttt_rank=ttt_rank,
                    ttt_base_lr=ttt_base_lr,
                    ttt_mini_batch_size=ttt_mini_batch_size,
                    ttt_max_chunks=ttt_max_chunks,
                    ttt_hard_token_ratio=ttt_hard_token_ratio,
                    ttt_use_spatial_fusion=ttt_use_spatial_fusion,
                    ttt_fusion_kernels=ttt_fusion_kernels,
                    ttt_dropout=ttt_dropout,
                    ttt_use_diag=ttt_use_diag,
                    ttt_target_mode=ttt_target_mode,
                    ttt_stop_grad_target=ttt_stop_grad_target,
                    ttt_use_confidence_weight=ttt_use_confidence_weight,
                    ttt_use_residual=ttt_use_residual,
                    ttt_epipolar_target_style=ttt_epipolar_target_style,
                    ttt_corr_lambda=ttt_corr_lambda,
                    ttt_loss_type=ttt_loss_type,
                    ttt_smooth_l1_beta=ttt_smooth_l1_beta,
                    ttt_router_loss_weight_conf=ttt_router_loss_weight_conf,
                    cost_group=32,
                )
                for i in range(num_infer_layers)
            ]
        )
        infer_norm = nn.LayerNorm(infer_embed_dim)
        self.inference = HypothesisGraph(
            32,
            infer_embed_dim,
            layers=infer_layers,
            norm=infer_norm,
            return_intermediate=return_intermediate,
        )
        self.infer_head = PredictionHead(infer_embed_dim, infer_embed_dim, 8 * 8, 3)
        self.infer_score_head = nn.Linear(infer_embed_dim, 8 * 8)
        self.apply(self._initialize_parameters)
        dpr = [x.item() for x in torch.linspace(0, drop_path, num_refine_layers)]
        refine_layers = nn.ModuleList(
            [
                RefinementBlock(
                    infer_embed_dim,
                    mlp_ratio=mlp_ratio,
                    window_size=refine_window_size,
                    shift_size=0 if i % 2 == 0 else refine_window_size // 2,
                    n_heads=infer_n_heads,
                    activation="gelu",
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                    drop_path=dpr[i],
                    dropout=dropout,
                    normalize_before=normalize_before,
                    ttt_rank=ttt_rank,
                    ttt_base_lr=ttt_base_lr,
                    ttt_mini_batch_size=ttt_mini_batch_size,
                    ttt_max_chunks=ttt_max_chunks,
                    ttt_hard_token_ratio=ttt_hard_token_ratio,
                    ttt_use_spatial_fusion=ttt_use_spatial_fusion,
                    ttt_fusion_kernels=ttt_fusion_kernels,
                    ttt_dropout=ttt_dropout,
                    ttt_use_diag=ttt_use_diag,
                    ttt_target_mode=ttt_target_mode,
                    ttt_stop_grad_target=ttt_stop_grad_target,
                    ttt_use_confidence_weight=ttt_use_confidence_weight,
                    ttt_use_residual=ttt_use_residual,
                    ttt_epipolar_target_style=ttt_epipolar_target_style,
                    ttt_corr_lambda=ttt_corr_lambda,
                    ttt_loss_type=ttt_loss_type,
                    ttt_smooth_l1_beta=ttt_smooth_l1_beta,
                    ttt_router_loss_weight_conf=ttt_router_loss_weight_conf,
                    cost_group=32,
                )
                for i in range(num_refine_layers)
            ]
        )
        refine_norm = nn.LayerNorm(infer_embed_dim)
        self.refinement = HighResolutionRefinement(
            32,
            infer_embed_dim,
            layers=refine_layers,
            norm=refine_norm,
            return_intermediate=return_intermediate,
        )
        self.refine_head = PredictionHead(infer_embed_dim, infer_embed_dim, 4 * 4, 3)
        self.dpn = dpn
        self.proposal_rejuvenation = AnchorPreservingExpansion(
            min_disp=min_disp,
            max_disp=max_disp,
            steps=proposal_anchor_steps,
            lr=proposal_anchor_lr,
            max_step=proposal_anchor_max_step,
            trust_weight=proposal_ttt_trust_weight,
            corr_weight=proposal_ttt_corr_weight,
            conf_temp=proposal_ttt_conf_temp,
            conf_floor=proposal_ttt_conf_floor,
            diversity_radius=proposal_ttt_diversity_radius,
            energy_temp=proposal_ttt_energy_temp,
            sigma_min=proposal_ttt_sigma_min,
            sigma_max=proposal_ttt_sigma_max,
            gradient_candidates=proposal_anchor_gradient_candidates,
            neighbor_candidates=proposal_anchor_neighbor_candidates,
            accept_margin=proposal_anchor_accept_margin,
            uncertainty_threshold=proposal_anchor_uncertainty_threshold,
            diverse_fallback=True,
            diverse_topk=proposal_diverse_topk,
        )
        reliable_dim = int(reliable_cfg.get("feature_dim", 64))
        reliable_heads = int(reliable_cfg.get("num_heads", 4))
        self.reliable_feature_encoder = EpipolarEncoder(
            input_dim=feat_dim,
            hidden_dim=reliable_dim,
            num_heads=reliable_heads,
            min_disp=min_disp // 8,
            max_disp=max_disp // 8,
        )
        self.reliable_candidate_excitation = HypothesisExcitation(
            feature_dim=64,
            embed_dim=infer_embed_dim,
            num_heads=reliable_heads,
            min_disp=min_disp,
            max_disp=max_disp,
            context_gate_init=reliable_cfg.get("context_gate_init", 0.0),
            prior_scale_init=reliable_cfg.get("prior_scale_init", 0.25),
            dustbin_init=reliable_cfg.get("dustbin_init", -2.0),
        )
        self.reliable_identity_score_bias = float(
            reliable_cfg.get("identity_score_bias", -0.25)
        )
        self.reliable_rep_max_offset = float(reliable_cfg.get("rep_max_offset", 0.5))
        self.reliable_rep_dedup_radius = float(
            reliable_cfg.get("rep_dedup_radius", 0.015625)
        )
        self.reliable_modal_selector = LocalProbabilityAggregation(
            radius_px=reliable_cfg.get("modal_radius_px", 1.0),
            temperature=reliable_cfg.get("modal_temperature", 1.0),
            disparity_scale=8.0,
        )
        self.backbone = backbone
        self.register_buffer("device_indicator_tensor", torch.empty(0))

    def _initialize_parameters(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.InstanceNorm2d)):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    @property
    def device(self):
        """Returns the device that the model is on."""
        return self.device_indicator_tensor.device

    def encode_pair(self, img1, img2):
        img_batch = torch.cat((img1, img2), dim=0)  # [2B, C, H, W]
        features = self.backbone(img_batch)
        features = features[::-1]

        # split to list of tuple, res from low to high
        features = [torch.chunk(feature, 2, dim=0) for feature in features]

        feature1, feature2 = map(list, zip(*features))

        return feature1, feature2

    def forward(self, sample):
        image1 = sample["img1"].to(self.device)
        image2 = sample["img2"].to(self.device)

        # We assume the input padding is not needed during training by setting adequate crop size
        if not self.training:
            padder = StereoPadding(
                image1.shape, mode="proposal", divis_by=self.divis_by
            )
            image1, image2 = padder.pad(image1, image2)
        fmap1_list, fmap2_list = self.encode_pair(image1, image2)
        (
            fmap1_list[0],
            fmap2_list[0],
            reliable_left_context,
            _,
        ) = self.reliable_feature_encoder(fmap1_list[0], fmap2_list[0])
        coarse_min_disp = self.min_disp // 8
        coarse_max_disp = self.max_disp // 8
        cost_volume = stereo_cost_volume(
            fmap1_list[0],
            fmap2_list[0],
            coarse_max_disp,
            self.dpn.cost_group,
            mindisp=coarse_min_disp,
        )  # [B,G,D,H,W]
        cost_volume, prob, label_seeds, labels = self.dpn(cost_volume, fmap1_list)
        # DPN runs in index domain [0, D); shift it back to absolute disparity (coarse scale).
        disp_offset = float(coarse_min_disp)
        label_seeds = label_seeds.float() + disp_offset
        labels = labels + disp_offset

        # ---- HPA-Stereo inference ---- #
        fmap1 = self.concatconv(fmap1_list[0])
        fmap2 = self.concatconv(fmap2_list[0])
        fmap1_gw = self.gw(fmap1_list[0])
        fmap2_gw = self.gw(fmap2_list[0])
        labels_curr = labels[-1].detach()
        posterior = self.proposal_rejuvenation(
            labels_curr,
            fmap1,
            fmap2,
            fmap1_gw,
            fmap2_gw,
            prob=prob,
            disp_offset=disp_offset,
        )
        labels_curr = posterior["labels"]
        labels_rejuvenated = labels_curr
        proposal_weight = posterior["weights"]
        proposal_sigma = posterior["sigma"]
        proposal_energy = posterior["energy"]
        proposal_valid = posterior.get("valid_mask")
        reliable_candidate_state = self.reliable_candidate_excitation(
            labels_curr,
            fmap1,
            fmap2,
            weights=proposal_weight,
            sigma=proposal_sigma,
            energy=proposal_energy,
            valid_mask=proposal_valid,
            mask_statistics=False,
        )
        reliable_context = reliable_candidate_state["context"]
        tgt = self.inference(
            labels_curr,
            fmap1,
            fmap2,
            fmap1_gw,
            fmap2_gw,
            candidate_context=reliable_context,
        )
        # Preserve the identity hypotheses alongside bounded offsets.
        disp_delta = self.infer_head(tgt)  # [num_aux_layers,BHW,N,8*8]
        radius = self.reliable_rep_max_offset
        disp_delta = radius * torch.tanh(disp_delta / radius)
        coarse_disp = labels_curr[None].unsqueeze(-1) + disp_delta
        mask = 0.25 * self.infer_score_head(tgt)  # [num_aux_layers,BHW,N,8*8]
        mask = mask.masked_fill(~proposal_valid[None, :, :, None], -1e4)
        reliable_representation_candidates = coarse_disp
        reliable_representation_logits = mask
        num_aux = coarse_disp.shape[0]
        raw_candidates = labels_curr.unsqueeze(-1).expand(-1, -1, 8 * 8)
        raw_candidates = raw_candidates.unsqueeze(0).expand(num_aux, -1, -1, -1)
        raw_scores = reliable_candidate_state["ranking_prior"].unsqueeze(0)
        raw_scores = raw_scores.expand(num_aux, -1, -1, -1)
        raw_scores = raw_scores + self.reliable_identity_score_bias
        raw_scores = raw_scores.masked_fill(~proposal_valid[None, :, :, None], -1e4)
        if self.reliable_rep_dedup_radius > 0:
            near_identity = disp_delta.abs() < self.reliable_rep_dedup_radius
            mask = mask.masked_fill(near_identity, -1e4)
        coarse_disp = torch.cat((coarse_disp, raw_candidates), dim=2)
        mask = torch.cat((mask, raw_scores), dim=2)
        reliable_modal_candidates = coarse_disp[-1]
        reliable_modal_logits = mask[-1]
        bs, _, coarse_ht, coarse_wd = fmap1.shape
        coarse_disp = rearrange(
            coarse_disp,
            "a (b h w) n (hs ws) -> a b (h hs) (w ws) n",
            h=coarse_ht,
            w=coarse_wd,
            hs=8,
        ).contiguous()
        mask = rearrange(
            mask,
            "a (b h w) n (hs ws) -> a b (h hs) (w ws) n",
            h=coarse_ht,
            w=coarse_wd,
            hs=8,
        )
        # Aggregate local probability mass before high-resolution refinement.
        reliable_modal_state = self.reliable_modal_selector(coarse_disp[-1], mask[-1])
        disp_curr = reliable_modal_state["disparity"] * 2
        disp_curr = rearrange(disp_curr, "b (h hs) (w ws) -> b h w (hs ws)", hs=4, ws=4)
        disp_curr = torch.median(disp_curr, dim=-1, keepdim=False)[0]
        disp_curr = disp_curr.detach()
        fmap1 = self.concatconv(fmap1_list[1])
        fmap2 = self.concatconv(fmap2_list[1])
        fmap1_gw = self.gw(fmap1_list[1])
        fmap2_gw = self.gw(fmap2_list[1])
        tgt = self.refinement(disp_curr, fmap1, fmap2, fmap1_gw, fmap2_gw)
        disp_delta = self.refine_head(tgt)  # [num_aux_layers,BHW,4*4]
        bs, _, ht, wd = fmap1.shape
        disp_delta = rearrange(disp_delta, "a (b h w) p -> a b h w p", h=ht, w=wd)
        disp_pred = disp_curr[None].unsqueeze(-1) + disp_delta
        disp_pred = rearrange(
            disp_pred, "a b h w (hs ws) -> a b (h hs) (w ws)", hs=4
        ).contiguous()
        disp = disp_pred[-1] * 4
        if not self.training:
            disp = padder.unpad(disp.unsqueeze(1)).squeeze(1)

        bs = image1.shape[0]
        label_seeds = label_seeds.reshape(bs, -1, self.num_proposals)
        proposal_source = labels[-1]
        proposal = proposal_source.reshape(bs, -1, self.num_proposals)
        out = {
            "proposal": proposal,
            "prob": prob,
            "initial_proposal": label_seeds,
            "disp": disp,
        }
        corrected_num_proposals = labels_rejuvenated.shape[-1]
        out["rejuvenated_proposal"] = labels_rejuvenated.reshape(
            bs, -1, corrected_num_proposals
        )
        out["proposal_weight"] = proposal_weight.reshape(
            bs, -1, corrected_num_proposals
        )
        out["proposal_sigma"] = proposal_sigma.reshape(bs, -1, corrected_num_proposals)
        out["proposal_energy"] = proposal_energy.reshape(
            bs, -1, corrected_num_proposals
        )
        out["reliable_candidate_proposal"] = labels_curr.reshape(
            bs, -1, labels_curr.shape[-1]
        )
        out["reliable_candidate_logits"] = reliable_candidate_state["logits"].reshape(
            bs, -1, labels_curr.shape[-1], 8 * 8
        )
        out["reliable_candidate_valid"] = reliable_candidate_state[
            "valid_mask"
        ].reshape(bs, -1, labels_curr.shape[-1])
        out["reliable_dustbin_logits"] = reliable_candidate_state[
            "dustbin_logits"
        ].reshape(bs, -1, 1, 8 * 8)
        out["reliable_uncertainty"] = reliable_candidate_state["uncertainty"].reshape(
            bs, coarse_ht, coarse_wd
        )
        out["reliable_dustbin"] = reliable_candidate_state["dustbin"].reshape(
            bs, coarse_ht, coarse_wd
        )
        out["reliable_entropy"] = reliable_candidate_state["entropy"].reshape(
            bs, coarse_ht, coarse_wd
        )
        out["reliable_representation_candidates"] = reliable_representation_candidates[
            -1
        ].reshape(bs, -1, labels_curr.shape[-1], 8 * 8)
        out["reliable_representation_logits"] = reliable_representation_logits[
            -1
        ].reshape(bs, -1, labels_curr.shape[-1], 8 * 8)
        if self.training and reliable_modal_candidates is not None:
            out["reliable_modal_candidates"] = reliable_modal_candidates.reshape(
                bs, -1, reliable_modal_candidates.shape[-2], 8 * 8
            )
            out["reliable_modal_logits"] = reliable_modal_logits.reshape(
                bs, -1, reliable_modal_logits.shape[-2], 8 * 8
            )
        out["disp_pred"] = disp_pred[-1]
        if self.aux_loss and self.training:
            out["aux_outputs"] = self._collect_predictions(disp_pred, coarse_disp, mask)
        return out

    @torch.jit.unused
    def _collect_predictions(self, disp_pred, coarse_disp, logits_pred):
        res = []
        for coarse_disp_i, logits_pred_i in zip(coarse_disp, logits_pred):
            res.append(dict(disp_pred=coarse_disp_i, logits_pred=logits_pred_i))
        if disp_pred is None:
            return res
        for disp_pred_i in disp_pred[:-1]:
            res.append(dict(disp_pred=disp_pred_i))
        return res


def build_stereo(cfg):
    model = HPAStereo(cfg)
    # Keep key names aligned with Criterion.forward() outputs.
    weight_dict = {"loss_prop": 1, "init": 1}
    if cfg.NMP.RELIABLE_CANDIDATE_ENABLED:
        weight_dict["loss_reliable_spmc"] = cfg.NMP.RELIABLE_SPMC_LOSS_WEIGHT
        weight_dict["loss_reliable_dustbin"] = cfg.NMP.RELIABLE_DUSTBIN_LOSS_WEIGHT
        if cfg.NMP.RELIABLE_REP_RANK_LOSS_WEIGHT > 0:
            weight_dict["loss_reliable_rep_rank"] = (
                cfg.NMP.RELIABLE_REP_RANK_LOSS_WEIGHT
            )
        if cfg.NMP.RELIABLE_MODAL_CE_LOSS_WEIGHT > 0:
            weight_dict["loss_reliable_modal_ce"] = (
                cfg.NMP.RELIABLE_MODAL_CE_LOSS_WEIGHT
            )
        if cfg.NMP.RELIABLE_MODAL_ALIGNED_REGRET_LOSS_WEIGHT > 0:
            weight_dict["loss_reliable_modal_aligned_regret"] = (
                cfg.NMP.RELIABLE_MODAL_ALIGNED_REGRET_LOSS_WEIGHT
            )
    assert (
        len(cfg.SOLVER.LOSS_WEIGHTS)
        == cfg.NMP.NUM_INFER_LAYERS + cfg.NMP.NUM_REFINE_LAYERS
    )
    if cfg.SOLVER.AUX_LOSS:
        aux_weight_dict = {}
        for i in range(cfg.NMP.NUM_INFER_LAYERS + cfg.NMP.NUM_REFINE_LAYERS - 1):
            if i < cfg.NMP.NUM_INFER_LAYERS:
                aux_weight_dict.update(
                    {f"loss_coarse_disp_{i}": cfg.SOLVER.LOSS_WEIGHTS[i]}
                )
            else:
                aux_weight_dict.update({f"loss_disp_{i}": cfg.SOLVER.LOSS_WEIGHTS[i]})
        weight_dict.update(aux_weight_dict)
    weight_dict.update({"loss_disp": cfg.SOLVER.LOSS_WEIGHTS[-1]})
    criterion = StereoObjective(weight_dict, cfg)

    return model, criterion
