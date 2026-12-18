import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class StereoEnergy(nn.Module):
    """Evaluate matching and trust energies for anchor expansion."""

    def __init__(
        self,
        min_disp,
        max_disp,
        steps=1,
        lr=1.0,
        max_step=1.5,
        trust_weight=0.05,
        corr_weight=0.25,
        conf_temp=6.0,
        conf_floor=0.1,
        diversity_radius=0.75,
        energy_temp=1.0,
        sigma_min=0.5,
        sigma_max=4.0,
    ):
        super().__init__()
        self.min_disp = min_disp
        self.max_disp = max_disp
        self.steps = int(steps)
        self.lr = float(lr)
        self.max_step = float(max_step)
        self.trust_weight = float(trust_weight)
        self.corr_weight = float(corr_weight)
        self.conf_temp = float(conf_temp)
        self.conf_floor = float(conf_floor)
        self.diversity_radius = float(diversity_radius)
        self.energy_temp = float(energy_temp)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

    @staticmethod
    def _sample_along_row(fmap, disp_sample):
        bs, _, ht, wd = fmap.shape
        num_disp = disp_sample.shape[1]
        device = fmap.device
        dtype = disp_sample.dtype

        grid_x = disp_sample.reshape(bs, ht, wd, num_disp)
        grid_y = torch.zeros_like(grid_x)
        xs = torch.arange(0, wd, device=device, dtype=dtype).view(1, 1, wd, 1)
        ys = torch.arange(0, ht, device=device, dtype=dtype).view(1, ht, 1, 1)
        xs = xs.expand(bs, ht, wd, num_disp)
        ys = ys.expand(bs, ht, wd, num_disp)
        grid = torch.stack((xs - grid_x, ys + grid_y), dim=-1)
        grid[..., 0] = 2 * grid[..., 0] / max(wd - 1, 1) - 1
        grid[..., 1] = 2 * grid[..., 1] / max(ht - 1, 1) - 1
        grid = grid.reshape(bs, ht, wd * num_disp, 2)

        samples = F.grid_sample(
            fmap, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        return samples.reshape(bs, -1, ht, wd, num_disp)

    @staticmethod
    def _group_similarity(fmap1, warped_fmap2, num_groups):
        fmap1 = rearrange(fmap1, "b (g c) h w -> b g c h w", g=num_groups)
        warped_fmap2 = rearrange(
            warped_fmap2, "b (g c) h w n -> b g c h w n", g=num_groups
        )
        corr = (fmap1.unsqueeze(-1) * warped_fmap2).mean(dim=2)
        return rearrange(corr, "b g h w n -> (b h w) n g")

    def _matching_energy(self, labels, fmap1, fmap2, fmap1_gw, fmap2_gw, labels0):
        left_feat = rearrange(F.normalize(fmap1, dim=1), "b c h w -> (b h w) c")
        warped_fmap2 = self._sample_along_row(F.normalize(fmap2, dim=1), labels)
        warped_feat = rearrange(warped_fmap2, "b c h w n -> (b h w) n c")
        epi_loss = F.smooth_l1_loss(
            warped_feat,
            left_feat.unsqueeze(1).expand_as(warped_feat),
            reduction="none",
        ).mean(dim=-1)

        warped_gw = self._sample_along_row(fmap2_gw, labels)
        corr = self._group_similarity(fmap1_gw, warped_gw, num_groups=32).mean(dim=-1)
        corr_centered = corr - corr.mean(dim=1, keepdim=True)
        conf = torch.sigmoid(self.conf_temp * corr_centered)
        conf = self.conf_floor + (1.0 - self.conf_floor) * conf

        trust = (labels - labels0).pow(2)
        energy = (
            conf.detach() * (epi_loss - self.corr_weight * corr)
            + self.trust_weight * trust
        )
        return energy, corr, conf.detach()


class AnchorPreservingExpansion(StereoEnergy):
    """Non-destructive proposal correction.

    Original DPN proposals are immutable anchors. Conservative gradient and
    confidence-gated spatial hypotheses are appended to the anchor set rather
    than replacing it. The posterior gates additions while the original DPN
    ordering remains intact for downstream learned selection.
    """

    def __init__(
        self,
        min_disp,
        max_disp,
        steps=1,
        lr=0.25,
        max_step=0.25,
        trust_weight=0.05,
        corr_weight=0.25,
        conf_temp=6.0,
        conf_floor=0.1,
        diversity_radius=0.75,
        energy_temp=1.0,
        sigma_min=0.5,
        sigma_max=4.0,
        gradient_candidates=1,
        neighbor_candidates=1,
        accept_margin=0.0,
        uncertainty_threshold=0.55,
        diverse_fallback=False,
        diverse_topk=8,
    ):
        super().__init__(
            min_disp=min_disp,
            max_disp=max_disp,
            steps=steps,
            lr=lr,
            max_step=max_step,
            trust_weight=trust_weight,
            corr_weight=corr_weight,
            conf_temp=conf_temp,
            conf_floor=conf_floor,
            diversity_radius=diversity_radius,
            energy_temp=energy_temp,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
        )
        self.gradient_candidates = int(gradient_candidates)
        self.neighbor_candidates = int(neighbor_candidates)
        self.accept_margin = float(accept_margin)
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.diverse_fallback = bool(diverse_fallback)
        self.diverse_topk = int(diverse_topk)
        if self.gradient_candidates < 0:
            raise ValueError("gradient_candidates must be non-negative")
        if self.neighbor_candidates not in (0, 1):
            raise ValueError(
                "anchor_pool currently supports zero or one neighbor candidate"
            )

    def _candidate_statistics(self, energy, conf):
        # Correlation is already part of ``energy``. Do not add it a second
        # time as the legacy posterior does.
        weights = torch.softmax(-energy / max(self.energy_temp, 1e-6), dim=1)
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * (1.0 - conf)
        return weights, sigma.clamp(min=self.sigma_min, max=self.sigma_max)

    @staticmethod
    def _select_positions(values, indices):
        return torch.gather(values, dim=1, index=indices)

    def forward(
        self, labels, fmap1, fmap2, fmap1_gw, fmap2_gw, prob=None, disp_offset=0.0
    ):
        anchors = labels.detach()
        num_anchors = anchors.shape[1]
        if self.gradient_candidates > num_anchors:
            raise ValueError(
                f"gradient_candidates={self.gradient_candidates} exceeds anchor count {num_anchors}"
            )

        min_disp = float(self.min_disp // 8)
        max_disp = float(self.max_disp // 8 - 1)
        fmap1 = fmap1.detach()
        fmap2 = fmap2.detach()
        fmap1_gw = fmap1_gw.detach()
        fmap2_gw = fmap2_gw.detach()
        bs, _, ht, wd = fmap1.shape

        with torch.enable_grad():
            anchor_energy, _, anchor_conf = self._matching_energy(
                anchors, fmap1, fmap2, fmap1_gw, fmap2_gw, anchors
            )
            corrected = anchors
            corrected_energy = anchor_energy.detach()

            for _ in range(max(self.steps, 0)):
                labels_var = corrected.detach().clone().requires_grad_(True)
                energy_token, _, _ = self._matching_energy(
                    labels_var, fmap1, fmap2, fmap1_gw, fmap2_gw, anchors
                )
                grad = torch.autograd.grad(
                    energy_token.sum(), labels_var, only_inputs=True
                )[0]
                step = (-self.lr * grad).clamp(min=-self.max_step, max=self.max_step)
                trial = (labels_var + step).detach().clamp(min=min_disp, max=max_disp)
                trial_energy, _, _ = self._matching_energy(
                    trial, fmap1, fmap2, fmap1_gw, fmap2_gw, anchors
                )
                accept = trial_energy < (corrected_energy - self.accept_margin)
                corrected = torch.where(accept, trial, corrected.detach())
                corrected_energy = torch.where(
                    accept, trial_energy.detach(), corrected_energy.detach()
                )

            additions = []
            addition_refs = []
            addition_valid = []
            if self.gradient_candidates > 0:
                improvement = anchor_energy.detach() - corrected_energy
                _, gradient_index = torch.topk(
                    improvement,
                    k=self.gradient_candidates,
                    dim=1,
                    largest=True,
                    sorted=True,
                )
                gradient_additions = self._select_positions(corrected, gradient_index)
                gradient_refs = self._select_positions(anchors, gradient_index)
                gradient_improvement = self._select_positions(
                    improvement, gradient_index
                )
                gradient_novelty = (gradient_additions - gradient_refs).abs()
                gradient_valid = (
                    gradient_improvement > max(self.accept_margin, 1e-6)
                ) & (gradient_novelty > 1e-4)
                additions.append(gradient_additions)
                addition_refs.append(gradient_refs)
                addition_valid.append(gradient_valid)
            else:
                gradient_additions = anchors[:, :1]

            if self.neighbor_candidates == 1 and self.diverse_fallback:
                if prob is None:
                    raise ValueError(
                        "reliable_anchor_pool_v2 requires the DPN probability volume"
                    )
                current = torch.cat((anchors, *additions), dim=1)
                topk = min(max(self.diverse_topk, 1), prob.shape[-1])
                _, peak_index = torch.topk(
                    prob.detach(), k=topk, dim=1, largest=True, sorted=True
                )
                peak = peak_index.to(anchors.dtype) + float(disp_offset)
                separation = (peak[:, :, None] - current[:, None, :]).abs().amin(dim=2)
                peak_valid = separation >= self.diversity_radius
                has_peak = peak_valid.any(dim=1, keepdim=True)
                first_valid = peak_valid.to(torch.int64).argmax(dim=1, keepdim=True)
                diverse = torch.gather(peak, dim=1, index=first_valid)
                # The coordinate is irrelevant when invalid because every
                # downstream score is masked; keep it finite for grid_sample.
                diverse = torch.where(has_peak, diverse, anchors[:, :1])
                additions.append(diverse)
                addition_refs.append(diverse)
                addition_valid.append(has_peak)

            if additions:
                candidate_pool = torch.cat((anchors, *additions), dim=1)
                reference_pool = torch.cat((anchors, *addition_refs), dim=1)
                valid_pool = torch.cat(
                    (
                        torch.ones_like(anchors, dtype=torch.bool),
                        *addition_valid,
                    ),
                    dim=1,
                )
            else:
                candidate_pool = anchors
                reference_pool = anchors
                valid_pool = torch.ones_like(anchors, dtype=torch.bool)

            final_energy, _, final_conf = self._matching_energy(
                candidate_pool, fmap1, fmap2, fmap1_gw, fmap2_gw, reference_pool
            )
            final_weights, final_sigma = self._candidate_statistics(
                final_energy, final_conf
            )
            final_weights = final_weights.masked_fill(~valid_pool, 0.0)
            final_weights = final_weights / final_weights.sum(
                dim=1, keepdim=True
            ).clamp_min(1e-6)
            final_sigma = torch.where(
                valid_pool, final_sigma, torch.full_like(final_sigma, self.sigma_max)
            )
            final_energy = torch.where(
                valid_pool, final_energy, torch.full_like(final_energy, 1e4)
            )

            # Keep the DPN anchor order unchanged. The handcrafted evidence is
            # useful for gating additions but is not calibrated well enough to
            # replace DPN ranking. Representation Correction performs the
            # learned per-pixel selection downstream.

        return {
            "labels": candidate_pool,
            "weights": final_weights,
            "sigma": final_sigma,
            "energy": final_energy,
            "valid_mask": valid_pool,
            "anchor_count": num_anchors,
        }
