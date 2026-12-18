import torch
import torch.nn as nn


class LocalProbabilityAggregation(nn.Module):
    """Select a disparity mode from an irregular sparse candidate set.

    Candidate logits are first normalized over valid candidates.  Every
    candidate then acts as a possible mode centre and collects probability
    mass from nearby candidates with a Gaussian kernel.  The centre with the
    largest accumulated mass defines the dominant mode, and the returned
    disparity is the probability-weighted mean inside that mode.

    Unlike dense dominant-mode estimators, this module does not assume
    integer, ordered, non-negative, or uniformly spaced disparities.
    """

    def __init__(
        self,
        radius_px=1.0,
        temperature=1.0,
        disparity_scale=8.0,
        invalid_logit=-1e3,
        eps=1e-6,
    ):
        super().__init__()
        if radius_px <= 0:
            raise ValueError("radius_px must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.radius_px = float(radius_px)
        self.temperature = float(temperature)
        self.disparity_scale = float(disparity_scale)
        self.invalid_logit = float(invalid_logit)
        self.eps = float(eps)

    def forward(self, candidates, logits):
        """Aggregate candidates with shape ``[..., num_candidates]``."""
        if candidates.shape != logits.shape:
            raise ValueError(
                "candidates and logits must have identical shapes, got "
                f"{tuple(candidates.shape)} and {tuple(logits.shape)}"
            )
        if candidates.ndim < 2:
            raise ValueError("candidate tensors must include a candidate axis")

        valid = (
            torch.isfinite(candidates)
            & torch.isfinite(logits)
            & (logits > self.invalid_logit)
        )
        any_valid = valid.any(dim=-1)
        masked_logits = (logits / self.temperature).masked_fill(~valid, -1e4)
        probability = torch.softmax(masked_logits, dim=-1)
        probability = probability * valid.to(probability.dtype)
        probability = probability / probability.sum(dim=-1, keepdim=True).clamp_min(
            self.eps
        )

        # Compute the affinity in fp32 so a small modal radius remains stable
        # when the surrounding model is evaluated under mixed precision.
        candidate_fp32 = candidates.float()
        distance_px = (
            candidate_fp32.unsqueeze(-1) - candidate_fp32.unsqueeze(-2)
        ).abs() * self.disparity_scale
        affinity = torch.exp(-0.5 * (distance_px / self.radius_px).square())
        pair_valid = valid.unsqueeze(-1) & valid.unsqueeze(-2)
        affinity = affinity * pair_valid.to(affinity.dtype)

        probability_fp32 = probability.float()
        modal_mass = (affinity * probability_fp32.unsqueeze(-2)).sum(dim=-1)
        modal_mass = modal_mass.masked_fill(~valid, -1.0)
        centre_index = modal_mass.argmax(dim=-1, keepdim=True)

        gather_index = centre_index.unsqueeze(-1).expand(
            *centre_index.shape, candidates.shape[-1]
        )
        membership = torch.gather(affinity, dim=-2, index=gather_index).squeeze(-2)
        modal_probability = membership * probability_fp32
        modal_probability = modal_probability / modal_probability.sum(
            dim=-1, keepdim=True
        ).clamp_min(self.eps)
        modal_disparity = (modal_probability * candidate_fp32).sum(dim=-1)

        # There should always be at least one valid candidate in HPA-Stereo,
        # but retain a deterministic fallback for malformed external inputs.
        fallback_index = masked_logits.argmax(dim=-1, keepdim=True)
        fallback = torch.gather(candidates, dim=-1, index=fallback_index).squeeze(-1)
        modal_disparity = torch.where(
            any_valid, modal_disparity.to(candidates.dtype), fallback
        )
        selected_mass = torch.gather(modal_mass, dim=-1, index=centre_index).squeeze(-1)

        return {
            "disparity": modal_disparity,
            "probability": probability,
            "modal_probability": modal_probability.to(probability.dtype),
            "modal_mass": selected_mass.to(probability.dtype),
            "centre_index": centre_index.squeeze(-1),
            "valid_mask": valid,
        }
