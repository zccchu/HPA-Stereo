import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_heads(x, num_heads):
    """[B,C,H,W] -> [B*H*heads,W,C/heads]."""
    b, c, h, w = x.shape
    if c % num_heads != 0:
        raise ValueError(f"channel dimension {c} is not divisible by {num_heads}")
    x = x.reshape(b, num_heads, c // num_heads, h, w)
    return x.permute(0, 3, 1, 4, 2).reshape(b * h * num_heads, w, c // num_heads)


def _combine_heads(x, batch_size, height, width, num_heads):
    """[B*H*heads,W,C/heads] -> [B,C,H,W]."""
    head_dim = x.shape[-1]
    x = x.reshape(batch_size, height, num_heads, width, head_dim)
    return x.permute(0, 2, 4, 1, 3).reshape(
        batch_size, num_heads * head_dim, height, width
    )


class EpipolarCrossAttention(nn.Module):
    """Bidirectional horizontal attention constrained by signed disparity."""

    def __init__(self, dim, num_heads, min_disp, max_disp):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.min_disp = int(min_disp)
        self.max_disp = int(max_disp)
        self.norm = nn.GroupNorm(1, dim)
        self.q = nn.Conv2d(dim, dim, 1, bias=False)
        self.k = nn.Conv2d(dim, dim, 1, bias=False)
        self.v = nn.Conv2d(dim, dim, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def _cross_view(self, query, key, value, valid_mask):
        b, _, h, w = query.shape
        q = _as_heads(self.q(self.norm(query)), self.num_heads)
        k = _as_heads(self.k(self.norm(key)), self.num_heads)
        v = _as_heads(self.v(self.norm(value)), self.num_heads)
        score = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(q.shape[-1])
        score = score.masked_fill(~valid_mask.view(1, w, w), -1e4)
        probability = torch.softmax(score, dim=-1)
        out = torch.bmm(probability, v)
        out = _combine_heads(out, b, h, w, self.num_heads)
        return self.proj(out)

    def forward(self, left, right):
        width = left.shape[-1]
        coordinate = torch.arange(width, device=left.device)
        # For left x and right y, disparity is x-y in the 1/8 grid.
        disparity = coordinate[:, None] - coordinate[None, :]
        valid_lr = (disparity >= self.min_disp) & (disparity < self.max_disp)
        valid_rl = valid_lr.transpose(0, 1)
        residual_left = self._cross_view(left, right, right, valid_lr)
        residual_right = self._cross_view(right, left, left, valid_rl)
        scale = torch.tanh(self.gate)
        return left + scale * residual_left, right + scale * residual_right


class ScanlineAttention(nn.Module):
    """Low-cost horizontal self-attention used at the middle scale."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = int(num_heads)
        self.norm = nn.GroupNorm(1, dim)
        self.qkv = nn.Conv2d(dim, 3 * dim, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, feature):
        b, c, h, w = feature.shape
        q, k, v = self.qkv(self.norm(feature)).chunk(3, dim=1)
        q = _as_heads(q, self.num_heads)
        k = _as_heads(k, self.num_heads)
        v = _as_heads(v, self.num_heads)
        score = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(q.shape[-1])
        out = torch.bmm(torch.softmax(score, dim=-1), v)
        out = _combine_heads(out, b, h, w, self.num_heads)
        return feature + torch.tanh(self.gate) * self.proj(out)


class SceneAttention(nn.Module):
    """A single global attention block at the inexpensive 1/32 scale."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )
        self.attn_gate = nn.Parameter(torch.zeros(()))
        self.ffn_gate = nn.Parameter(torch.zeros(()))

    def forward(self, feature):
        b, c, h, w = feature.shape
        token = feature.flatten(2).transpose(1, 2)
        norm = self.norm1(token)
        update = self.attn(norm, norm, norm, need_weights=False)[0]
        token = token + torch.tanh(self.attn_gate) * update
        token = token + torch.tanh(self.ffn_gate) * self.ffn(self.norm2(token))
        return token.transpose(1, 2).reshape(b, c, h, w)


class ScaleFusion(nn.Module):
    """S2M2-style learned fusion between adjacent pyramid resolutions."""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2 * dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
            nn.Sigmoid(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(2 * dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
        )

    def forward(self, fine, coarse):
        coarse = F.interpolate(
            coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False
        )
        joined = torch.cat((fine, coarse), dim=1)
        weight = self.gate(joined).clamp(0.01, 0.99)
        return weight * fine + (1.0 - weight) * coarse + self.residual(joined)


class EpipolarEncoder(nn.Module):
    """GREAT matching interaction with S2M2-style gated scale fusion."""

    def __init__(self, input_dim, hidden_dim, num_heads, min_disp, max_disp):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, 1, bias=False),
            nn.GroupNorm(1, hidden_dim),
            nn.GELU(),
        )
        self.epipolar = EpipolarCrossAttention(
            hidden_dim, num_heads, min_disp=min_disp, max_disp=max_disp
        )
        self.middle_down = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, hidden_dim),
            nn.GELU(),
        )
        self.middle_attention = ScanlineAttention(hidden_dim, num_heads)
        self.low_down = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, hidden_dim),
            nn.GELU(),
        )
        self.low_attention = SceneAttention(hidden_dim, num_heads)
        self.fuse_middle = ScaleFusion(hidden_dim)
        self.fuse_high = ScaleFusion(hidden_dim)
        self.output_proj = nn.Conv2d(hidden_dim, input_dim, 1, bias=False)
        self.output_gate = nn.Parameter(torch.zeros(()))

    def _multiscale_features(self, feature):
        middle = self.middle_attention(self.middle_down(feature))
        low = self.low_attention(self.low_down(middle))
        middle = self.fuse_middle(middle, low)
        return self.fuse_high(feature, middle)

    def forward(self, left, right):
        left_hidden = self.input_proj(left)
        right_hidden = self.input_proj(right)
        left_hidden, right_hidden = self.epipolar(left_hidden, right_hidden)
        left_context = self._multiscale_features(left_hidden)
        right_context = self._multiscale_features(right_hidden)
        scale = torch.tanh(self.output_gate)
        left_out = left + scale * self.output_proj(left_context)
        right_out = right + scale * self.output_proj(right_context)
        return left_out, right_out, left_context, right_context


class HypothesisExcitation(nn.Module):
    """Candidate-wise identification and reliability estimation.

    Candidate coordinates are never modified here.  The module produces a
    representation residual, a per-subpixel ranking prior, and uncertainty
    statistics used by the refinement gate.
    """

    def __init__(
        self,
        feature_dim,
        embed_dim,
        num_heads,
        min_disp,
        max_disp,
        context_gate_init=0.0,
        prior_scale_init=0.25,
        dustbin_init=-2.0,
        evidence_cfg=None,
    ):
        super().__init__()
        self.min_disp = float(min_disp // 8)
        self.max_disp = float(max_disp // 8)
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, embed_dim), nn.GELU(), nn.LayerNorm(embed_dim)
        )
        # coordinate, weight, sigma, energy, cosine evidence, diversity
        self.stat_proj = nn.Sequential(
            nn.Linear(6, embed_dim), nn.GELU(), nn.LayerNorm(embed_dim)
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        self.context_out = nn.Linear(embed_dim, embed_dim)
        self.score_head = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 8 * 8)
        )
        self.dustbin_head = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 8 * 8)
        )
        nn.init.constant_(self.dustbin_head[-1].bias, float(dustbin_init))
        self.context_gate = nn.Parameter(torch.tensor(float(context_gate_init)))
        self.prior_scale = nn.Parameter(torch.tensor(float(prior_scale_init)))

    @staticmethod
    def _warp_right(feature, labels):
        b, _, h, w = feature.shape
        n = labels.shape[1]
        disparity = labels.reshape(b, h, w, n)
        xs = torch.arange(w, device=feature.device, dtype=disparity.dtype)
        ys = torch.arange(h, device=feature.device, dtype=disparity.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        sample_x = xx.view(1, h, w, 1) - disparity
        sample_y = yy.view(1, h, w, 1).expand_as(sample_x)
        grid_x = 2.0 * sample_x / max(w - 1, 1) - 1.0
        grid_y = 2.0 * sample_y / max(h - 1, 1) - 1.0
        grid = torch.stack((grid_x, grid_y), dim=-1).reshape(b, h, w * n, 2)
        sampled = F.grid_sample(
            feature, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        return sampled.reshape(b, feature.shape[1], h, w, n)

    def forward(
        self,
        labels,
        left_feature,
        right_feature,
        weights=None,
        sigma=None,
        energy=None,
        valid_mask=None,
        mask_statistics=False,
    ):
        b, c, h, w = left_feature.shape
        n = labels.shape[1]
        if weights is None:
            weights = torch.full_like(labels, 1.0 / max(n, 1))
        if sigma is None:
            sigma = torch.ones_like(labels)
        if energy is None:
            energy = torch.zeros_like(labels)
        if valid_mask is None:
            valid_mask = torch.ones_like(labels, dtype=torch.bool)

        left_norm = F.normalize(left_feature, dim=1)
        right_warped = self._warp_right(F.normalize(right_feature, dim=1), labels)
        cosine = (left_norm.unsqueeze(-1) * right_warped).mean(dim=1)
        if mask_statistics:
            # The channel reduction already produces [B,H,W,N]. Permuting it
            # again mixes spatial positions and candidate slots, allowing an
            # inactive sample to change another pixel's valid evidence.
            cosine = cosine.reshape(-1, n)
        else:
            cosine = cosine.permute(0, 2, 3, 1).reshape(-1, n)

        distance = (labels[:, :, None] - labels[:, None, :]).abs()
        eye = torch.eye(n, device=labels.device, dtype=torch.bool).unsqueeze(0)
        if mask_statistics:
            distance = distance.masked_fill(~valid_mask[:, None], float("inf"))
        diversity = distance.masked_fill(eye, float("inf")).amin(dim=-1)
        if mask_statistics:
            diversity = torch.where(
                torch.isfinite(diversity), diversity, torch.zeros_like(diversity)
            )
        if n == 1:
            diversity = torch.zeros_like(diversity)

        span = max(self.max_disp - self.min_disp, 1.0)
        coordinate = 2.0 * (labels - self.min_disp) / span - 1.0
        normalized_sigma = sigma / sigma.detach().mean(dim=1, keepdim=True).clamp_min(
            1e-4
        )
        normalized_energy = energy - energy.mean(dim=1, keepdim=True)
        if mask_statistics:
            count = valid_mask.sum(1, keepdim=True).clamp_min(1)
            sigma_mean = (
                sigma.detach().masked_fill(~valid_mask, 0).sum(1, keepdim=True) / count
            )
            energy_mean = (
                energy.masked_fill(~valid_mask, 0).sum(1, keepdim=True) / count
            )
            normalized_sigma = sigma / sigma_mean.clamp_min(1e-4)
            normalized_energy = energy - energy_mean
        statistics = torch.stack(
            (
                coordinate,
                torch.log(weights.clamp_min(1e-6)),
                normalized_sigma,
                normalized_energy,
                cosine,
                diversity / span,
            ),
            dim=-1,
        )
        if mask_statistics:
            statistics = statistics.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        left_token = left_feature.permute(0, 2, 3, 1).reshape(-1, c)
        token = self.stat_proj(statistics) + self.feature_proj(left_token).unsqueeze(1)
        norm = self.norm(token)
        token = (
            token
            + self.attention(
                norm,
                norm,
                norm,
                key_padding_mask=~valid_mask,
                need_weights=False,
            )[0]
        )
        token = token + self.ffn(self.ffn_norm(token))

        candidate_logits = self.score_head(token)
        candidate_logits = candidate_logits.masked_fill(~valid_mask.unsqueeze(-1), -1e4)
        pooled = token.mean(dim=1)
        if mask_statistics:
            pooled = token.masked_fill(~valid_mask.unsqueeze(-1), 0).sum(1)
            pooled = pooled / valid_mask.sum(1, keepdim=True).clamp_min(1)
        dustbin_logits = self.dustbin_head(pooled).unsqueeze(1)
        joint_probability = torch.softmax(
            torch.cat((candidate_logits, dustbin_logits), dim=1), dim=1
        )
        candidate_probability = joint_probability[:, :-1]
        dustbin_probability = joint_probability[:, -1]
        entropy = -(
            joint_probability * torch.log(joint_probability.clamp_min(1e-6))
        ).sum(dim=1) / math.log(n + 1.0)
        if mask_statistics:
            denominator = (
                (valid_mask.sum(1, keepdim=True).float() + 1).log().clamp_min(1e-6)
            )
            entropy = (
                -(joint_probability * joint_probability.clamp_min(1e-6).log()).sum(1)
                / denominator
            )
        concentration = candidate_probability.amax(dim=1)
        uncertainty = (
            0.5 * entropy + 0.3 * dustbin_probability + 0.2 * (1.0 - concentration)
        ).mean(dim=-1)
        dustbin = dustbin_probability.mean(dim=-1)

        context = torch.tanh(self.context_gate) * self.context_out(token)
        context = context * valid_mask.unsqueeze(-1).to(context.dtype)
        ranking_prior = self.prior_scale * candidate_logits
        result = {
            "context": context,
            "logits": candidate_logits,
            "dustbin_logits": dustbin_logits,
            "ranking_prior": ranking_prior,
            "uncertainty": uncertainty,
            "dustbin": dustbin,
            "entropy": entropy.mean(dim=-1),
            "valid_mask": valid_mask,
        }
        return result
