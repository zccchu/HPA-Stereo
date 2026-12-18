import math

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from timm.models.layers import DropPath, Mlp
from torch import nn

from .correction import StereoConditionedCorrection


def encode_grid(data, embed_dim):
    """data format: B[spatial dims]C

    Returns pos_embedding: same format with data
    """
    b, *axis, _, device, dtype = *data.shape, data.device, data.dtype
    assert embed_dim % (2 * len(axis)) == 0

    # calculate fourier encoded positions in the range of [-1, 1], for all axis
    axis_pos = list(
        map(
            lambda size: torch.linspace(
                -1.0, 1.0, steps=size, device=device, dtype=dtype
            ),
            axis,
        )
    )
    pos = torch.stack(torch.meshgrid(*axis_pos, indexing="ij"), dim=-1)

    num_bands = embed_dim // (2 * len(axis))
    pos = pos.unsqueeze(-1)
    freq_bands = torch.linspace(1.0, num_bands, num_bands, device=device, dtype=dtype)
    freq_bands = freq_bands[(*((None,) * (len(pos.shape) - 1)), Ellipsis)]
    pos_embedding = pos * freq_bands * math.pi
    pos_embedding = torch.cat([pos_embedding.sin(), pos_embedding.cos()], dim=-1)
    pos_embedding = rearrange(pos_embedding, "... n d -> ... (n d)")
    pos_embedding = repeat(pos_embedding, "... -> b ...", b=b)

    return pos_embedding


def encode_disparities(coord, N_freqs, normalizer=3.14 / 512, logscale=True):
    """
    coord: [...]D
    returns:
        [...]dim, where dim=(2*N_freqs+1)*D
    """
    if logscale:
        freq_bands = 2 ** torch.linspace(0, N_freqs - 1, N_freqs, device=coord.device)
    else:
        freq_bands = torch.linspace(1, 2 ** (N_freqs - 1), N_freqs)
    coord = coord.unsqueeze(-1) * normalizer
    freq_bands = freq_bands[(*((None,) * (len(coord.shape) - 1)), Ellipsis)]
    f_coord = coord * freq_bands
    embed = torch.cat([f_coord.sin(), f_coord.cos(), coord], dim=-1)
    embed = rearrange(embed, "... d n -> ... (d n)")

    return embed


class PredictionHead(nn.Module):
    """Very simple multi-layer perception (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


# Neural Message Passing along self edges of the NMRF graph.
class HypothesisAttention(nn.Module):
    """
    label representation:  [B, N, C]
    """

    def __init__(
        self,
        dim,
        qk_dim,
        num_heads=8,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        dropout=0.0,
        normalize_before=False,
    ):
        super().__init__()
        assert dim % num_heads == 0, (
            f"dim {dim} should be multiple times of heads {num_heads}"
        )
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.norm1 = nn.LayerNorm(dim)
        self.q, self.k, self.v = (
            nn.Linear(qk_dim, dim, bias=True),
            nn.Linear(qk_dim, dim, bias=True),
            nn.Linear(dim, dim, bias=True),
        )

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.normalize_before = normalize_before

    def _pre_norm(self, label_rep, abs_encoding, valid_mask=None):
        short_cut = label_rep
        label_rep = self.norm1(label_rep)
        q = k = torch.cat((label_rep, abs_encoding), dim=-1)

        # multi-head attention
        q, k, v = self.q(q), self.k(k), self.v(label_rep)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.num_heads)
        logits = torch.einsum("bhid, bhjd -> bhij", q, k) * self.scale
        if valid_mask is not None:
            # Spatial padding can have no valid tokens. Give such a row one
            # harmless key and zero all its outputs after attention.
            safe_valid = valid_mask.clone()
            safe_valid[:, 0] |= ~safe_valid.any(1)
            logits = logits.masked_fill(~safe_valid[:, None, None], -float("inf"))
        attn = F.softmax(logits, dim=-1)
        attn = self.attn_drop(attn)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.num_heads)
        out = torch.einsum("bhij, bhjd -> bhid", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")

        # residual connection
        label_rep = short_cut + self.proj_drop(self.proj(out))

        if valid_mask is not None:
            label_rep = label_rep.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        return label_rep

    def _post_norm(self, label_rep, abs_encoding, valid_mask=None):
        short_cut = label_rep
        q = k = torch.cat((label_rep, abs_encoding), dim=-1)

        # multi-head attention
        q, k, v = self.q(q), self.k(k), self.v(label_rep)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.num_heads)
        logits = torch.einsum("bhid, bhjd -> bhij", q, k) * self.scale
        if valid_mask is not None:
            # Spatial padding can have no valid tokens. Give such a row one
            # harmless key and zero all its outputs after attention.
            safe_valid = valid_mask.clone()
            safe_valid[:, 0] |= ~safe_valid.any(1)
            logits = logits.masked_fill(~safe_valid[:, None, None], -float("inf"))
        attn = F.softmax(logits, dim=-1)
        attn = self.attn_drop(attn)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.num_heads)
        out = torch.einsum("bhij, bhjd -> bhid", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")

        # residual connection
        label_rep = short_cut + self.proj_drop(self.proj(out))
        label_rep = self.norm1(label_rep)

        if valid_mask is not None:
            label_rep = label_rep.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        return label_rep

    def forward(self, label_rep, abs_encoding, valid_mask=None):
        """
        label_rep: [B, N, C], embedding of the candidate label
        abs_encoding: [B, N, C'], encoding of the underlying absolute disparity of the candidate label
        Returns:
            [B, N, C], aggregated message from self edges
        """
        if self.normalize_before:
            return self._pre_norm(label_rep, abs_encoding, valid_mask)
        return self._post_norm(label_rep, abs_encoding, valid_mask)


def window_mask(window_size, device=torch.device("cuda")):
    """
    Generating attention mask to prevent message passing along self edges.

    Args:
        window_size (tuple[int]): The height, width, and depth (number of candidates) of attention window
    """
    idx = torch.arange(
        0, window_size[0] * window_size[1], dtype=torch.float32, device=device
    ).view(-1, 1)
    idx = idx.expand(window_size[0] * window_size[1], window_size[2]).flatten()
    attn_mask = idx.unsqueeze(-1) - idx.unsqueeze(0)
    attn_mask = attn_mask.masked_fill(attn_mask == 0, float("-inf")).masked_fill(
        attn_mask != 0, 0.0
    )
    attn_mask.fill_diagonal_(0.0)
    return attn_mask


class StripeAttention(nn.Module):
    def __init__(
        self,
        dim,
        resolution,
        idx,
        split_size=7,
        num_heads=8,
        qk_scale=None,
        attn_drop=0.0,
    ):
        """Attention within cross-shaped windows."""
        super().__init__()
        self.dim = dim
        self.resolution = resolution
        self.split_size = split_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim**-0.5
        self.idx = idx
        if idx == -1:
            H_sp, W_sp = self.resolution, self.resolution
        elif idx == 0:
            H_sp, W_sp = self.resolution, self.split_size
        elif idx == 1:
            W_sp, H_sp = self.resolution, self.split_size
        else:
            raise ValueError(f"ERROR MODE {idx}")
        self.H_sp = H_sp
        self.W_sp = W_sp

        self.get_v = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=False
        )

        self.attn_drop = nn.Dropout(attn_drop)

    def partition_stripes(self, x):
        x = rearrange(
            x,
            "b (i hs) (j ws) n (h d) -> (b i j) h (hs ws n) d",
            hs=self.H_sp,
            ws=self.W_sp,
            h=self.num_heads,
        )
        return x

    def relative_positions(self, x, func):
        n = x.shape[3]
        x = rearrange(
            x, "b (i hs) (j ws) n d -> (b i j n) d hs ws", hs=self.H_sp, ws=self.W_sp
        )
        rpe = func(x.contiguous())  # B', C, H', W'
        rpe = torch.sum(
            rearrange(rpe, "(b n) d hs ws -> b n d hs ws", n=n), dim=1, keepdim=True
        )

        # remove the positional embedding of self edges
        mask = torch.eye(n, device=x.device, dtype=torch.bool)
        mask = (~mask).float() * (-1)
        tmp = (
            rearrange(x, "(b n) d hs ws -> b n d hs ws", n=n)
            * ((self.get_v.weight[:, 0, 1, 1])[None, None, :, None, None])
        )
        tmp = torch.einsum("jk,bkdhw->bjdhw", mask, tmp)
        rpe = rpe + tmp

        rpe = rearrange(rpe, "b n (h d) hs ws -> b h (hs ws n) d", h=self.num_heads)

        x = rearrange(x, "(b n) (h d) hs ws -> b h (hs ws n) d", n=n, h=self.num_heads)
        return x, rpe

    def forward(self, query, key, value):
        """
        query: BHWNC
        key:   BHWNC
        value: BHWNC'
        Returns:
            BHWNC
        """
        _, ht, wd, dd, _ = query.shape

        idx = self.idx
        if idx == -1:
            H_sp, W_sp = ht, wd
        elif idx == 0:
            H_sp, W_sp = ht, self.split_size
        elif idx == 1:
            H_sp, W_sp = self.split_size, wd
        else:
            raise RuntimeError(f"ERROR MODE `{idx}` in forward")
        self.H_sp = H_sp
        self.W_sp = W_sp

        ### padding for split window
        H_pad = (self.H_sp - ht % self.H_sp) % self.H_sp
        W_pad = (self.W_sp - wd % self.W_sp) % self.W_sp
        top_pad = H_pad // 2
        down_pad = H_pad - top_pad
        left_pad = W_pad // 2
        right_pad = W_pad - left_pad
        ht_ = ht + H_pad
        wd_ = wd + W_pad

        q = F.pad(query, (0, 0, 0, 0, left_pad, right_pad, top_pad, down_pad))
        k = F.pad(key, (0, 0, 0, 0, left_pad, right_pad, top_pad, down_pad))
        v = F.pad(value, (0, 0, 0, 0, left_pad, right_pad, top_pad, down_pad))

        q = self.partition_stripes(q)
        k = self.partition_stripes(k)
        v, rpe = self.relative_positions(v, self.get_v)

        ### Local attention
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # B head N C @ B head C N --> B head N N
        window_size = (self.H_sp, self.W_sp, dd)
        attn = attn + window_mask(window_size, attn.device)[None, None, ...]

        attn = nn.functional.softmax(attn, dim=-1, dtype=attn.dtype)

        attn = self.attn_drop(attn)

        x = (attn @ v) + rpe
        x = rearrange(
            x,
            "(b i j) h (hs ws n) d -> b (i hs) (j ws) n (h d)",
            i=ht_ // self.H_sp,
            j=wd_ // self.W_sp,
            hs=self.H_sp,
            ws=self.W_sp,
        )
        x = x[:, top_pad : ht + top_pad, left_pad : wd + left_pad, :, :]

        return x


class StripePropagation(nn.Module):
    def __init__(
        self,
        dim,
        qk_dim,
        v_dim,
        patches_resolution,
        num_heads,
        split_size=7,
        mlp_ratio=4.0,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        dropout=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        normalize_before=False,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.patches_resolution = patches_resolution
        self.split_size = split_size
        self.mlp_ratio = mlp_ratio
        self.v_dim = v_dim

        self.q, self.k, self.v = (
            nn.Linear(qk_dim, dim, bias=True),
            nn.Linear(qk_dim, dim, bias=True),
            nn.Linear(v_dim, dim, bias=True),
        )
        self.norm1 = norm_layer(dim)

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.attns = nn.ModuleList(
            [
                StripeAttention(
                    dim // 2,
                    resolution=self.patches_resolution,
                    idx=i,
                    split_size=split_size,
                    num_heads=num_heads // 2,
                    qk_scale=qk_scale,
                    attn_drop=attn_drop,
                )
                for i in range(2)
            ]
        )
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            out_features=dim,
            act_layer=act_layer,
            drop=dropout,
        )
        self.norm2 = norm_layer(dim)

        self.H = None
        self.W = None
        self.normalize_before = normalize_before

    def project_attention(self, tgt, context):
        tgt2 = self.norm1(tgt) if self.normalize_before else tgt
        tgt2 = rearrange(tgt2, "(b h w) n c -> b h w n c", h=self.H, w=self.W)
        if context is not None:
            q = k = torch.cat((tgt2, context), dim=-1)
        else:
            q = k = tgt2

        if self.v_dim > self.dim:
            pe = encode_grid(tgt2[:, :, :, 0, :], embed_dim=(self.v_dim - self.dim))
            pe = pe.unsqueeze(-2).repeat(1, 1, 1, tgt2.shape[-2], 1)
            v = torch.cat((tgt2, pe), dim=-1)
        else:
            v = tgt2

        return q, k, v

    def _pre_norm(self, tgt, context):
        shortcut = tgt

        q, k, v = self.project_attention(tgt, context)
        query, key, value = self.q(q), self.k(k), self.v(v)

        # cross shaped window attention
        x1 = self.attns[0](
            query[..., : self.dim // 2],
            key[..., : self.dim // 2],
            value[..., : self.dim // 2],
        )
        x2 = self.attns[1](
            query[..., self.dim // 2 :],
            key[..., self.dim // 2 :],
            value[..., self.dim // 2 :],
        )
        msg = torch.cat([x1, x2], dim=-1).reshape(tgt.shape)
        msg = self.proj_drop(self.proj(msg))
        x = shortcut + self.drop_path(msg)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

    def _post_norm(self, tgt, context):
        shortcut = tgt

        q, k, v = self.project_attention(tgt, context)
        query, key, value = self.q(q), self.k(k), self.v(v)

        # cross shaped window attention
        x1 = self.attns[0](
            query[..., : self.dim // 2],
            key[..., : self.dim // 2],
            value[..., : self.dim // 2],
        )
        x2 = self.attns[1](
            query[..., self.dim // 2 :],
            key[..., self.dim // 2 :],
            value[..., self.dim // 2 :],
        )
        msg = torch.cat([x1, x2], dim=-1).reshape(tgt.shape)
        msg = self.proj_drop(self.proj(msg))
        x = shortcut + self.drop_path(msg)
        x = self.norm1(x)
        x = x + self.drop_path(self.mlp(x))
        x = self.norm2(x)
        return x

    def forward(self, seed_rep, context):
        """
        seed_rep: [BHW,N,C], embedding of the label seed
        context: BHWNC', visual context of the label seed
        """
        if self.normalize_before:
            return self._pre_norm(seed_rep, context)
        return self._post_norm(seed_rep, context)


class AnchorPropagation(nn.Module):
    """Label seed propagation"""

    def __init__(
        self,
        embed_dim,
        cost_group,
        layers,
        norm=None,
        return_intermediate=False,
        prop_type="cswin",
    ):
        super().__init__()
        self.cost_encoder = nn.Sequential(
            nn.Linear(cost_group * 9, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.proj = nn.Linear(embed_dim + 31, embed_dim, bias=False)
        self.embed_dim = embed_dim
        self.layers = layers
        self.norm = norm
        self.return_intermediate = return_intermediate
        self.prop_type = prop_type

    @staticmethod
    def lookup_cost(cost_volume, label_seed):
        """
        cost_volume: [B*H*W,G,D], groupwise cost volume
        label_seed: [B*H*W,num_seed], integer disparity modals
        return:
            [B*H*W,num_seed,G*9], sampled cost values of the label seed
        """
        G, nd = cost_volume.shape[-2:]
        num_seed = label_seed.shape[1]
        offset = torch.arange(-4, 5, device=cost_volume.device, dtype=label_seed.dtype)
        idx = label_seed[..., None] + offset.view(1, 1, -1)  # [B*H*W,num_seed,9]
        idx = torch.clamp(idx, min=0, max=nd - 1)
        idx = idx.reshape(-1, 1, 9 * num_seed).repeat(1, G, 1)
        cost = torch.gather(cost_volume, dim=-1, index=idx)
        cost = rearrange(cost, "b h (n c) -> b n (h c)", n=num_seed)
        return cost

    def forward(self, cost_volume, label_seed, context, prob=None):
        """
        cost_volume: B*H*W,G,D, groupwise cost volume
        coord_seed: [B*H*W, num_seed], integer disparity modals
        context:    [ B,H,W,C], visual context
        prob:       [B*H*W, D], optional DPN disparity distribution for RW-TTT
        """
        # extract cost of label seeds
        N = label_seed.shape[-1]
        seed_idx = label_seed.long()
        cost = AnchorPropagation.lookup_cost(cost_volume, seed_idx)
        cost_feat = self.cost_encoder(cost)
        label_seed = label_seed.float()
        disp_encoding = encode_disparities(
            label_seed.unsqueeze(-1), N_freqs=15, normalizer=3.14 / 64
        )
        # concat & proj
        sample_embed = self.proj(torch.cat((cost_feat, disp_encoding), dim=-1))

        intermediate = []
        if self.prop_type == "cswin" and len(self.layers) > 0:
            context = repeat(context, "b h w c -> b h w n c", n=N)
            for layer in self.layers:
                sample_embed = layer(sample_embed, context)
                if self.return_intermediate:
                    intermediate.append(self.norm(sample_embed))

        if self.norm is not None:
            sample_embed = self.norm(sample_embed)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(sample_embed)

        if self.return_intermediate:
            return torch.stack(intermediate), label_seed

        return sample_embed.unsqueeze(0), label_seed


class HypothesisGraph(nn.Module):
    """Neural MRF Inference"""

    def __init__(
        self,
        cost_group,
        dim,
        layers,
        norm,
        return_intermediate=False,
    ):
        super().__init__()

        self.ffn = Mlp(dim + cost_group, dim, dim)
        self.dim = dim
        self.layers = layers
        self.norm = norm
        self.cost_group = cost_group
        self.return_intermediate = return_intermediate

    @staticmethod
    def warp_features(fmap, disp_sample, radius=4):
        """
        fmap: [B, C, H, W]
        disp_sample: tensor of dim [B*H*W, num_disp], disparity samples
        radius(int): 2*radius+1 samples will be sampled for each sample
        return:
            sampled fmap feature of dim [B, C, H, W, num_disp*(2*radius+1)]
        """
        bs, _, ht, wd = fmap.shape
        num_disp = disp_sample.shape[1]
        device = fmap.device
        with torch.no_grad():
            offset = torch.arange(
                -radius, radius + 1, dtype=disp_sample.dtype, device=disp_sample.device
            ).view(1, 1, -1)
            grid_x = disp_sample[..., None] + offset  # [B*H*W, num_disp, 2*r+1]
            grid_x = grid_x.reshape(bs, ht, wd, -1)  # [B, H, W, num_disp*(2*r+1)]
            grid_y = torch.zeros_like(grid_x)
            xs = (
                torch.arange(0, wd, device=device, dtype=torch.float32)
                .view(1, wd)
                .expand(ht, wd)
            )
            ys = (
                torch.arange(0, ht, device=device, dtype=torch.float32)
                .view(ht, 1)
                .expand(ht, wd)
            )
            grid = torch.stack((xs, ys), dim=-1).reshape(1, ht, wd, 1, 2)
            grid = grid + torch.stack(
                (-grid_x, grid_y), dim=-1
            )  # [B, H, W, num_disp*(2*r+1), 2]
            grid[..., 0] = 2 * grid[..., 0].clone() / (wd - 1) - 1
            grid[..., 1] = 2 * grid[..., 1].clone() / (ht - 1) - 1
            grid = grid.reshape(bs, ht, -1, 2)  # [B, H, W*num_disp*(2*r+1), 2]
        samples = F.grid_sample(
            fmap, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        return samples.reshape(bs, -1, ht, wd, num_disp * (2 * radius + 1))

    def match_groups(self, fmap1, warped_fmap2, num_disp):
        """
        fmap1: [B, C, H, W]
        warped_fmap2: [B, C, H, W, num_disp]
        Returns:
            local cost: [B*H*W, num_disp, G]
        """
        fmap1 = rearrange(fmap1, "b (g d) h w -> b g d h w", g=self.cost_group)
        warped_fmap2 = rearrange(
            warped_fmap2, "b (g d) h w n -> b g d h w n", g=self.cost_group
        )
        corr = (fmap1.unsqueeze(-1) * warped_fmap2).mean(
            dim=2
        )  # [B, G, H, W, num_disp]
        corr = rearrange(corr, "b g h w n -> (b h w) n g", n=num_disp)
        return corr

    @staticmethod
    def _pad_embeddings(x, ht, wd, top_pad, down_pad, left_pad, right_pad):
        x = rearrange(x, "(b h w) n c -> b h w n c", h=ht, w=wd)
        x = F.pad(x, (0, 0, 0, 0, left_pad, right_pad, top_pad, down_pad))
        x = rearrange(x, "b h w n c -> (b h w) n c")
        return x

    @staticmethod
    def _pad_candidates(x, ht, wd, top_pad, down_pad, left_pad, right_pad):
        x = rearrange(x, "(b h w) n -> b h w n", h=ht, w=wd)
        x = F.pad(x, (0, 0, left_pad, right_pad, top_pad, down_pad))
        x = rearrange(x, "b h w n -> (b h w) n")
        return x

    def forward(
        self,
        labels,
        fmap1,
        fmap2,
        fmap1_gw,
        fmap2_gw,
        candidate_context=None,
        candidate_valid=None,
    ):
        """
        labels: [B*H*W,num_disp], candidate labels (disparity)
        fmap1: [B,C,H,W]
        fmap2: [B,C,H,W]
        fmap1_gw: [B,C,H,W]
        fmap2_gw: [B,C,H,W]
        Returns:
            [B, H, W]
        """
        bs, _, ht, wd = fmap1.shape
        N = labels.shape[-1]
        warped_fmap2_gw = self.warp_features(fmap2_gw, labels, radius=0)  # [B,C,H,W,N]
        corr = self.match_groups(fmap1_gw, warped_fmap2_gw, N)  # [B*H*W,N,G]
        warped_fmap2 = self.warp_features(fmap2, labels, radius=0)  # [B,C,H,W,N]
        left_fmap = repeat(fmap1, "b c h w -> b c h w n", n=N)
        feat_concat = torch.cat((left_fmap, warped_fmap2), dim=1)
        feat_concat = rearrange(feat_concat, "b c h w n -> (b h w) n c")
        label_rep = self.ffn(torch.cat((feat_concat, corr), dim=-1))
        if candidate_context is not None:
            if candidate_context.shape != label_rep.shape:
                raise ValueError(
                    "candidate_context must match the initialized candidate "
                    f"state, got {tuple(candidate_context.shape)} and "
                    f"{tuple(label_rep.shape)}"
                )
            label_rep = label_rep + candidate_context
        left_feat_ctx = rearrange(left_fmap, "b c h w n -> (b h w) n c")
        right_feat_ctx = rearrange(warped_fmap2, "b c h w n -> (b h w) n c")

        if candidate_valid is not None:
            if (
                candidate_valid.shape != labels.shape
                or not candidate_valid.any(1).all()
            ):
                raise ValueError(
                    "candidate_valid must match labels with at least one active anchor per pixel"
                )
            label_rep = label_rep.masked_fill(~candidate_valid.unsqueeze(-1), 0.0)
        abs_encoding = encode_disparities(
            labels.unsqueeze(-1), N_freqs=15, normalizer=3.14 / 64
        )

        # pad input to multiple times of window_size (assume all swin blocks have the same window size)
        window_size = self.layers[0].window_size
        H_pad = (window_size - ht % window_size) % window_size
        W_pad = (window_size - wd % window_size) % window_size
        top_pad = H_pad // 2
        down_pad = H_pad - top_pad
        left_pad = W_pad // 2
        right_pad = W_pad - left_pad
        ht_ = ht + H_pad
        wd_ = wd + W_pad

        if H_pad > 0 or W_pad > 0:
            label_rep = self._pad_embeddings(
                label_rep, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
            abs_encoding = self._pad_embeddings(
                abs_encoding, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
            left_feat_ctx = self._pad_embeddings(
                left_feat_ctx, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
            right_feat_ctx = self._pad_embeddings(
                right_feat_ctx, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
            corr_ctx = self._pad_embeddings(
                corr, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
            if candidate_valid is not None:
                candidate_valid = self._pad_candidates(
                    candidate_valid, ht, wd, top_pad, down_pad, left_pad, right_pad
                )
            labels_ctx = self._pad_candidates(
                labels, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
        else:
            corr_ctx = corr
            labels_ctx = labels

        attn_mask = [None, None]

        intermediate = []
        return_intermediate = self.return_intermediate and self.training
        stereo_context = {
            "left_feat": left_feat_ctx,
            "right_feat": right_feat_ctx,
            "corr": corr_ctx,
            "labels": labels_ctx,
            "stage": "inference",
        }
        if candidate_valid is not None:
            stereo_context["candidate_valid"] = candidate_valid
        for idx, layer in enumerate(self.layers):
            label_rep = layer(
                label_rep,
                abs_encoding,
                attn_mask[idx % 2],
                ht_,
                wd_,
                stereo_context=stereo_context,
            )
            if return_intermediate:
                label_rep_ = rearrange(
                    label_rep, "(b h w) n c -> b h w n c", h=ht_, w=wd_
                )
                label_rep_ = label_rep_[
                    :, top_pad : top_pad + ht, left_pad : left_pad + wd, :, :
                ]
                label_rep_ = rearrange(label_rep_, "b h w n c -> (b h w) n c")
                intermediate.append(self.norm(label_rep_))

        label_rep = rearrange(label_rep, "(b h w) n c -> b h w n c", h=ht_, w=wd_)
        label_rep = label_rep[:, top_pad : top_pad + ht, left_pad : left_pad + wd, :, :]
        label_rep = rearrange(label_rep, "b h w n c -> (b h w) n c")
        if self.norm is not None:
            label_rep = self.norm(label_rep)
            if return_intermediate:
                intermediate.pop()
                intermediate.append(label_rep)

        if return_intermediate:
            output = torch.stack(intermediate)
        else:
            output = label_rep.unsqueeze(0)
        return output


class HighResolutionRefinement(HypothesisGraph):
    def forward(self, labels, fmap1, fmap2, fmap1_gw, fmap2_gw):
        """
        labels: [B,H,W]
        fmap1: [B,C,H,W]
        fmap2: [B,C,H,W]
        fmap1_gw: [B,C,H,W]
        fmap2_gw: [B,C,H,W]
        """
        bs, _, ht, wd = fmap1.shape
        labels = labels.reshape(-1, 1)
        warped_fmap2_gw = self.warp_features(fmap2_gw, labels, radius=0)  # [B,C,H,W,1]
        corr = self.match_groups(fmap1_gw, warped_fmap2_gw, 1)  # [B*H*W,1,G]
        warped_fmap2 = self.warp_features(fmap2, labels, radius=0).squeeze(
            -1
        )  # [B,C,H,W]
        feat_concat = torch.cat((fmap1, warped_fmap2), dim=1)
        feat_concat = rearrange(feat_concat, "b c h w -> (b h w) 1 c")
        label_rep = self.ffn(torch.cat((feat_concat, corr), dim=-1))
        left_feat_ctx = rearrange(fmap1, "b c h w -> (b h w) 1 c")
        right_feat_ctx = rearrange(warped_fmap2, "b c h w -> (b h w) 1 c")

        abs_encoding = encode_disparities(
            labels.unsqueeze(-1), N_freqs=15, normalizer=3.14 / 128
        )

        # pad input to multiple times of window_size (assume all swin blocks have the same window size)
        window_size = self.layers[0].window_size
        H_pad = (window_size - ht % window_size) % window_size
        W_pad = (window_size - wd % window_size) % window_size
        top_pad = H_pad // 2
        down_pad = H_pad - top_pad
        left_pad = W_pad // 2
        right_pad = W_pad - left_pad
        ht_ = ht + H_pad
        wd_ = wd + W_pad

        if H_pad > 0 or W_pad > 0:
            label_rep = self._pad_embeddings(
                label_rep, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
            abs_encoding = self._pad_embeddings(
                abs_encoding, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
            left_feat_ctx = self._pad_embeddings(
                left_feat_ctx, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
            right_feat_ctx = self._pad_embeddings(
                right_feat_ctx, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
            corr_ctx = self._pad_embeddings(
                corr, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
            labels_ctx = self._pad_candidates(
                labels, ht, wd, top_pad, down_pad, left_pad, right_pad
            )
        else:
            corr_ctx = corr
            labels_ctx = labels

        attn_mask = [None, None]

        intermediate = []
        return_intermediate = self.return_intermediate and self.training
        stereo_context = {
            "left_feat": left_feat_ctx,
            "right_feat": right_feat_ctx,
            "corr": corr_ctx,
            "labels": labels_ctx,
            "stage": "refinement",
        }
        for idx, layer in enumerate(self.layers):
            label_rep = layer(
                label_rep,
                abs_encoding,
                attn_mask[idx % 2],
                ht_,
                wd_,
                stereo_context=stereo_context,
            )
            if return_intermediate:
                label_rep_ = rearrange(
                    label_rep, "(b h w) n c -> b h w n c", h=ht_, w=wd_
                )
                label_rep_ = label_rep_[
                    :, top_pad : top_pad + ht, left_pad : left_pad + wd, :, :
                ]
                label_rep_ = rearrange(label_rep_, "b h w n c -> (b h w) n c")
                intermediate.append(self.norm(label_rep_))

        label_rep = rearrange(label_rep, "(b h w) n c -> b h w n c", h=ht_, w=wd_)
        label_rep = label_rep[:, top_pad : top_pad + ht, left_pad : left_pad + wd, :, :]
        label_rep = rearrange(label_rep, "b h w n c -> (b h w) n c")
        if self.norm is not None:
            label_rep = self.norm(label_rep)
            if return_intermediate:
                intermediate.pop()
                intermediate.append(label_rep)

        if return_intermediate:
            return torch.stack(intermediate).squeeze(-2)

        return label_rep.unsqueeze(0).squeeze(-2)


class AnchorPropagationLayer(nn.Module):
    def __init__(
        self,
        embed_dim,
        mlp_ratio,
        context_dim,
        split_size,
        n_heads,
        activation="gelu",
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        dropout=0.0,
        normalize_before=False,
    ):
        super().__init__()

        # self attention
        act_layer = _activation(activation)
        # concat seed embedding with visual context when linearly projecting to
        # query and key since visually similar pixel tends to have coherent disparities
        qk_dim = embed_dim + context_dim
        v_dim = embed_dim
        self.nmp = StripePropagation(
            embed_dim,
            qk_dim,
            v_dim,
            patches_resolution=224 // 8,
            num_heads=n_heads,
            split_size=split_size,
            mlp_ratio=mlp_ratio,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            drop_path=drop_path,
            dropout=dropout,
            act_layer=act_layer,
            normalize_before=normalize_before,
        )

    def forward(self, tgt, context):
        """
        tgt:        BHW,N,C
        context:    B,H,W,N,C
        Returns:
            BHW,N,C
        """
        # self attention
        self.nmp.H, self.nmp.W = context.shape[1:3]
        tgt = self.nmp(tgt, context=context)
        return tgt


class HypothesisLayer(nn.Module):
    def __init__(
        self,
        embed_dim,
        mlp_ratio,
        window_size,
        shift_size,
        n_heads,
        activation="gelu",
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        dropout=0.0,
        normalize_before=False,
        ttt_rank=8,
        ttt_base_lr=1.0,
        ttt_mini_batch_size=16,
        ttt_max_chunks=32,
        ttt_hard_token_ratio=0.5,
        ttt_use_spatial_fusion=True,
        ttt_fusion_kernels=(1, 3, 5),
        ttt_dropout=0.0,
        ttt_use_diag=True,
        ttt_target_mode="epipolar",
        ttt_stop_grad_target=True,
        ttt_use_confidence_weight=True,
        ttt_use_residual=True,
        cost_group=32,
        ttt_epipolar_target_style="split_ln",
        ttt_corr_lambda=0.5,
        ttt_loss_type="smooth_l1",
        ttt_smooth_l1_beta=1.0,
        ttt_router_loss_weight_conf=True,
    ):
        super().__init__()

        # self attention
        _activation(activation)
        qk_dim = embed_dim + 31
        self.window_size = window_size
        self.shift_size = shift_size
        # attend to proposals of the same pixel to suppress non-accurate proposals
        self.self_nmp = HypothesisAttention(
            embed_dim,
            qk_dim,
            n_heads,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            drop_path=drop_path,
            dropout=dropout,
            normalize_before=normalize_before,
        )
        # attend to neighbor pixels to extract feature
        self.nmp = StereoConditionedCorrection(
            dim=embed_dim,
            qkv_dim=qk_dim,
            num_heads=n_heads,
            rank=ttt_rank,
            mini_batch_size=ttt_mini_batch_size,
            max_chunks=ttt_max_chunks,
            base_lr=ttt_base_lr,
            hard_token_ratio=ttt_hard_token_ratio,
            use_spatial_fusion=ttt_use_spatial_fusion,
            fusion_kernels=ttt_fusion_kernels,
            dropout=ttt_dropout,
            mlp_ratio=mlp_ratio,
            normalize_before=normalize_before,
            target_mode=ttt_target_mode,
            stop_grad_target=ttt_stop_grad_target,
            use_confidence_weight=ttt_use_confidence_weight,
            use_diag=ttt_use_diag,
            drop_path=drop_path,
            cost_group=cost_group,
            use_residual=ttt_use_residual,
            epipolar_target_style=ttt_epipolar_target_style,
            corr_lambda=ttt_corr_lambda,
            ttt_loss_type=ttt_loss_type,
            smooth_l1_beta=ttt_smooth_l1_beta,
            router_loss_weight_conf=ttt_router_loss_weight_conf,
        )

    def forward(self, tgt, abs_encoding, attn_mask, ht, wd, stereo_context=None):
        """
        tgt: B*H*W,N,C
        abs_encoding: B*H*W,N,C
        """
        valid_mask = (
            None if stereo_context is None else stereo_context.get("candidate_valid")
        )
        tgt = self.self_nmp(tgt, abs_encoding=abs_encoding, valid_mask=valid_mask)
        self.nmp.H, self.nmp.W = ht, wd
        tgt = self.nmp(
            tgt,
            abs_encoding=abs_encoding,
            attn_mask=attn_mask,
            stereo_context=stereo_context,
        )
        return tgt


class RefinementBlock(nn.Module):
    def __init__(
        self,
        dim,
        mlp_ratio,
        window_size,
        shift_size,
        n_heads,
        activation="gelu",
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        dropout=0.0,
        normalize_before=False,
        ttt_rank=8,
        ttt_base_lr=1.0,
        ttt_mini_batch_size=16,
        ttt_max_chunks=32,
        ttt_hard_token_ratio=0.5,
        ttt_use_spatial_fusion=True,
        ttt_fusion_kernels=(1, 3, 5),
        ttt_dropout=0.0,
        ttt_use_diag=True,
        ttt_target_mode="epipolar",
        ttt_stop_grad_target=True,
        ttt_use_confidence_weight=True,
        ttt_use_residual=True,
        cost_group=32,
        ttt_epipolar_target_style="split_ln",
        ttt_corr_lambda=0.5,
        ttt_loss_type="smooth_l1",
        ttt_smooth_l1_beta=1.0,
        ttt_router_loss_weight_conf=True,
    ):
        super().__init__()

        _activation(activation)
        qk_dim = dim + 31
        self.window_size = window_size
        self.shift_size = shift_size
        self.nmp = StereoConditionedCorrection(
            dim=dim,
            qkv_dim=qk_dim,
            num_heads=n_heads,
            rank=ttt_rank,
            mini_batch_size=ttt_mini_batch_size,
            max_chunks=ttt_max_chunks,
            base_lr=ttt_base_lr,
            hard_token_ratio=ttt_hard_token_ratio,
            use_spatial_fusion=ttt_use_spatial_fusion,
            fusion_kernels=ttt_fusion_kernels,
            dropout=ttt_dropout,
            mlp_ratio=mlp_ratio,
            normalize_before=normalize_before,
            target_mode=ttt_target_mode,
            stop_grad_target=ttt_stop_grad_target,
            use_confidence_weight=ttt_use_confidence_weight,
            use_diag=ttt_use_diag,
            drop_path=drop_path,
            cost_group=cost_group,
            use_residual=ttt_use_residual,
            epipolar_target_style=ttt_epipolar_target_style,
            corr_lambda=ttt_corr_lambda,
            ttt_loss_type=ttt_loss_type,
            smooth_l1_beta=ttt_smooth_l1_beta,
            router_loss_weight_conf=ttt_router_loss_weight_conf,
        )

    def forward(self, tgt, abs_encoding, attn_mask, ht, wd, stereo_context=None):
        """
        tgt:        [B*H*W,1,C]
        context:    [B*H*W,1,C]
        """
        self.nmp.H, self.nmp.W = ht, wd
        tgt = self.nmp(
            tgt,
            abs_encoding=abs_encoding,
            attn_mask=attn_mask,
            stereo_context=stereo_context,
        )
        return tgt


def _activation(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return nn.ReLU
    if activation == "gelu":
        return nn.GELU
    if activation == "glu":
        return nn.GLU
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")
