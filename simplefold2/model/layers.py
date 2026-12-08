#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

from functools import lru_cache

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

# FlexAttention kernels for the block-local attention of the atom trunks, compiled on first use.
_FLEX_ATTN = None
_FLEX_ATTN_SEPARATE = None
_CREATE_BLOCK_MASK = None


def _get_flex_attention(separate_cache: bool = False):
    global _FLEX_ATTN, _FLEX_ATTN_SEPARATE
    if separate_cache:
        if _FLEX_ATTN_SEPARATE is None:
            _FLEX_ATTN_SEPARATE = torch.compile(_flex_attention_separate, dynamic=True)
        return _FLEX_ATTN_SEPARATE
    if _FLEX_ATTN is None:
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX_ATTN = torch.compile(flex_attention, dynamic=True)
    return _FLEX_ATTN


def _flex_attention_separate(q, k, v, block_mask):
    """``flex_attention`` behind a function of our own, which torch.compile caches separately.

    torch.compile keeps one cache of compiled versions (at most 8) and of seen input shapes per
    Python function, and E1 compiles ``flex_attention`` too. Atom trunks with other attention
    shapes than the structure model's (the confidence model's) use this function, so that they
    cannot change which compiled versions E1 and the structure model run, nor push E1 past the
    limit to uncompiled, numerically different attention.
    """
    from torch.nn.attention.flex_attention import flex_attention

    return flex_attention(q, k, v, block_mask=block_mask)


def _get_create_block_mask():
    # Compiled, because the eager version materialises an (n, n) intermediate. Always using the
    # compiled version also keeps flex_attention from recompiling.
    global _CREATE_BLOCK_MASK
    if _CREATE_BLOCK_MASK is None:
        from torch.nn.attention.flex_attention import create_block_mask

        _CREATE_BLOCK_MASK = torch.compile(create_block_mask)
    return _CREATE_BLOCK_MASK


@lru_cache(maxsize=64)
def _local_block_mask(n: int, n_queries: int, n_keys: int, device: str):
    """BlockMask with the pattern of ``HomogenTrunk.create_local_attn_bias``: query block
    ``bq = q // n_queries`` attends to keys ``[bq*nq - (nk-nq)//2, bq*nq + (nq+nk)//2)``."""
    off_lo = (n_keys - n_queries) // 2
    off_hi = (n_queries + n_keys) // 2

    def mask_mod(b, h, q_idx, kv_idx):
        base = (q_idx // n_queries) * n_queries
        return (kv_idx >= base - off_lo) & (kv_idx < base + off_hi)

    return _get_create_block_mask()(mask_mod, None, None, n, n, device=device)


def _flex_local_attention(q, k, v, n_queries, n_keys, separate_cache=False):
    """Fused block-local attention via FlexAttention. q,k,v: (B, H, N, Dh) -> (B, H, N, Dh)."""
    bm = _local_block_mask(q.shape[-2], int(n_queries), int(n_keys), str(q.device))
    return _get_flex_attention(separate_cache)(q, k, v, block_mask=bm)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class EfficientSelfAttentionLayer(nn.Module):
    """Multi-head self-attention with QK-norm and rotary position encoding.

    Uses ``scaled_dot_product_attention`` for global attention and FlexAttention for the
    block-local attention of the atom trunks.
    """

    def __init__(
        self,
        hidden_size,
        num_heads=8,
        qkv_bias=False,
        proj_bias=True,
        qk_norm=True,
        pos_embedder=None,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_bias)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=proj_bias)

        self.q_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()

        self.pos_embedder = pos_embedder

    def forward(self, x, **kwargs):
        B, N, C = x.shape
        attn_mask = kwargs.get("attention_mask", None)
        flex_local = kwargs.get("flex_local", None)
        pos = kwargs.get("pos")

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = rearrange(qkv, "b n t h c -> t b h n c")
        q, k, v = qkv.unbind(0)

        if attn_mask is not None:
            attn_mask = attn_mask.to(dtype=q.dtype)

        if self.pos_embedder and pos is not None:
            q, k = self.pos_embedder(q, k, pos)

        q, k = self.q_norm(q), self.k_norm(k)

        if flex_local is not None:
            x = _flex_local_attention(q, k, v, *flex_local)
        else:
            x = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class SwiGLUFeedForward(nn.Module):
    def __init__(
        self,
        dim,
        hidden_dim,
        multiple_of=256,
        bias=True,
    ):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(dim, hidden_dim, bias=bias)
        self.w2 = nn.Linear(hidden_dim, dim, bias=bias)
        self.w3 = nn.Linear(dim, hidden_dim, bias=bias)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class AdaLNProjector(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x):
        return self.adaLN_modulation(x)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8):
        """Root Mean Square Layer Normalization.

        :param d: model size
        :param eps: epsilon value, default 1e-8
        """
        super().__init__()

        self.eps = eps
        self.d = d
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        norm_x = x.norm(2, dim=-1, keepdim=True, dtype=x.dtype)
        rms_x = norm_x * self.d ** (-1.0 / 2)
        x_normed = x / (rms_x + self.eps)
        return self.scale * x_normed


class LinearProjector(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_size: int,
        bias: bool = True,
    ):
        super().__init__()
        self.proj = nn.Linear(in_features, hidden_size, bias=bias)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x))
