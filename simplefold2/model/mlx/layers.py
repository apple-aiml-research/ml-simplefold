#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""MLX counterparts of ``simplefold2.model.layers``."""

import mlx.core as mx
import mlx.nn as nn

# Bias of the masked keys in ``HomogenTrunk.create_local_attn_bias``.
LOCAL_ATTN_INF = 1e10


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


def create_local_attn_bias(n: int, n_queries: int, n_keys: int, inf: float = LOCAL_ATTN_INF) -> mx.array:
    """Additive (n, n) bias of the block-local pattern, as ``HomogenTrunk.create_local_attn_bias``."""
    base = (mx.arange(n)[:, None] // n_queries) * n_queries
    k = mx.arange(n)[None, :]
    keep = (k >= base - (n_keys - n_queries) // 2) & (k < base + (n_queries + n_keys) // 2)
    return mx.where(keep, 0.0, -inf)


def local_window_indices(n: int, n_queries: int, n_keys: int):
    """Key windows of the block-local pattern: query block ``b`` attends to the keys
    ``[b*nq - (nk-nq)//2, b*nq + (nq+nk)//2)`` that lie in ``[0, n)``. Returns the key indices
    (n_blocks, window), clipped into ``[0, n)``, and the mask of the keys inside ``[0, n)``."""
    off_lo, off_hi = (n_keys - n_queries) // 2, (n_queries + n_keys) // 2
    n_blocks = -(-n // n_queries)
    idx = mx.arange(n_blocks)[:, None] * n_queries - off_lo + mx.arange(off_lo + off_hi)[None, :]
    valid = (idx >= 0) & (idx < n)
    return mx.clip(idx, 0, n - 1), valid


def local_attention(q, k, v, n_queries: int, n_keys: int, scale: float):
    """Block-local attention over gathered key windows, with memory linear in the sequence
    length (the counterpart of the FlexAttention kernel). q, k, v: (B, H, N, Dh)."""
    B, H, N, Dh = q.shape
    idx, valid = local_window_indices(N, n_queries, n_keys)
    n_blocks, window = idx.shape
    pad = n_blocks * n_queries - N
    if pad:
        q = mx.pad(q, [(0, 0), (0, 0), (0, pad), (0, 0)])
    q = q.reshape(B * H, n_blocks, n_queries, Dh)
    k = mx.take(k, idx.reshape(-1), axis=2).reshape(B * H, n_blocks, window, Dh)
    v = mx.take(v, idx.reshape(-1), axis=2).reshape(B * H, n_blocks, window, Dh)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=valid[None, :, None, :])
    return out.reshape(B, H, n_blocks * n_queries, Dh)[:, :, :N]


class EfficientSelfAttentionLayer(nn.Module):
    """Multi-head self-attention with rotary position encoding followed by QK-norm.

    Global attention by default; block-local with ``local_window=(n_queries, n_keys)``, or with
    an additive ``attention_mask``. ``rope`` is a rotation built by ``NDimRoPE.rotation``
    (otherwise it is built from ``pos``).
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
        self.softmax_scale = head_dim**-0.5

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_bias)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=proj_bias)

        self.q_norm = RMSNorm(head_dim) if qk_norm else None
        self.k_norm = RMSNorm(head_dim) if qk_norm else None

        self.pos_embedder = pos_embedder

    def __call__(self, x, pos=None, rope=None, attention_mask=None, local_window=None, **kwargs):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.pos_embedder is not None:
            if rope is None and pos is not None:
                rope = self.pos_embedder.rotation(pos)
            if rope is not None:
                q, k = self.pos_embedder.rotate(q, rope), self.pos_embedder.rotate(k, rope)

        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)

        if local_window is not None:
            x = local_attention(q, k, v, *local_window, scale=self.softmax_scale)
        else:
            x = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.softmax_scale, mask=attention_mask
            )

        x = x.transpose(0, 2, 1, 3).reshape(B, N, C)
        return self.proj(x)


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

    def __call__(self, x):
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class AdaLNProjector(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        # a list, like the PyTorch nn.Sequential: parameters adaLN_modulation.1.*
        self.adaLN_modulation = [nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True)]

    def __call__(self, x):
        for layer in self.adaLN_modulation:
            x = layer(x)
        return x


class RMSNorm(nn.Module):
    """``scale * x / (rms(x) + eps)``: the epsilon is added to the RMS, not under the square
    root, so this is not ``mlx.nn.RMSNorm``."""

    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.d = d
        self.scale = mx.ones((d,))

    def __call__(self, x):
        norm_x = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True))
        rms_x = norm_x * self.d ** (-1.0 / 2)
        x_normed = x / (rms_x + self.eps)
        return self.scale * x_normed


class LinearProjector(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, bias: bool = True):
        super().__init__()
        self.proj = nn.Linear(in_features, hidden_size, bias=bias)
        self.norm = nn.LayerNorm(hidden_size)

    def __call__(self, x):
        return self.norm(self.proj(x))
