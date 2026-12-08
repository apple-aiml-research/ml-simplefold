#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""MLX counterparts of ``simplefold2.model.pos_embed``. The frequency tables (``freqs``,
``bases``) are parameters here and are loaded from the checkpoint, like the PyTorch buffers."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class FourierEncoding(nn.Module):
    """Sin/cos features of every input axis, in the layout of the PyTorch module: per axis
    ``[sin(w_0 x) .. sin(w_{F-1} x), cos(w_0 x) .. cos(w_{F-1} x)]``, axes concatenated, then the
    optional projection (``mlp``)."""

    def __init__(
        self,
        in_dim: int,
        num_freqs: int = 32,
        max_period: float = 10000.0,
        include_input: bool = False,
        embed_mlp: bool = True,
        embed_dim: int | None = None,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_freqs = num_freqs
        self.max_period = max_period
        self.include_input = include_input

        self.freqs = mx.exp(
            -math.log(max_period) * mx.arange(0, num_freqs, dtype=mx.float32) / num_freqs
        )

        fourier_dim = in_dim * num_freqs * 2
        self.fourier_dim = fourier_dim + in_dim if include_input else fourier_dim

        # lists, like the PyTorch nn.Sequential: parameters mlp.0.*, mlp.1.* / mlp.2.*
        if embed_dim is not None:
            if embed_mlp:
                self.mlp = [
                    nn.Linear(self.fourier_dim, embed_dim),
                    nn.SiLU(),
                    nn.Linear(embed_dim, embed_dim),
                ]
            else:
                self.mlp = [
                    nn.Linear(self.fourier_dim, embed_dim, bias=False),
                    nn.LayerNorm(embed_dim),
                ]
            self.embed_dim = embed_dim
        else:
            self.mlp = None
            self.embed_dim = self.fourier_dim

    def __call__(self, pos):
        if pos.ndim == 1 and self.in_dim == 1:
            pos = pos[:, None]

        angles = pos[..., None].astype(mx.float32) * self.freqs  # (*, in_dim, num_freqs)
        encoded = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)
        encoded = encoded.reshape(*encoded.shape[:-2], -1)

        if self.include_input:
            encoded = mx.concatenate([encoded, pos], axis=-1)

        if self.mlp is not None:
            for layer in self.mlp:
                encoded = layer(encoded)
        return encoded


class NDimRoPE(nn.Module):
    """Rotary position encoding over several position axes (see the PyTorch ``NDimRoPE``).

    Axis ``a`` owns rotation pairs ``[a*D/(2A), (a+1)*D/(2A))``; a pair is two adjacent channels
    (even = real part, odd = imaginary part). Rotations are computed in fp32.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_axes: int,
        base: float | list[float] = 10000.0,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        head_dim = embed_dim // num_heads
        if head_dim % (2 * num_axes) != 0:
            raise ValueError(f"head_dim ({head_dim}) must be divisible by 2 * num_axes ({2 * num_axes})")
        self.head_dim = head_dim
        self.num_axes = num_axes
        self.dims_per_axis = head_dim // num_axes

        bases = [float(base)] * num_axes if isinstance(base, (int, float)) else list(base)
        if len(bases) != num_axes:
            raise ValueError(
                f"base must be a scalar or a list of length num_axes={num_axes}, got length {len(bases)}"
            )
        self.bases = mx.array(bases, dtype=mx.float32)
        self.reset_frequencies()

    def reset_frequencies(self):
        """Recompute the (A, dims_per_axis // 2) frequencies of the axes from ``bases`` (after
        loading a checkpoint). NumPy's float32 power gives the PyTorch values bit for bit; the GPU
        power is a few ulp off, which shifts the angles of large positions by ~1e-4."""
        d = self.dims_per_axis
        exponents = np.arange(0, d, 2, dtype=np.float32) / np.float32(d)
        bases = np.array(self.bases, dtype=np.float32)
        self._freqs = mx.array(np.float32(1.0) / (bases[:, None] ** exponents[None, :]))

    def rotation(self, pos):
        """cos and sin of the rotation angles for positions ``pos`` (N, S, A): two arrays of
        shape (N, 1, S, head_dim // 2)."""
        N, S, A = pos.shape
        angles = pos.astype(mx.float32)[..., None] * self._freqs  # (N, S, A, d/2)
        angles = angles.reshape(N, S, -1)[:, None]
        return mx.cos(angles), mx.sin(angles)

    @staticmethod
    def rotate(x, rotation):
        """Rotate the channel pairs of ``x`` (N, H, S, D)."""
        cos, sin = rotation
        N, H, S, D = x.shape
        xf = x.astype(mx.float32).reshape(N, H, S, D // 2, 2)
        even, odd = xf[..., 0], xf[..., 1]
        out = mx.stack([even * cos - odd * sin, even * sin + odd * cos], axis=-1)
        return out.reshape(N, H, S, D).astype(x.dtype)

    def __call__(self, xq, xk, pos_q, pos_k=None):
        rot_q = self.rotation(pos_q)
        rot_k = rot_q if pos_k is None else self.rotation(pos_k)
        return self.rotate(xq, rot_q), self.rotate(xk, rot_k)
