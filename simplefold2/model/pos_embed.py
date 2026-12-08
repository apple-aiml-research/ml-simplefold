#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

import math

import torch
from torch import nn


class FourierEncoding(nn.Module):
    """Fourier (sinusoidal) positional encoding for arbitrary-dimensional inputs.

    Encodes each input axis independently with a bank of sin/cos features at
    different frequencies, then concatenates across axes. Optionally projects
    the output to a fixed embed_dim via a learned projection, or returns the raw
    Fourier features.

    Args:
        in_dim: Number of input axes.
        num_freqs: Number of frequency bands per axis.
        max_period: Controls the minimum frequency via exp(-log(max_period)*i/num_freqs).
            Equivalent to the RoPE base. Default: 10000.
        include_input: If True, concatenate the raw input to the output.
            Default: False.
        embed_mlp: If True, the projection is a 2-layer SiLU MLP; otherwise a
            bias-free linear layer followed by LayerNorm.
        embed_dim: If set, project the Fourier features to this dimension. If None,
            the raw Fourier features are returned. Default: None.

    ``self.embed_dim`` is the output dimension: ``embed_dim`` if set, else
    ``in_dim * num_freqs * 2`` (+ ``in_dim`` if ``include_input``).
    """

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

        # Frequency schedule: exp(-log(max_period) * i / num_freqs), i in [0, num_freqs)
        # Equivalent to log-spaced bands from 1 down to max_period^{-1}.
        half = num_freqs
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
        )  # (num_freqs,)
        self.register_buffer("freqs", freqs)

        fourier_dim = in_dim * num_freqs * 2
        self.fourier_dim = fourier_dim + in_dim if include_input else fourier_dim

        # Optional projection to embed_dim
        if embed_dim is not None:
            if embed_mlp:
                self.mlp = nn.Sequential(
                    nn.Linear(self.fourier_dim, embed_dim),
                    nn.SiLU(),
                    nn.Linear(embed_dim, embed_dim),
                )
                nn.init.normal_(self.mlp[0].weight, std=0.02)
                nn.init.normal_(self.mlp[2].weight, std=0.02)
            else:
                self.mlp = nn.Sequential(
                    nn.Linear(self.fourier_dim, embed_dim, bias=False),
                    nn.LayerNorm(embed_dim),
                )
                nn.init.xavier_uniform_(self.mlp[0].weight, gain=0.02)
            self.embed_dim = embed_dim
        else:
            self.mlp = None
            self.embed_dim = self.fourier_dim

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pos: (*, in_dim) input positions. For scalar timesteps pass (N, 1)
                 or (N,) with in_dim=1.

        Returns:
            out: (*, embed_dim) if embed_dim was set, else (*, fourier_dim).
        """
        if pos.ndim == 1 and self.in_dim == 1:
            pos = pos.unsqueeze(-1)  # (N,) -> (N, 1) for scalar timesteps

        # (*, in_dim, 1) * (num_freqs,) -> (*, in_dim, num_freqs)
        angles = pos.unsqueeze(-1).float() * self.freqs  # (*, in_dim, num_freqs)
        # sin and cos, then flatten per-axis features
        encoded = torch.cat(
            [torch.sin(angles), torch.cos(angles)], dim=-1
        )  # (*, in_dim, 2*num_freqs)
        encoded = encoded.flatten(start_dim=-2)  # (*, in_dim * 2 * num_freqs)

        if self.include_input:
            encoded = torch.cat([encoded, pos], dim=-1)

        if self.mlp is not None:
            return self.mlp(encoded)
        return encoded


class NDimRoPE(nn.Module):
    """N-dimensional Rotary Position Encoding for multi-head attention.

    The per-head feature dimension D is split evenly across A positional axes.
    Each axis receives D//A real dimensions and uses the standard 1-D RoPE
    frequency schedule independently. The per-axis rotations are concatenated
    to produce a single complex rotation vector of length D//2 that is applied
    element-wise to queries or keys.

    Constraint: (embed_dim // num_heads) must be divisible by (2 * num_axes).

    Args:
        embed_dim: Total model embedding dimension.
        num_heads: Number of attention heads. head_dim is computed as
            embed_dim // num_heads.
        num_axes: Number of positional axes A.
        base: Base for the inverse-power frequency schedule. Either a single
            float (shared across all axes) or a list of A floats for per-axis
            control. A higher base gives lower frequencies (longer-range encoding).
            Default: 10000.0.

    Usage:
        # Shared base across all axes
        rope = NDimRoPE(embed_dim=512, num_heads=8, num_axes=3)

        # Per-axis bases: axis 0 low-freq, axis 1 high-freq, axis 2 medium
        rope = NDimRoPE(embed_dim=512, num_heads=8, num_axes=3, base=[100000.0, 100.0, 10000.0])

        q_rot, k_rot = rope(q, k, pos_q)              # self-attention: pos_k defaults to pos_q
        q_rot, k_rot = rope(q, k, pos_q, pos_k)       # cross-attention: separate positions
                                                        # q, k:   (N, H, S, D)
                                                        # pos_q, pos_k: (N, S, A)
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
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        head_dim = embed_dim // num_heads
        if head_dim % (2 * num_axes) != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be divisible by 2 * num_axes "
                f"({2 * num_axes})"
            )
        self.head_dim = head_dim
        self.num_axes = num_axes
        self.dims_per_axis = head_dim // num_axes  # even; real dims per axis

        # Normalise base to a list of length A
        if isinstance(base, (int, float)):
            bases = [float(base)] * num_axes
        else:
            bases = list(base)
        if len(bases) != num_axes:
            raise ValueError(
                f"base must be a scalar or a list of length num_axes={num_axes}, "
                f"got length {len(bases)}"
            )
        # Store as a buffer so it moves with .to(device) automatically
        self.register_buffer("bases", torch.tensor(bases, dtype=torch.float32))  # (A,)

    def _freq_schedule(self) -> torch.Tensor:
        """Per-axis inverse-power frequency schedules.

        Returns:
            freqs: (A, dims_per_axis // 2), the frequencies of each axis.
        """
        d = self.dims_per_axis
        # (d//2,) exponent indices, shared across axes
        exponents = (
            torch.arange(0, d, 2, device=self.bases.device, dtype=torch.float32) / d
        )
        # (A, 1) base values broadcast over (1, d//2) exponents
        freqs = 1.0 / (self.bases[:, None] ** exponents[None, :])  # (A, d//2)
        return freqs

    def _build_freqs_cis(self, pos: torch.Tensor) -> torch.Tensor:
        """Compute complex rotation factors from multi-axis positions.

        Args:
            pos: (N, S, A) float position tensor.

        Returns:
            freqs_cis: (N, S, D//2) complex64 tensor.
        """
        N, S, A = pos.shape
        half_d = self.dims_per_axis // 2  # complex pairs per axis
        freqs = self._freq_schedule()  # (A, half_d)

        parts = []
        for a in range(A):
            t = pos[:, :, a].reshape(N * S)  # (N*S,)
            angles = torch.outer(t, freqs[a])  # (N*S, half_d)
            fc = torch.polar(torch.ones_like(angles), angles)  # (N*S, half_d) complex
            parts.append(fc.view(N, S, half_d))

        return torch.cat(parts, dim=-1)  # (N, S, A * half_d) == (N, S, D//2)

    def forward(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        pos_q: torch.Tensor,
        pos_k: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply N-dim RoPE rotation to query and key tensors.

        For self-attention, pass only pos_q and pos_k will default to pos_q.
        For cross-attention, pass separate pos_q and pos_k with their
        respective sequence lengths.

        Args:
            xq:    (N, H, Sq, D) query tensor (any float dtype).
            xk:    (N, H, Sk, D) key tensor (any float dtype).
            pos_q: (N, Sq, A) query positions along each axis.
            pos_k: (N, Sk, A) key positions along each axis; defaults to pos_q
                   (self-attention).

        Returns:
            Tuple of (xq_rot, xk_rot), each with the same shape and dtype as
            the corresponding input.
        """
        if pos_k is None:
            pos_k = pos_q

        N, H, Sq, D = xq.shape
        Sk = xk.shape[2]

        if (
            xq.shape[0] != xk.shape[0]
            or xq.shape[1] != xk.shape[1]
            or xq.shape[3] != xk.shape[3]
        ):
            raise ValueError(
                f"xq and xk must have matching (N, H, D); "
                f"got xq={tuple(xq.shape)}, xk={tuple(xk.shape)}"
            )
        if D != self.head_dim:
            raise ValueError(f"Expected head_dim={self.head_dim}, got D={D}")
        if pos_q.shape != (N, Sq, self.num_axes):
            raise ValueError(
                f"Expected pos_q shape ({N}, {Sq}, {self.num_axes}), got {tuple(pos_q.shape)}"
            )
        if pos_k.shape != (N, Sk, self.num_axes):
            raise ValueError(
                f"Expected pos_k shape ({N}, {Sk}, {self.num_axes}), got {tuple(pos_k.shape)}"
            )

        freqs_q = self._build_freqs_cis(pos_q.float()).unsqueeze(1)  # (N, 1, Sq, D//2)
        freqs_k = self._build_freqs_cis(pos_k.float()).unsqueeze(1)  # (N, 1, Sk, D//2)

        # Reinterpret real pairs as complex numbers, rotate, then flatten back.
        xq_c = torch.view_as_complex(xq.float().reshape(N, H, Sq, D // 2, 2))
        xq_rot = torch.view_as_real(xq_c * freqs_q).flatten(-2)  # (N, H, Sq, D)

        xk_c = torch.view_as_complex(xk.float().reshape(N, H, Sk, D // 2, 2))
        xk_rot = torch.view_as_real(xk_c * freqs_k).flatten(-2)  # (N, H, Sk, D)

        return xq_rot.type_as(xq), xk_rot.type_as(xk)
