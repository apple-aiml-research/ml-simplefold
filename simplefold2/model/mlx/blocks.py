#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""MLX counterparts of ``simplefold2.model.blocks``."""

import mlx.core as mx
import mlx.nn as nn

from simplefold2.model.mlx.layers import AdaLNProjector, SwiGLUFeedForward, modulate


class DiTBlock(nn.Module):
    """Transformer block with adaptive layer norm zero (adaLN-Zero) conditioning on ``c``."""

    def __init__(
        self,
        self_attention_layer,
        hidden_size,
        mlp_ratio=4.0,
        ffn_bias=False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6, affine=False)
        self.attn = self_attention_layer()
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6, affine=False)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFeedForward(
            dim=hidden_size,
            hidden_dim=mlp_hidden_dim,
            bias=ffn_bias,
        )
        self.adaLN_modulation = AdaLNProjector(hidden_size)

    def __call__(self, latents, c, **kwargs):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(
            self.adaLN_modulation(c), 6, axis=1
        )
        _latents = self.attn(modulate(self.norm1(latents), shift_msa, scale_msa), **kwargs)
        latents = latents + gate_msa[:, None] * _latents
        latents = latents + gate_mlp[:, None] * self.mlp(
            modulate(self.norm2(latents), shift_mlp, scale_mlp)
        )
        return latents


class TransformerBlock(nn.Module):
    """Pre-norm transformer block without conditioning."""

    def __init__(
        self,
        self_attention_layer,
        hidden_size,
        mlp_ratio=4.0,
        ffn_bias=False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6, affine=False)
        self.attn = self_attention_layer()
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6, affine=False)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFeedForward(
            dim=hidden_size,
            hidden_dim=mlp_hidden_dim,
            bias=ffn_bias,
        )

    def __call__(self, latents, c=None, **kwargs):
        latents = latents + self.attn(self.norm1(latents), **kwargs)
        latents = latents + self.mlp(self.norm2(latents))
        return latents
