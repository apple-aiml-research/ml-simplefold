#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""MLX counterpart of ``simplefold2.model.output_module``."""

import mlx.core as mx
import mlx.nn as nn

from simplefold2.model.mlx.layers import modulate


class AdaLNOutputModule(nn.Module):
    """Final adaLN-modulated projection from atom latents to the 3-D velocity."""

    def __init__(self, hidden_size, out_channels, c_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6, affine=False)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        # a list, like the PyTorch nn.Sequential: parameters adaLN_modulation.1.*
        self.adaLN_modulation = [nn.SiLU(), nn.Linear(c_dim, 2 * hidden_size, bias=True)]

    def __call__(self, x, c):
        for layer in self.adaLN_modulation:
            c = layer(c)
        shift, scale = mx.split(c, 2, axis=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x
