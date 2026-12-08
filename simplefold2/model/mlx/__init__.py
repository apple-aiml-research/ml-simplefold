#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""MLX backend for Apple silicon: the protein language models (``plm``), the denoiser and the
sampler in MLX; the confidence model's MLX port is in ``simplefold2.confidence.mlx``.

The modules mirror ``simplefold2.model`` file by file and keep the PyTorch parameter names, so
the released safetensors load unchanged. Featurization and tokenization stay in PyTorch.
"""

import importlib.util
import platform
import sys


def mlx_unavailable_reason() -> str | None:
    """Why the MLX backend cannot run here, or None if it can."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return "the MLX backend needs a Mac with Apple silicon"
    if importlib.util.find_spec("mlx") is None:
        return "the MLX backend needs the mlx package: pip install -e '.[mlx]'"
    return None
