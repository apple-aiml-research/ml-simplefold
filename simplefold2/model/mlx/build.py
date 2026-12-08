#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Build the MLX networks from a model config (the denoiser, the confidence head) and load the
released weights into them."""

from pathlib import Path

import mlx.core as mx

from simplefold2.confidence.mlx.head import ConfidenceHead
from simplefold2.model.build import instantiate
from simplefold2.model.mlx.blocks import DiTBlock, TransformerBlock
from simplefold2.model.mlx.flow_transformer import BioMoleculeFlowTransformer
from simplefold2.model.mlx.layers import EfficientSelfAttentionLayer
from simplefold2.model.mlx.output_module import AdaLNOutputModule
from simplefold2.model.mlx.pos_embed import FourierEncoding, NDimRoPE
from simplefold2.model.mlx.trunks import HomogenTrunk

# The configs name the PyTorch classes; each is built as its MLX counterpart.
MLX_TARGETS = {
    "simplefold2.model.flow_transformer.BioMoleculeFlowTransformer": BioMoleculeFlowTransformer,
    "simplefold2.model.trunks.HomogenTrunk": HomogenTrunk,
    "simplefold2.model.blocks.DiTBlock": DiTBlock,
    "simplefold2.model.blocks.TransformerBlock": TransformerBlock,
    "simplefold2.model.layers.EfficientSelfAttentionLayer": EfficientSelfAttentionLayer,
    "simplefold2.model.pos_embed.NDimRoPE": NDimRoPE,
    "simplefold2.model.pos_embed.FourierEncoding": FourierEncoding,
    "simplefold2.model.output_module.AdaLNOutputModule": AdaLNOutputModule,
    "simplefold2.confidence.head.ConfidenceHead": ConfidenceHead,
}


def build_architecture(config: dict) -> BioMoleculeFlowTransformer:
    return instantiate(config["architecture"], MLX_TARGETS)


def load_weights(network, model_dir: Path, matrix_dtype=mx.float32, files=None, evaluate: bool = True):
    """Load the safetensors checkpoint in ``model_dir`` (its weight shards, or the files
    ``files``) into ``network``; every tensor must match a parameter of the same name and shape.
    ``matrix_dtype`` is the dtype of the weight matrices (the 2-D tensors); each is cast as it is
    read, so the fp32 checkpoint is never held whole. With ``evaluate=False`` only the names and
    shapes are checked here: the tensors are read from the files when first used."""
    from simplefold2.model.sf2 import weight_shards

    weights = {}
    for name in files or weight_shards(model_dir):
        weights.update(mx.load(str(model_dir / name)))
    if matrix_dtype != mx.float32:
        weights = {k: v.astype(matrix_dtype) if v.ndim == 2 else v for k, v in weights.items()}
    network.load_weights(list(weights.items()), strict=True)
    for _, module in network.named_modules():
        if isinstance(module, NDimRoPE):
            module.reset_frequencies()
    if evaluate:
        mx.eval(network.parameters())
    return network
