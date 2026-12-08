#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Build the architecture from a bundled config.

Configs describe modules as ``{"_target_": "<dotted class name>", **kwargs}`` (``_partial_:
true`` returns a ``functools.partial``, used for blocks that a trunk instantiates ``depth``
times). Only the classes listed here can be built, so a downloaded config cannot import or call
anything else.
"""

import functools
from pathlib import Path

import yaml

from simplefold2.confidence.head import ConfidenceHead
from simplefold2.model.blocks import DiTBlock, TransformerBlock
from simplefold2.model.flow_transformer import BioMoleculeFlowTransformer
from simplefold2.model.layers import EfficientSelfAttentionLayer
from simplefold2.model.output_module import AdaLNOutputModule
from simplefold2.model.pos_embed import FourierEncoding, NDimRoPE
from simplefold2.model.trunks import HomogenTrunk

ALLOWED_TARGETS = {
    f"{cls.__module__}.{cls.__qualname__}": cls
    for cls in (
        BioMoleculeFlowTransformer,
        HomogenTrunk,
        DiTBlock,
        TransformerBlock,
        EfficientSelfAttentionLayer,
        NDimRoPE,
        FourierEncoding,
        AdaLNOutputModule,
        ConfidenceHead,
    )
}

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def instantiate(node, targets=ALLOWED_TARGETS):
    """Recursively build ``_target_`` nodes. Nested objects of a partial node are built once and
    shared by every object the partial creates (e.g. one rotary embedding per trunk).

    ``targets`` maps the allowed target names to the classes to build (the MLX backend builds
    its own classes from the same configs)."""
    if isinstance(node, list):
        return [instantiate(v, targets) for v in node]
    if not isinstance(node, dict):
        return node
    if "_target_" not in node:
        return {k: instantiate(v, targets) for k, v in node.items()}
    target = node["_target_"]
    if target not in targets:
        raise ValueError(f"Config target {target!r} is not an allowed SimpleFold2 module")
    kwargs = {k: instantiate(v, targets) for k, v in node.items() if k not in ("_target_", "_partial_")}
    cls = targets[target]
    if node.get("_partial_", False):
        return functools.partial(cls, **kwargs)
    return cls(**kwargs)


def load_config(path_or_name) -> dict:
    """Load a model config from a YAML path or a bundled name (``"sf2_3b"``)."""
    path = Path(path_or_name)
    if not path.exists():
        path = CONFIG_DIR / f"{path_or_name}.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def build_architecture(config: dict) -> BioMoleculeFlowTransformer:
    return instantiate(config["architecture"])
