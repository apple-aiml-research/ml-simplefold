#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""SimpleFold2: protein and biomolecular complex structure prediction."""

__version__ = "0.1.0"

__all__ = ["SF2Model", "__version__"]


def __getattr__(name):
    if name == "SF2Model":
        from simplefold2.model.sf2 import SF2Model

        return SF2Model
    raise AttributeError(f"module 'simplefold2' has no attribute {name!r}")
