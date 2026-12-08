#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Featurization of an input structure (built from a query) into model inputs.

The input structure has no coordinates, so:

* token bonds come from the bond list, without atomworks' 2.4 A distance filter;
* every polymer is kept, however short, and no ligand is removed;
* polymer residues on AlphaFold3's list of excluded components are mapped to their canonical
  residue when it has the same heavy atoms, and otherwise represented atom by atom (e.g. MSE).
"""

import logging

import numpy as np
import torch
from atomworks.constants import AF3_EXCLUDED_LIGANDS, STANDARD_AA, STANDARD_DNA, STANDARD_RNA
from atomworks.ml.encoding_definitions import AF3SequenceEncoding
from atomworks.ml.transforms.atom_array import (
    AddGlobalAtomIdAnnotation,
    AddGlobalTokenIdAnnotation,
    ComputeAtomToTokenMap,
)
from atomworks.ml.transforms.atomize import AtomizeByCCDName, FlagNonPolymersForAtomization
from atomworks.ml.transforms.base import Compose, ConvertToTorch
from atomworks.ml.transforms.chirals import AddAF3ChiralFeatures
from atomworks.ml.transforms.covalent_modifications import FlagAndReassignCovalentModifications
from atomworks.ml.transforms.encoding import EncodeAF3TokenLevelFeatures
from atomworks.ml.transforms.filters import (
    RemoveHydrogens,
    RemoveNucleicAcidTerminalOxygen,
    RemoveTerminalOxygen,
)
from atomworks.ml.transforms.rdkit_utils import GetRDKitChiralCenters

from simplefold2.data.msa import ExtractFullSequences
from simplefold2.data.transforms import (
    AddChiralAtomRSLabels,
    AddTokenBondsFromBondList,
    AggregateInferenceFeatures,
    ExtractSequence,
    GetAF3ReferenceMoleculeFeaturesSF2,
    GetOriginalLength,
    GraphLaplacian,
    MapUndesiredPolymerResidues,
    SFAddWithinChainInstanceResIdx,
)

log = logging.getLogger(__name__)

# Tensor features read by the processor / architecture.
MODEL_FEATURE_KEYS = (
    "asym_id",
    "atom_to_token_map",
    "chiral_atom_center_idxs",
    "chiral_atom_is_r",
    "entity_id",
    "is_atomized",
    "is_atomized_atom_level",
    "is_dna",
    "is_ligand",
    "is_protein",
    "is_rna",
    "max_num_tokens",
    "ref_atom_name_chars",
    "ref_charge",
    "ref_element",
    "ref_mask",
    "ref_pos",
    "ref_space_uid",
    "residue_index",
    "restype",
    "sym_id",
    "token_bonds_laplacian",
    "token_rep_atom_idxs",
)

def build_pipeline(conformer_timeout: float | None = None, conformer_seed: int | None = 42) -> Compose:
    """Featurization pipeline. ``conformer_seed`` seeds the RDKit reference conformers of
    ligands that are not in the CCD (None: random).

    ``conformer_timeout`` defaults to None because atomworks implements the timeout by forking,
    which is unsafe once torch threads or CUDA exist. SMILES ligands are embedded beforehand with
    RDKit's own timeout (``data/ccd.py``), and a missing reference conformer raises in
    ``check_reference_conformers``.
    """
    if conformer_seed == 0:
        # atomworks replaces a falsy seed by a random one
        raise ValueError("conformer_seed 0 gives a random seed in atomworks; use a positive seed (or None)")
    conformer_kwargs = {} if conformer_seed is None else {"seed": int(conformer_seed)}

    transforms = [
        RemoveHydrogens(),
        RemoveTerminalOxygen(),
        MapUndesiredPolymerResidues(AF3_EXCLUDED_LIGANDS),
        FlagAndReassignCovalentModifications(),
        FlagNonPolymersForAtomization(),
        AddGlobalAtomIdAnnotation(allow_overwrite=True),
        AtomizeByCCDName(
            atomize_by_default=True,
            res_names_to_ignore=STANDARD_AA + STANDARD_RNA + STANDARD_DNA,
            move_atomized_part_to_end=False,
            validate_atomize=False,
        ),
        RemoveNucleicAcidTerminalOxygen(),
        SFAddWithinChainInstanceResIdx(),
        GetOriginalLength(),
        AddGlobalTokenIdAnnotation(),
        EncodeAF3TokenLevelFeatures(sequence_encoding=AF3SequenceEncoding()),
        GetAF3ReferenceMoleculeFeaturesSF2(conformer_generation_timeout=conformer_timeout, **conformer_kwargs),
        ComputeAtomToTokenMap(),
        GetRDKitChiralCenters(),
        AddAF3ChiralFeatures(),
        AddChiralAtomRSLabels(),
        AddTokenBondsFromBondList(),
        ConvertToTorch(keys=["encoded", "feats"]),
        AggregateInferenceFeatures(),
        GraphLaplacian(n_eigenfuncs=256),
        ExtractSequence(),
        ExtractFullSequences(),
    ]
    return Compose(transforms)


def featurize(data: dict, **pipeline_kwargs) -> dict:
    """Run the featurization pipeline on ``{"atom_array": ..., "extra_info": ...}``."""
    data = build_pipeline(**pipeline_kwargs)(data)
    check_reference_conformers(data)
    return data


def check_reference_conformers(data: dict) -> None:
    """Fail if a ligand that is not in the CCD got no reference conformer (RDKit embedding
    failed or timed out): its stereochemistry and geometry would be lost silently."""
    atom_array = data["atom_array"]
    from atomworks.ml.transforms.af3_reference_molecule import get_known_ccd_codes

    known = get_known_ccd_codes()
    ref_pos = data["feats"]["ref_pos"]
    for res_name in np.unique(atom_array.res_name):
        if res_name in known:
            continue
        sel = atom_array.res_name == res_name
        if sel.sum() > 1 and torch.all(ref_pos[torch.from_numpy(sel)] == 0):
            raise RuntimeError(
                f"Could not generate a reference conformer for ligand {res_name!r} "
                "(RDKit embedding failed or timed out)."
            )


def model_inputs(data: dict) -> dict:
    """Assemble the single-input batch read by the processor and the PLM embedders.

    Coordinates are only used for their shape (there is no ground truth at inference)."""
    feats = data["feats"]
    n_atoms = len(data["atom_array"])
    batch = {k: feats[k] for k in MODEL_FEATURE_KEYS}
    batch["coords"] = torch.zeros(1, n_atoms, 3)
    # resolved_atom_mask = 1 asks the model to produce the atom
    batch["resolved_atom_mask"] = torch.ones(n_atoms, dtype=torch.bool)
    batch["prot_seq"] = data["sequence_info"]["prot_seq"]
    for key in ("full_seqs", "seq_gather_idxs", "seq_scatter_idxs"):
        batch[key] = data[key]
    return batch
