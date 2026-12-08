#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

# Started from https://github.com/RosettaCommons/atomworks,
# licensed under BSD 3-Clause License, Copyright (c) 2025, Institute for Protein Design, University of Washington.

"""Featurization transforms used on top of atomworks: residue indices, reference conformers,
chirality labels, token bonds and their graph Laplacian, and the sequence for ESMC.

Several of them use private atomworks functions (``_checks``, ``_encode_atom_names_like_af3``,
``_map_reference_conformer_to_residue``, ``_map_to_closest_canonical_residue``), which is safe
with the pinned atomworks version.
"""

import logging
import math
from collections import defaultdict
from typing import Any, ClassVar, Literal

import biotite.structure as struc
import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from atomworks.constants import ELEMENT_NAME_TO_ATOMIC_NUMBER
from atomworks.io.tools.rdkit import atom_array_from_rdkit
from atomworks.io.utils.selection import get_residue_starts
from atomworks.ml.encoding_definitions import AF3_TOKENS
from atomworks.ml.transforms._checks import (
    check_atom_array_annotation,
    check_contains_keys,
    check_is_instance,
)
from atomworks.ml.transforms.af3_reference_molecule import (
    GetAF3ReferenceMoleculeFeatures,
    _encode_atom_names_like_af3,
    _map_reference_conformer_to_residue,
    ccd_code_to_rdkit_with_conformers,
    get_known_ccd_codes,
)
from atomworks.ml.transforms.base import Transform
from atomworks.ml.transforms.rdkit_utils import sample_rdkit_conformer_for_atom_array
from atomworks.ml.utils.token import (
    get_af3_token_representative_idxs,
    get_token_count,
    get_token_starts,
)
from biotite.structure import AtomArray
from rdkit import Chem

logger = logging.getLogger(__name__)

# One-letter codes of the tokens in ``prot_seq`` (non-protein tokens are UNK).
restype_3to1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "UNK": "X", ":": ":",
}


# Residue indices (a vectorised version of the atomworks transform).
def get_within_group_res_idx_fast(atom_array: AtomArray, group_by: str) -> np.ndarray:
    residue_starts = struc.get_residue_starts(atom_array, add_exclusive_stop=False)
    n_res = len(residue_starts)

    group_annotation = atom_array.get_annotation(group_by)
    residue_groups = group_annotation[residue_starts]

    # Stable sort residues by group so residues within the same group keep original order
    order = np.argsort(residue_groups, kind="stable")
    g_sorted = residue_groups[order]

    boundaries = np.empty(n_res, dtype=bool)
    boundaries[0] = True
    boundaries[1:] = g_sorted[1:] != g_sorted[:-1]

    group_start = np.zeros(n_res, dtype=np.int32)
    group_start[boundaries] = np.arange(n_res, dtype=np.int32)[boundaries]
    group_start = np.maximum.accumulate(group_start)

    within_sorted = np.arange(n_res, dtype=np.int32) - group_start

    within_per_res = np.empty(n_res, dtype=np.int32)
    within_per_res[order] = within_sorted

    return struc.spread_residue_wise(atom_array, within_per_res)


class SFAddWithinChainInstanceResIdx(Transform):
    """Add the within-chain instance residue index to the atom array (0-indexed)."""

    def check_input(self, data: dict[str, Any]) -> None:
        check_atom_array_annotation(data, ["chain_iid", "res_id", "res_name"])

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        atom_array = data["atom_array"]
        atom_array.set_annotation(
            "within_chain_res_idx", get_within_group_res_idx_fast(atom_array, group_by="chain_iid")
        )
        data["atom_array"] = atom_array
        return data


class GetOriginalLength(Transform):
    def check_input(self, data: dict) -> None:
        check_contains_keys(data, ["atom_array"])
        check_is_instance(data, "atom_array", AtomArray)

    def forward(self, data: dict) -> dict:
        if "feats" not in data:
            data["feats"] = {}
        max_num_tokens = get_token_count(data["atom_array"])
        data["feats"]["max_num_tokens"] = torch.tensor(max_num_tokens, dtype=torch.long)
        return data


# Reference conformers.
def _get_rdkit_mols_with_conformers(
    res_stochiometry: dict[str, int],
    timeout: float | None | tuple[float, float] = None,
    timeout_strategy: Literal["signal", "subprocess"] = "subprocess",
    **generate_conformers_kwargs,
) -> dict[str, Chem.Mol]:
    """RDKit molecules of every CCD residue type in ``res_stochiometry``, with the CCD ideal
    coordinates as conformers. Unknown (non-CCD) residue names get a placeholder; their
    conformers are generated from the atom array later."""
    ref_mols = {}
    for res_name, count in res_stochiometry.items():
        if res_name not in get_known_ccd_codes():
            ref_mols[res_name] = None
            continue
        ref_mols[res_name] = ccd_code_to_rdkit_with_conformers(
            ccd_code=res_name,
            n_conformers=count,
            timeout=timeout,
            timeout_strategy=timeout_strategy,
            skip_rdkit_conformer_generation=True,
            **generate_conformers_kwargs,
        )
    return ref_mols


def get_af3_reference_molecule_features(
    atom_array: AtomArray,
    conformer_generation_timeout: float | tuple[float, float] | None = None,
    timeout_strategy: Literal["signal", "subprocess"] = "subprocess",
    **generate_conformers_kwargs,
) -> tuple[dict[str, Any], dict[str, Chem.Mol]]:
    """AF3 reference-conformer features. CCD residues use the CCD ideal coordinates; residues
    that are not in the CCD get an RDKit conformer generated from the atom array, whose
    coordinates define the stereochemistry."""
    _res_start_ends = get_residue_starts(atom_array, add_exclusive_stop=True)
    _res_starts, _res_ends = _res_start_ends[:-1], _res_start_ends[1:]
    _res_names = atom_array.res_name[_res_starts]
    res_stochiometry = dict(
        zip(*np.unique(_res_names, return_counts=True), strict=False)
    )

    ref_mols = _get_rdkit_mols_with_conformers(
        res_stochiometry=res_stochiometry,
        hydrogen_policy="remove",
        timeout=conformer_generation_timeout,
        timeout_strategy=timeout_strategy,
        **generate_conformers_kwargs,
    )

    # ... generate conformers for residue names that are not in the CCD
    unknown_ccd_conformers = defaultdict(list)
    if not all(res_name in get_known_ccd_codes() for res_name in res_stochiometry):
        res_indices_with_unknown = np.where(
            ~np.isin(_res_names, list(get_known_ccd_codes()))
        )[0]
        for res_index in res_indices_with_unknown:
            res_name = _res_names[res_index]

            conf_i, mol_i = sample_rdkit_conformer_for_atom_array(
                atom_array[_res_starts[res_index] : _res_ends[res_index]],
                timeout=conformer_generation_timeout,
                timeout_strategy=timeout_strategy,
                return_mol=True,
                **generate_conformers_kwargs,
            )
            unknown_ccd_conformers[res_name].append(conf_i)
            ref_mols[res_name] = mol_i

    ref_pos = np.zeros((len(atom_array), 3), dtype=np.float32)
    ref_mask = np.zeros(len(atom_array), dtype=bool)

    _next_conf_idx = {res_name: 0 for res_name in ref_mols}

    for res_start, res_end in zip(_res_starts, _res_ends, strict=False):
        res_name = atom_array.res_name[res_start]
        conf_idx = _next_conf_idx[res_name]

        if res_name not in get_known_ccd_codes():
            conformer = unknown_ccd_conformers[res_name][
                conf_idx % len(unknown_ccd_conformers[res_name])
            ]
        else:
            n_conformers = ref_mols[res_name].GetNumConformers()
            conformer = atom_array_from_rdkit(
                ref_mols[res_name],
                conformer_id=conf_idx % n_conformers,
                remove_hydrogens=True,
            )

        _ref_pos, _ref_mask = _map_reference_conformer_to_residue(
            res_name=res_name,
            atom_names=atom_array.atom_name[res_start:res_end],
            conformer=conformer,
        )
        ref_pos[res_start:res_end] = _ref_pos
        ref_mask[res_start:res_end] = _ref_mask

        _next_conf_idx[res_name] += 1

    ref_element = (
        atom_array.atomic_number
        if "atomic_number" in atom_array.get_annotation_categories()
        else np.vectorize(ELEMENT_NAME_TO_ATOMIC_NUMBER.get)(atom_array.element)
    )
    try:
        ref_charge = atom_array.charge
    except AttributeError:
        ref_charge = np.zeros(len(atom_array), dtype=np.float32)

    ref_atom_name_chars = _encode_atom_names_like_af3(atom_array.atom_name)

    ref_space_uid = struc.segments.spread_segment_wise(
        _res_start_ends, np.arange(len(_res_starts), dtype=np.int64)
    )

    is_atomized_atom_level = (
        atom_array.atomize
        if "atomize" in atom_array.get_annotation_categories()
        else None
    )

    ref_conformer = {
        "ref_pos": ref_pos,
        "ref_mask": ref_mask,
        "ref_element": ref_element,
        "ref_charge": ref_charge,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": ref_space_uid,
        "is_atomized_atom_level": is_atomized_atom_level,
    }
    return ref_conformer, ref_mols


class GetAF3ReferenceMoleculeFeaturesSF2(GetAF3ReferenceMoleculeFeatures):
    """Reference-conformer features from ``get_af3_reference_molecule_features``; the RDKit
    molecules are kept in ``data["rdkit"]`` for the chirality labels."""

    def __init__(self, conformer_generation_timeout: float | None = None, **generate_conformers_kwargs):
        super().__init__(
            conformer_generation_timeout=conformer_generation_timeout,
            save_rdkit_mols=True,
            use_element_for_atom_names_of_atomized_tokens=False,
            apply_random_rotation_and_translation=False,
            use_cached_conformers=False,
            **generate_conformers_kwargs,
        )

    def check_input(self, data: dict) -> None:
        check_contains_keys(data, ["atom_array"])
        check_is_instance(data, "atom_array", AtomArray)
        check_atom_array_annotation(data, ["res_name", "element", "atom_name"])

    def forward(self, data: dict) -> dict:
        reference_features, rdkit_mols = get_af3_reference_molecule_features(
            data["atom_array"],
            conformer_generation_timeout=self.conformer_generation_timeout,
            **self.generate_conformers_kwargs,
        )
        data.setdefault("feats", {}).update(reference_features)
        data.setdefault("rdkit", {}).update(rdkit_mols)
        return data


# Chirality.
class AddChiralAtomRSLabels(Transform):
    """Per-chiral-center R/S labels from RDKit chirality detection.

    Requires GetRDKitChiralCenters and AddAF3ChiralFeatures to have run first. Produces
    ``feats["chiral_atom_is_r"]`` (C_unique,) bool and ``feats["chiral_atom_center_idxs"]``
    (C_unique,) with the global atom index of each chiral center. The label comes from
    ``data["chiral_centers"][res_name][i]["chirality"]``.
    """

    requires_previous_transforms: ClassVar[list[str | Transform]] = [
        "GetRDKitChiralCenters",
        "AddAF3ChiralFeatures",
    ]

    def check_input(self, data: dict) -> None:
        check_contains_keys(data, ["atom_array", "chiral_centers"])

    def forward(self, data: dict) -> dict:
        atom_array = data["atom_array"]
        chiral_centers_dict = data["chiral_centers"]

        _res_start_ends = get_residue_starts(atom_array, add_exclusive_stop=True)
        _res_starts, _res_ends = _res_start_ends[:-1], _res_start_ends[1:]

        center_idxs = []
        is_r_labels = []
        unmapped = set()

        for res_start, res_end in zip(_res_starts, _res_ends, strict=False):
            res_name = atom_array.res_name[res_start]
            chirals = chiral_centers_dict.get(res_name, [])
            if len(chirals) == 0:
                continue

            res_atom_names = atom_array.atom_name[res_start:res_end]

            for chiral_info in chirals:
                rdkit_idx = chiral_info["chiral_center_idx"]
                chirality = chiral_info.get("chirality", None)
                if chirality is None:
                    continue

                # Map the RDKit atom index to the atom array by atom name.
                try:
                    rdkit_mol = data["rdkit"][res_name]
                    rdkit_atom = rdkit_mol.GetAtomWithIdx(rdkit_idx)
                    rdkit_atom_name = rdkit_atom.GetProp("name") if rdkit_atom.HasProp("name") else None

                    if rdkit_atom_name is not None:
                        local_matches = np.where(res_atom_names == rdkit_atom_name.strip())[0]
                        if len(local_matches) > 0:
                            global_idx = res_start + local_matches[0]
                            center_idxs.append(global_idx)
                            is_r_labels.append(chirality == "R")
                            continue

                    # Fallback: positional index mapping through the heavy-atom conformer.
                    conformer = atom_array_from_rdkit(rdkit_mol, conformer_id=0, remove_hydrogens=True)
                    if rdkit_idx < len(conformer):
                        target_name = conformer.atom_name[rdkit_idx]
                        local_matches = np.where(res_atom_names == target_name)[0]
                        if len(local_matches) > 0:
                            global_idx = res_start + local_matches[0]
                            center_idxs.append(global_idx)
                            is_r_labels.append(chirality == "R")
                except Exception as e:
                    if res_name not in unmapped:
                        unmapped.add(res_name)
                        logger.warning(f"Chirality labels of {res_name} could not be mapped to its atoms ({e})")
                    continue

        feats = data.setdefault("feats", {})
        if len(center_idxs) > 0:
            feats["chiral_atom_center_idxs"] = torch.tensor(center_idxs, dtype=torch.long)
            feats["chiral_atom_is_r"] = torch.tensor(is_r_labels, dtype=torch.bool)
        else:
            feats["chiral_atom_center_idxs"] = torch.zeros(0, dtype=torch.long)
            feats["chiral_atom_is_r"] = torch.zeros(0, dtype=torch.bool)

        return data


# Token bonds and their graph Laplacian.
class AddTokenBondsFromBondList(Transform):
    """Token-bond adjacency from the atom array's bond list, without a distance filter.

    ``token_bonds[i, j]`` is True if any atom of token i is bonded to any atom of token j,
    excluding self-bonds and bonds between two polymer (non-atomized) tokens. This matches
    atomworks' ``AddAF3TokenBondFeatures`` on well-formed coordinates, but does not drop bonds
    whose current coordinates are missing or far apart (there are no real coordinates at
    inference).
    """

    def check_input(self, data: dict) -> None:
        check_contains_keys(data, ["atom_array"])
        check_atom_array_annotation(data, ["atomize"])

    def forward(self, data: dict) -> dict:
        atom_array = data["atom_array"]
        token_starts = get_token_starts(atom_array)
        n_tokens = len(token_starts)
        atom_to_token = np.searchsorted(token_starts, np.arange(len(atom_array)), side="right") - 1

        token_bonds = np.zeros((n_tokens, n_tokens), dtype=bool)
        if atom_array.bonds is not None and atom_array.bonds.get_bond_count() > 0:
            pairs = atom_array.bonds.as_array()[:, :2].astype(np.int64)
            ti, tj = atom_to_token[pairs[:, 0]], atom_to_token[pairs[:, 1]]
            token_bonds[ti, tj] = True
            token_bonds[tj, ti] = True
        np.fill_diagonal(token_bonds, False)
        is_poly = ~atom_array.atomize[token_starts]
        token_bonds[np.outer(is_poly, is_poly)] = False

        data.setdefault("feats", {})["token_bonds"] = token_bonds
        return data


def _dense_to_sparse(adj: torch.Tensor) -> torch.Tensor:
    """(N, N) adjacency -> (2, E) edge index, row-major order."""
    return adj.nonzero().t()


def _to_dense_adj(edge_index: torch.Tensor, num_nodes: int, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
    if edge_attr is None:
        edge_attr = torch.ones(edge_index.shape[1])
    adj = torch.zeros(num_nodes, num_nodes, dtype=edge_attr.dtype)
    adj.index_put_((edge_index[0], edge_index[1]), edge_attr, accumulate=True)
    return adj


class GraphLaplacian(Transform):
    """Eigenvectors of the token-bond graph Laplacian, per entity, as positional features.

    For each entity's bond graph, solves the generalised problem ``L v = lambda D v``
    (``L = D - A``) and keeps the eigenvectors of the ``n_eigenfuncs`` smallest non-zero
    eigenvalues, scaled by sqrt(num_nodes). Tokens without bonds get zeros.

    The graph of an entity spans the tokens from its first to its last bonded token, so the
    copies of an entity are expected to be next to each other in the token order (as they are
    when they are given as one chain entry of a query). Tokens of other entities in between
    become isolated nodes of that graph, which changes the eigenvectors.
    """

    def __init__(self, n_eigenfuncs=256, **kwargs):
        super().__init__(**kwargs)
        self.n_eigenfuncs = n_eigenfuncs

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(data["feats"], ["token_bonds", "entity_id"])
        assert (
            data["feats"]["token_bonds"].shape[0]
            == data["feats"]["token_bonds"].shape[1]
        ), "Must provide square adjacency matrix for graph laplacian calculation"

    def calculate_eigenfuncs(self, edge_index):
        num_nodes = edge_index.max() + 1
        n = int(num_nodes)
        adj = _to_dense_adj(edge_index, n)
        adj = adj + torch.eye(adj.shape[0]) * 1e-2  # avoid a singular degree matrix
        node_deg_vec = adj.sum(axis=1, keepdim=True)
        node_deg_mat = torch.diag(node_deg_vec[:, 0])
        # Unnormalised Laplacian L = D - A of the (unit-weight) edge list.
        deg = torch.zeros(n).index_add_(0, edge_index[0], torch.ones(edge_index.shape[1]))
        L = torch.diag(deg) - _to_dense_adj(edge_index, n)

        eigenvalues, eigenvectors = scipy.linalg.eigh(L.cpu(), b=node_deg_mat.cpu())

        eigenvectors = eigenvectors[:, eigenvalues.argsort()]  # increasing order
        k_eig_vec = torch.from_numpy(
            np.real(eigenvectors[:, 1 : self.n_eigenfuncs + 1])
        ).float()
        return k_eig_vec * math.sqrt(num_nodes)

    def forward(self, data: dict) -> dict:
        token_bonds = torch.as_tensor(data["feats"]["token_bonds"])
        laplacian_vec = torch.zeros(token_bonds.shape[0], self.n_eigenfuncs)

        if token_bonds.sum() != 0:
            entity_id = data["feats"]["entity_id"]
            ori_edge_index = _dense_to_sparse(token_bonds)

            # group edges by entity_id
            edge_indices = {}
            for eidx in range(ori_edge_index.shape[1]):
                eid1 = entity_id[ori_edge_index[0, eidx]].item()
                eid2 = entity_id[ori_edge_index[1, eidx]].item()
                if eid1 != eid2:
                    continue
                if eid1 not in edge_indices:
                    edge_indices[eid1] = []
                edge_indices[eid1].append(eidx)

            for eid in edge_indices:
                eidxs = edge_indices[eid]
                sub_edge_index = ori_edge_index[:, eidxs]

                min_idx = sub_edge_index.min()
                num_nodes = sub_edge_index.max() - min_idx + 1
                sub_edge_index = sub_edge_index - min_idx
                start_idx, end_idx = (
                    sub_edge_index.min() + min_idx,
                    sub_edge_index.max() + min_idx,
                )

                eigenvecs = self.calculate_eigenfuncs(sub_edge_index)
                laplacian_vec[start_idx : end_idx + 1, : num_nodes - 1] = eigenvecs

            has_bond_mask = (token_bonds.sum(dim=1) > 0) & (token_bonds.sum(dim=0) > 0)
            laplacian_vec[~has_bond_mask] = 0.0

        data["feats"]["token_bonds_laplacian"] = laplacian_vec
        return data


# Sequence for ESMC and final feature aggregation.
class ExtractSequence(Transform):
    """``data["sequence_info"]["prot_seq"]``: one letter per token (X for non-protein tokens),
    with ':' wherever the entity changes. ESMC encodes it when the protein chains do not fit the
    budget for encoding each chain on its own."""

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(data["feats"], ["restype", "is_protein", "entity_id"])

    def forward(self, data: dict) -> dict:
        restype = data["feats"]["restype"].argmax(dim=-1)
        is_protein = data["feats"]["is_protein"]
        entity_id = data["feats"]["entity_id"]

        sequence = [AF3_TOKENS[r] for r in restype]
        prot_seq = []
        curr_entity = entity_id[0]
        for i, res in enumerate(sequence):
            if entity_id[i] != curr_entity:
                prot_seq.append(":")
                curr_entity = entity_id[i]
            prot_seq.append(res if is_protein[i] else "UNK")

        data["sequence_info"] = {"prot_seq": "".join([restype_3to1[r] for r in prot_seq])}
        return data


class AggregateInferenceFeatures(Transform):
    """One-hot encode the reference-conformer features and record the representative atom of
    every token (Cβ for protein, Cα for glycine, C4/C2 for nucleotides, the atom itself for
    atomized tokens) as ``token_rep_atom_idxs``."""

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(data, ["atom_array", "feats"])

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        feats = data["feats"]
        # Atom names are encoded as ord(c) - 32 (the first 32 characters never occur).
        feats["ref_atom_name_chars"] = F.one_hot(feats["ref_atom_name_chars"].long(), num_classes=64)
        # Elements are one-hot encoded by atomic number up to 128.
        feats["ref_element"] = F.one_hot(feats["ref_element"].long(), num_classes=128)
        # Reference conformers that could not be generated are NaN.
        feats["ref_pos"] = torch.nan_to_num(feats["ref_pos"], nan=0.0)
        feats["token_rep_atom_idxs"] = torch.tensor(get_af3_token_representative_idxs(data["atom_array"]))
        return data


class MapUndesiredPolymerResidues(Transform):
    """Map polymer residues on an exclusion list (AlphaFold3's excluded components) to their
    canonical residue when it has the same heavy atoms, and otherwise atomize them (e.g. MSE,
    whose selenium has no counterpart in MET). Unlike atomworks' ``HandleUndesiredResTokens``,
    no non-polymer component is removed."""

    def __init__(self, undesired_res_tokens):
        from atomworks.ml.transforms.filters import HandleUndesiredResTokens

        self._handler = HandleUndesiredResTokens(undesired_res_tokens=tuple(undesired_res_tokens))
        self.undesired_res_tokens = tuple(undesired_res_tokens)

    def check_input(self, data: dict) -> None:
        check_contains_keys(data, ["atom_array"])
        check_atom_array_annotation(data, ["res_name", "is_polymer", "pn_unit_iid", "chain_type"])

    def forward(self, data: dict) -> dict:
        from atomworks.constants import HYDROGEN_LIKE_SYMBOLS

        atom_array = data["atom_array"]
        if "atomize" not in atom_array.get_annotation_categories():
            atom_array.set_annotation("atomize", np.zeros(len(atom_array), dtype=bool))

        to_remove = np.isin(atom_array.res_name, self.undesired_res_tokens) & atom_array.is_polymer
        if np.any(to_remove):
            starts_stops = get_token_starts(atom_array, add_exclusive_stop=True)
            starts, stops = starts_stops[:-1], starts_stops[1:]
            mapped = {}
            for token_idx in np.where(to_remove[starts])[0]:
                start, stop = starts[token_idx], stops[token_idx]
                old_res_name = atom_array.res_name[start]
                to_keep, new_res_name = self._handler._map_to_closest_canonical_residue(
                    res_name=old_res_name,
                    chain_type=atom_array.chain_type[start],
                    has_hydrogens=np.isin(atom_array.element[start:stop], HYDROGEN_LIKE_SYMBOLS).any(),
                    atom_name=tuple(atom_array.atom_name[start:stop]),
                )
                if new_res_name == old_res_name:
                    atom_array.atomize[start:stop] = True
                to_remove[start:stop] = ~to_keep
                atom_array.res_name[start:stop] = new_res_name
                mapped[old_res_name] = new_res_name
            for old, new in mapped.items():
                logger.warning(
                    f"Polymer residue {old} is on AlphaFold3's list of excluded components: "
                    + (f"mapped to {new}." if new != old else "represented atom by atom.")
                )
            atom_array = atom_array[~to_remove]
        data["atom_array"] = atom_array
        return data
