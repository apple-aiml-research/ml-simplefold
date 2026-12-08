#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Chemical Component Dictionary (CCD) helpers and SMILES ligand handling.

The CCD comes from atomworks: the directory in ``CCD_MIRROR_PATH`` if that environment variable
is set, otherwise the copy bundled with biotite. The SMILES lookup always searches biotite's
copy.
"""

import functools
import logging
from collections import Counter

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

log = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def available_ccd_codes() -> frozenset:
    from atomworks.io.utils.ccd import get_available_ccd_codes

    return frozenset(get_available_ccd_codes())


def ccd_code_exists(code: str) -> bool:
    return code in available_ccd_codes()


def chem_comp_type(code: str) -> str:
    """CCD ``chem_comp.type`` (e.g. "L-PEPTIDE LINKING", "DNA LINKING", "NON-POLYMER")."""
    from atomworks.io.utils.ccd import get_chem_comp_type

    return str(get_chem_comp_type(code, mode="raise")).upper()


_CHAIN_TYPES = {"protein": "POLYPEPTIDE_L", "dna": "DNA", "rna": "RNA"}


def is_polymer_residue_of(code: str, molecule_type: str) -> bool:
    """Whether a CCD code can sit in a polymer chain of ``molecule_type`` (protein/dna/rna): its
    chem_comp type must be one atomworks accepts for that chain type."""
    from atomworks.enums import ChainType, ChainTypeInfo

    valid = ChainTypeInfo.VALID_CHEM_COMP_TYPES[ChainType[_CHAIN_TYPES[molecule_type]]]
    return chem_comp_type(code) in valid


# SMILES to CCD code.
def _heavy_formula(elements) -> str:
    counts = Counter(e.upper() for e in elements if e.upper() not in ("H", "D"))
    return " ".join(f"{e}{counts[e]}" for e in sorted(counts))


@functools.lru_cache(maxsize=1)
def _ccd_codes_by_heavy_formula() -> dict:
    """Heavy-atom formula -> CCD codes, from biotite's bundled CCD (released entries only)."""
    from biotite.structure.info.ccd import get_ccd

    block = get_ccd()
    atoms = block["chem_comp_atom"]
    comp_ids = atoms["comp_id"].as_array(str)
    elements = atoms["type_symbol"].as_array(str)
    status = dict(
        zip(
            block["chem_comp"]["id"].as_array(str),
            block["chem_comp"]["pdbx_release_status"].as_array(str),
        )
    )
    index = {}
    order = np.argsort(comp_ids, kind="stable")
    comp_sorted, elem_sorted = comp_ids[order], elements[order]
    bounds = np.flatnonzero(np.r_[True, comp_sorted[1:] != comp_sorted[:-1], True])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        code = comp_sorted[lo]
        if status.get(code, "REL") == "OBS":
            continue
        index.setdefault(_heavy_formula(elem_sorted[lo:hi]), []).append(code)
    return index


def _inchikey_core(key: str) -> str:
    """InChIKey without the protonation flag (last character), so that e.g. a deprotonated
    phosphate in a SMILES still matches the fully protonated CCD entry."""
    return key[:25]


@functools.lru_cache(maxsize=4096)
def _ccd_inchikey(code: str) -> str | None:
    from atomworks.io.tools.rdkit import ccd_code_to_rdkit

    try:
        mol = ccd_code_to_rdkit(code, hydrogen_policy="remove")
        return Chem.MolToInchiKey(mol) or None
    except Exception:
        return None


def smiles_to_ccd_code(smiles: str) -> str | None:
    """CCD code of the molecule described by ``smiles`` (same InChIKey, ignoring protonation),
    or None. Stereochemistry must match exactly: a SMILES without stereo does not match a CCD
    entry with defined stereocentres."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    key = Chem.MolToInchiKey(mol)
    if not key:
        return None
    formula = _heavy_formula(a.GetSymbol() for a in mol.GetAtoms())
    candidates = sorted(_ccd_codes_by_heavy_formula().get(formula, []))
    matches = [c for c in candidates if (k := _ccd_inchikey(c)) and _inchikey_core(k) == _inchikey_core(key)]
    if not matches:
        return None
    # Prefer free ligands over polymer-linking variants, then the shortest, then alphabetical.
    matches.sort(key=lambda c: ("LINKING" in chem_comp_type(c), len(c), c))
    if len(matches) > 1:
        log.info(f"SMILES {smiles} matches CCD codes {matches}; using {matches[0]}")
    return matches[0]


# SMILES to a 3-D molecule.
def _cip_labels(mol: Chem.Mol) -> dict:
    return dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False))


def smiles_to_molblock(smiles: str, seed: int = 0, attempts: int = 5, timeout: float = 120.0) -> str:
    """Embed a SMILES in 3-D (ETKDGv3, deterministic for a given seed) and return a MOL block
    without hydrogens.

    The coordinates carry the stereochemistry into featurization, so the embedding must succeed
    and reproduce every stereocentre of the SMILES; otherwise this raises.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    # Stereocentres the SMILES specifies (unspecified ones may come out either way).
    want = {i: label for i, label in _cip_labels(mol).items() if label != "?"}
    mol_h = Chem.AddHs(mol)
    for attempt in range(attempts):
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed) + attempt
        params.enforceChirality = True
        params.useRandomCoords = attempt > 0
        params.timeout = int(timeout)
        if AllChem.EmbedMolecule(mol_h, params) != 0:
            continue
        try:
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
        except Exception as e:
            log.info(f"Force-field optimisation of SMILES {smiles} failed ({e}); using the embedded geometry")
        heavy = Chem.RemoveHs(mol_h)
        check = Chem.Mol(heavy)
        Chem.AssignStereochemistryFrom3D(check)
        got = _cip_labels(check)
        if any(got.get(i) != label for i, label in want.items()):
            continue
        return Chem.MolToMolBlock(heavy)
    raise RuntimeError(
        f"Could not embed SMILES {smiles} in 3-D with its stereochemistry intact "
        f"({attempts} attempts). Check the SMILES, or give the ligand as a CCD code."
    )
