#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Build the input structure (an atomworks AtomArray without coordinates) from a ``Query``."""

import logging
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem

from simplefold2.data.ccd import ccd_code_exists, smiles_to_ccd_code, smiles_to_molblock
from simplefold2.data.query import Query, QueryError

log = logging.getLogger(__name__)

CHAIN_TYPES = {"protein": "polypeptide(L)", "dna": "polydeoxyribonucleotide", "rna": "polyribonucleotide"}


def _ligand_names(n_needed: int) -> list[str]:
    """Residue names for SMILES ligands that cannot collide with a CCD code."""
    names = []
    i = 1
    while len(names) < n_needed:
        name = f"LIG{i}" if i < 10 else f"LG{i:02d}"
        if not ccd_code_exists(name):
            names.append(name)
        i += 1
    return names


def resolve_smiles(query: Query, seed: int = 0, use_ccd: bool = True) -> dict:
    """Decide how each SMILES ligand is built.

    Returns ``{canonical_isomeric_smiles: ("ccd", code) | ("sdf", res_name, molblock)}``. A SMILES
    whose molecule is in the CCD (same InChIKey, stereo included) uses the CCD entry; otherwise
    an RDKit conformer (embedded with ``seed``) under a unique residue name.
    """
    canon = {}
    for c in query.chains:
        if c.smiles is None:
            continue
        mol = Chem.MolFromSmiles(c.smiles)
        if mol is None:
            raise QueryError(f"{query.name}: invalid SMILES {c.smiles!r} (chains {c.chain_ids})")
        canon.setdefault(Chem.MolToSmiles(mol, isomericSmiles=True), c.chain_ids)

    plan = {}
    unresolved = []
    for smi in canon:
        code = smiles_to_ccd_code(smi) if use_ccd else None
        if code is not None:
            plan[smi] = ("ccd", code)
            log.info(f"[{query.name}] SMILES {smi} is CCD component {code}")
        else:
            unresolved.append(smi)
    for smi, name in zip(unresolved, _ligand_names(len(unresolved))):
        plan[smi] = ("sdf", name, smiles_to_molblock(smi, seed=seed))
        query.warn(
            f"SMILES ligand {smi} (chains {canon[smi]}) is not in the CCD; using an RDKit conformer "
            f"as its reference structure (residue name {name}). Covalently attached ligands need the "
            "SMILES of the bonded form."
        )
    return plan


def build_components(query: Query, smiles_plan: dict, workdir: Path) -> tuple[list, list[tuple[str, str]]]:
    """atomworks chemical components (one per chain copy) and covalent-bond strings. SMILES
    conformers are written as SDF files into ``workdir`` (atomworks reads ligands from files)."""
    from atomworks.enums import ChainType
    from atomworks.io.tools.inference import CCDComponent, SDFComponent, SequenceComponent

    def tokens(codes):
        # atomworks reads parenthesised entries as CCD codes and bare letters as one-letter codes.
        return [f"({code})" for code in codes]

    components = []
    for c in query.chains:
        for cid in c.chain_ids:
            if c.molecule_type in CHAIN_TYPES:
                components.append(
                    SequenceComponent(seq=tokens(c.residue_names()), chain_type=CHAIN_TYPES[c.molecule_type], chain_id=cid)
                )
            elif c.ccd_codes is not None and len(c.ccd_codes) == 1:
                components.append(CCDComponent(ccd_code=c.ccd_codes[0], chain_id=cid))
            elif c.ccd_codes is not None:
                # Several CCD components in one ligand (e.g. a glycan), linked by bonded_atom_pairs.
                components.append(SequenceComponent(seq=tokens(c.ccd_codes), chain_type=ChainType.BRANCHED, chain_id=cid))
            else:
                entry = smiles_plan[Chem.MolToSmiles(Chem.MolFromSmiles(c.smiles), isomericSmiles=True)]
                if entry[0] == "ccd":
                    components.append(CCDComponent(ccd_code=entry[1], chain_id=cid))
                else:
                    _, res_name, molblock = entry
                    sdf = workdir / f"{res_name}.sdf"
                    if not sdf.exists():
                        sdf.write_text(molblock + "$$$$\n")
                    components.append(SDFComponent(path=str(sdf), chain_id=cid, res_name=res_name))

    by_id = query.chain_by_id()
    bonds = []
    for a, b in query.bonded_atom_pairs:
        ends = []
        for ref in (a, b):
            res_name = by_id[ref.chain_id].residue_names()[ref.residue - 1]
            ends.append(f"{ref.chain_id}/{res_name}/{ref.residue}/{ref.atom_name}")
        bonds.append(tuple(ends))
    return components, bonds


def build_structure(query: Query, smiles_seed: int = 0, smiles_to_ccd: bool = True) -> dict:
    """Query -> ``{"atom_array", "extra_info", "smiles_plan"}`` for featurization.

    Polymer atoms have no coordinates (set to 0); CCD ligands keep their ideal coordinates and
    SMILES ligands their RDKit conformer (embedded with ``smiles_seed``), which carry the
    stereochemistry.
    """
    from atomworks.io.parser import parse_atom_array
    from atomworks.io.tools.inference import components_to_atom_array

    smiles_plan = resolve_smiles(query, seed=smiles_seed, use_ccd=smiles_to_ccd)
    with tempfile.TemporaryDirectory(prefix="sf2_ligands_") as workdir:
        components, bonds = build_components(query, smiles_plan, Path(workdir))
        try:
            atom_array = components_to_atom_array(components, bonds=bonds or None)
        except Exception as e:
            raise QueryError(f"{query.name}: could not build the input structure: {e}") from e

    parsed = parse_atom_array(
        atom_array,
        build_assembly="_spoof",
        add_missing_atoms=True,
        remove_ccds=[],
        remove_waters=True,
        hydrogen_policy="remove",
        # Copies of a ligand all sit at the CCD ideal coordinates; the symmetry-centre fix would
        # treat them as clashing duplicates and delete them.
        fix_ligands_at_symmetry_centers=False,
    )
    assemblies = parsed["assemblies"]
    atom_array = assemblies[next(iter(assemblies))][0]

    # Only missing coordinates are zeroed: CCD ideal and RDKit coordinates define ligand stereo.
    coord = atom_array.coord
    coord[np.isnan(coord)] = 0.0
    atom_array.coord = coord
    atom_array.occupancy = np.ones(len(atom_array), dtype=atom_array.occupancy.dtype)

    query_order = [cid for c in query.chains for cid in c.chain_ids]
    present = set(np.unique(atom_array.chain_id).tolist())
    if set(query_order) != present:
        raise QueryError(f"{query.name}: chains {sorted(set(query_order) - present)} were lost while building the input")

    # atomworks sorts the chains by id when it adds missing atoms; restore the query order, which
    # is the token order seen by the model and the chain order of the output.
    rank = {cid: i for i, cid in enumerate(query_order)}
    atom_array = atom_array[np.argsort([rank[cid] for cid in atom_array.chain_id], kind="stable")]

    extra_info = dict(parsed.get("extra_info", {}))
    return {"atom_array": atom_array, "extra_info": extra_info, "smiles_plan": smiles_plan}
