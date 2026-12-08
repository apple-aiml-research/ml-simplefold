#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""mmCIF output."""

import biotite.structure.io.pdbx as pdbx
import numpy as np
from atomworks.io.utils.io_utils import to_cif_file
from biotite.structure import AtomArray, get_chain_starts, get_residue_starts

# atomworks lower-cases ``_entity_poly.type``; mmCIF capitalises the chirality.
_POLYMER_TYPES = {"polypeptide(l)": "polypeptide(L)", "polypeptide(d)": "polypeptide(D)"}


def _entity_poly_seq(atom_array: AtomArray) -> dict | None:
    """``_entity_poly_seq`` columns: the residues of one chain per polymer entity, numbered from 1."""
    needed = ("chain_entity", "chain_iid", "is_polymer", "res_name")
    if not len(atom_array) or any(n not in atom_array.get_annotation_categories() for n in needed):
        return None
    polymer = atom_array[atom_array.is_polymer.astype(bool)]
    rows = {"entity_id": [], "num": [], "mon_id": [], "hetero": []}
    for entity_id in np.unique(polymer.chain_entity):
        in_entity = polymer.chain_entity == entity_id
        chain = polymer[in_entity & (polymer.chain_iid == polymer.chain_iid[in_entity][0])]
        for num, start in enumerate(get_residue_starts(chain), start=1):
            rows["entity_id"].append(str(entity_id))
            rows["num"].append(str(num))
            rows["mon_id"].append(str(chain.res_name[start]))
            rows["hetero"].append("n")
    return rows if rows["entity_id"] else None


def write_structure(atom_array: AtomArray, coords, path: str, entry_id: str | None = None,
                    b_factors=None) -> str:
    """Write predicted coordinates as mmCIF (occupancy 1) with all bonds (intra-residue in
    ``_chem_comp_bond``, inter-residue in ``_struct_conn``). ``b_factors``: per-atom values for
    the B-factor column, e.g. pLDDT (default 0).

    On top of atomworks' writer, for tools that read mmCIF strictly (OpenStructure, DockQ): entity
    ids start at 1; ``_entity``, ``_struct_asym`` and ``_entity_poly_seq`` are written; polymer
    residues (modified ones included) are ATOM records and everything else HETATM; polymer types
    use the mmCIF spelling; formal charges are plain integers.
    """
    atom_array = atom_array.copy()
    atom_array.coord = np.asarray(coords, dtype=np.float32)
    if b_factors is None:
        b_factors = np.zeros(len(atom_array), dtype=np.float32)
    else:  # two decimals (float32 values would be written as e.g. 51.18000030517578)
        b_factors = np.round(np.asarray(b_factors, dtype=np.float64), 2)
    atom_array.set_annotation("b_factor", b_factors)
    atom_array.set_annotation("occupancy", np.ones(len(atom_array), dtype=np.float32))
    # atomworks numbers entities from 0; mmCIF entity ids start at 1.
    for name in ("chain_entity", "label_entity_id"):
        if name in atom_array.get_annotation_categories():
            atom_array.set_annotation(name, atom_array.get_annotation(name).astype(int) + 1)
    to_cif_file(atom_array, path, id=entry_id, author="SimpleFold2", include_bonds=True)

    cif = pdbx.CIFFile.read(path)
    block = cif.block
    if "entity_poly" in block:
        types = block["entity_poly"]["type"].as_array(str)
        block["entity_poly"]["type"] = np.array([_POLYMER_TYPES.get(t, t) for t in types])
    site = block["atom_site"]
    is_polymer = atom_array.is_polymer.astype(bool)
    site["group_PDB"] = np.where(is_polymer, "ATOM", "HETATM")
    if "pdbx_formal_charge" in site:
        site["pdbx_formal_charge"] = np.char.lstrip(site["pdbx_formal_charge"].as_array(str), "+")
    entities, asym = {}, {}
    chain_starts = get_chain_starts(atom_array, add_exclusive_stop=True)
    for start, stop in zip(chain_starts[:-1], chain_starts[1:]):
        entity_id = str(atom_array.chain_entity[start])
        if is_polymer[start]:
            kind = "polymer"
        else:  # multi-residue ligands (glycans) are "branched" entities in mmCIF
            kind = "branched" if len(get_residue_starts(atom_array[start:stop])) > 1 else "non-polymer"
        entities.setdefault(entity_id, kind)
        asym[str(atom_array.chain_id[start])] = entity_id
    order = sorted(entities, key=int)
    block["entity"] = pdbx.CIFCategory({"id": order, "type": [entities[e] for e in order]})
    block["struct_asym"] = pdbx.CIFCategory({"id": list(asym), "entity_id": list(asym.values())})
    seq = _entity_poly_seq(atom_array)
    if seq is not None:
        block["entity_poly_seq"] = pdbx.CIFCategory(seq)
    cif.write(path)
    return path
