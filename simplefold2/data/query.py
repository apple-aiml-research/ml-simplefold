#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Input queries: OpenFold3-compatible JSON and FASTA, parsed and validated into ``Query``.

JSON in the OpenFold3 query format::

    {"seeds": [42, 43],
     "queries": {"my_complex": {
        "chains": [
          {"molecule_type": "protein", "chain_ids": ["A", "B"], "sequence": "MKT...",
           "non_canonical_residues": {"5": "SEP"}, "main_msa_file_paths": "msas/a.a3m"},
          {"molecule_type": "dna", "chain_ids": "C", "sequence": "GACCTCTGG"},
          {"molecule_type": "ligand", "chain_ids": "D", "ccd_codes": "ATP"},
          {"molecule_type": "ligand", "chain_ids": "E", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
          {"molecule_type": "ligand", "chain_ids": "G", "ccd_codes": ["NAG", "NAG"]}],
        "bonded_atom_pairs": [[["A", 11, "ND2"], ["G", 1, "C1"]], [["G", 1, "O4"], ["G", 2, "C1"]]]}}}

SimpleFold2 extensions: ``seeds`` is honoured (top level or per query), ``bonded_atom_pairs``
takes AlphaFold3 semantics ``[chain_id, residue (1-based), atom_name]``, and ``use_msas`` may be
set per chain. OpenFold3 fields that SimpleFold2 does not use (paired MSAs, templates) are
accepted with a warning; fields that would change the meaning of the input (SDF ligands,
``covalent_bonds``) are rejected.

FASTA: one file is one query (named after the file). A header ``>CHAIN_IDS|TYPE[|MSA]`` gives
comma-separated chain ids (copies), the type (protein, dna, rna, ccd, smiles) and optionally an
MSA path or ``none``. Records without a type are proteins; ``:`` inside such a sequence separates
chains, which get ids A, B, ...
"""

import json
import logging
import re
import string
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

MOLECULE_TYPES = ("protein", "dna", "rna", "ligand")
ALPHABETS = {
    "protein": set("ACDEFGHIKLMNPQRSTVWYXUO"),
    "dna": set("ACGTN"),
    "rna": set("ACGUN"),
}
CHAIN_ID_RE = re.compile(r"^[A-Za-z0-9]{1,4}$")
QUERY_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
FASTA_EXTENSIONS = (".fa", ".fasta", ".fas", ".faa")

TOP_LEVEL_KEYS = {"queries", "seeds"}
QUERY_KEYS = {"chains", "use_msas", "use_main_msas", "use_paired_msas", "seeds", "bonded_atom_pairs",
              "covalent_bonds"}
CHAIN_KEYS = {"molecule_type", "chain_ids", "sequence", "non_canonical_residues", "ccd_codes", "smiles",
              "main_msa_file_paths", "use_msas", "description"}
CHAIN_KEYS_IGNORED = {"paired_msa_file_paths", "template_alignment_file_path", "template_entry_chain_ids"}
CHAIN_KEYS_REJECTED = {"sdf_file_path": "SDF ligands are not supported; give the ligand as a CCD code or SMILES"}


class QueryError(ValueError):
    """Invalid input query."""


@dataclass
class Chain:
    molecule_type: str
    chain_ids: list[str]
    sequence: str | None = None
    non_canonical_residues: dict[int, str] = field(default_factory=dict)
    ccd_codes: list[str] | None = None
    smiles: str | None = None
    msa_paths: list[str] = field(default_factory=list)
    use_msas: bool | None = None
    description: str | None = None

    def residue_names(self) -> list[str]:
        """CCD code of every residue (polymers) or component (ligands given as CCD codes)."""
        from atomworks.enums import ChainType
        from atomworks.io.utils.sequence import get_3_from_1_letter_code

        if self.molecule_type == "ligand":
            return list(self.ccd_codes or [])
        chain_type = {"protein": ChainType.POLYPEPTIDE_L, "dna": ChainType.DNA, "rna": ChainType.RNA}[self.molecule_type]
        special = {"U": "SEC", "O": "PYL"} if self.molecule_type == "protein" else {}
        names = []
        for pos, letter in enumerate(self.sequence, start=1):
            if pos in self.non_canonical_residues:
                names.append(self.non_canonical_residues[pos])
            elif letter in special:
                names.append(special[letter])
            else:
                names.append(get_3_from_1_letter_code(letter, chain_type=chain_type))
        return names


@dataclass(frozen=True)
class AtomRef:
    chain_id: str
    residue: int  # 1-based
    atom_name: str


@dataclass
class Query:
    name: str
    chains: list[Chain]
    bonded_atom_pairs: list[tuple[AtomRef, AtomRef]] = field(default_factory=list)
    seeds: list[int] | None = None
    use_msas: bool = True
    warnings: list[str] = field(default_factory=list)

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        log.warning(f"[{self.name}] {message}")

    def chain_by_id(self) -> dict[str, Chain]:
        return {cid: c for c in self.chains for cid in c.chain_ids}

    def to_json(self) -> dict:
        chains = []
        for c in self.chains:
            d = {"molecule_type": c.molecule_type, "chain_ids": list(c.chain_ids)}
            if c.sequence is not None:
                d["sequence"] = c.sequence
            if c.non_canonical_residues:
                d["non_canonical_residues"] = {str(k): v for k, v in sorted(c.non_canonical_residues.items())}
            if c.ccd_codes is not None:
                d["ccd_codes"] = list(c.ccd_codes)
            if c.smiles is not None:
                d["smiles"] = c.smiles
            if c.msa_paths:
                d["main_msa_file_paths"] = list(c.msa_paths)
            if c.use_msas is not None:
                d["use_msas"] = c.use_msas
            if c.description is not None:
                d["description"] = c.description
            chains.append(d)
        q = {"chains": chains, "use_msas": self.use_msas}
        if self.bonded_atom_pairs:
            q["bonded_atom_pairs"] = [
                [[a.chain_id, a.residue, a.atom_name], [b.chain_id, b.residue, b.atom_name]]
                for a, b in self.bonded_atom_pairs
            ]
        if self.seeds is not None:
            q["seeds"] = list(self.seeds)
        return q


def _no_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise QueryError(f"Duplicate key {k!r} in JSON object")
        out[k] = v
    return out


def _as_list(value, what: str) -> list:
    if value is None:
        return []
    if isinstance(value, (str, int)):
        return [value]
    if isinstance(value, list):
        return value
    raise QueryError(f"{what} must be a string or a list, got {type(value).__name__}")


def _parse_seeds(value, where: str) -> list[int] | None:
    if value is None:
        return None
    seeds = _as_list(value, f"{where}.seeds")
    if not seeds or not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in seeds):
        raise QueryError(f"{where}.seeds must be a non-empty list of non-negative integers")
    return [int(s) for s in seeds]


def _resolve_msa_paths(value, base_dir: Path, where: str) -> list[str]:
    paths = []
    for p in _as_list(value, f"{where}.main_msa_file_paths"):
        if not isinstance(p, str) or not p:
            raise QueryError(f"{where}.main_msa_file_paths entries must be non-empty strings")
        path = Path(p).expanduser()
        if not path.is_absolute():
            path = base_dir / path
        paths.append(str(path.resolve()))
    return paths


def _parse_chain(raw: dict, query: Query, index: int, base_dir: Path) -> Chain:
    where = f"{query.name}.chains[{index}]"
    if not isinstance(raw, dict):
        raise QueryError(f"{where} must be an object")
    for key in raw:
        if key in CHAIN_KEYS_REJECTED:
            if raw[key] is not None:
                raise QueryError(f"{where}.{key}: {CHAIN_KEYS_REJECTED[key]}")
        elif key in CHAIN_KEYS_IGNORED:
            if raw[key] not in (None, [], ""):
                query.warn(f"{where}.{key} is ignored (SimpleFold2 uses neither paired MSAs nor templates)")
        elif key not in CHAIN_KEYS:
            raise QueryError(f"{where}: unknown field {key!r}")

    mtype = str(raw.get("molecule_type", "")).lower()
    if mtype not in MOLECULE_TYPES:
        raise QueryError(f"{where}.molecule_type must be one of {MOLECULE_TYPES}, got {raw.get('molecule_type')!r}")
    chain_ids = [str(c) for c in _as_list(raw.get("chain_ids"), f"{where}.chain_ids")]
    if not chain_ids:
        raise QueryError(f"{where}.chain_ids is required")
    for cid in chain_ids:
        if not CHAIN_ID_RE.match(cid):
            raise QueryError(f"{where}: chain id {cid!r} must be 1-4 letters or digits")

    chain = Chain(molecule_type=mtype, chain_ids=chain_ids, description=raw.get("description"))
    use_msas = raw.get("use_msas")
    if use_msas is not None:
        if not isinstance(use_msas, bool):
            raise QueryError(f"{where}.use_msas must be true or false")
        chain.use_msas = use_msas

    if mtype == "ligand":
        for key in ("sequence", "non_canonical_residues"):
            if raw.get(key) not in (None, "", {}):
                raise QueryError(f"{where}: ligands take ccd_codes or smiles, not {key}")
        has_ccd = raw.get("ccd_codes") not in (None, "", [])
        has_smiles = raw.get("smiles") not in (None, "")
        if has_ccd == has_smiles:
            raise QueryError(f"{where}: a ligand needs exactly one of ccd_codes or smiles")
        if has_ccd:
            chain.ccd_codes = [str(c).upper() for c in _as_list(raw["ccd_codes"], f"{where}.ccd_codes")]
        else:
            if not isinstance(raw["smiles"], str):
                raise QueryError(f"{where}.smiles must be a string")
            chain.smiles = raw["smiles"].strip()
        if raw.get("main_msa_file_paths") not in (None, [], ""):
            query.warn(f"{where}: MSAs are ignored for ligands")
        return chain

    seq = raw.get("sequence")
    if not isinstance(seq, str) or not seq.strip():
        raise QueryError(f"{where}.sequence is required for {mtype} chains")
    seq = re.sub(r"\s+", "", seq).upper()
    bad = sorted(set(seq) - ALPHABETS[mtype])
    if bad:
        raise QueryError(
            f"{where}: invalid {mtype} letters {bad}. Allowed: {''.join(sorted(ALPHABETS[mtype]))}. "
            "Give each chain separately; modified residues go in non_canonical_residues."
        )
    chain.sequence = seq

    ncr = raw.get("non_canonical_residues") or {}
    if not isinstance(ncr, dict):
        raise QueryError(f"{where}.non_canonical_residues must map 1-based positions to CCD codes")
    for pos, code in ncr.items():
        try:
            p = int(pos)
        except (TypeError, ValueError):
            raise QueryError(f"{where}.non_canonical_residues: position {pos!r} is not an integer") from None
        if not 1 <= p <= len(seq):
            raise QueryError(f"{where}.non_canonical_residues: position {p} outside 1..{len(seq)}")
        chain.non_canonical_residues[p] = str(code).upper()

    if mtype == "protein":
        chain.msa_paths = _resolve_msa_paths(raw.get("main_msa_file_paths"), base_dir, where)
    elif raw.get("main_msa_file_paths") not in (None, [], ""):
        query.warn(f"{where}: MSAs for {mtype.upper()} chains are ignored (the model uses no nucleic-acid MSAs)")
    return chain


def _parse_atom_ref(raw, where: str) -> AtomRef:
    if not (isinstance(raw, list) and len(raw) == 3):
        raise QueryError(f"{where} must be [chain_id, residue_number, atom_name]")
    cid, res, atom = raw
    if not isinstance(res, int) or isinstance(res, bool) or res < 1:
        raise QueryError(f"{where}: residue number must be a positive integer (1-based), got {res!r}")
    if not isinstance(atom, str) or not atom:
        raise QueryError(f"{where}: atom name must be a string, got {atom!r}")
    return AtomRef(str(cid), int(res), atom.strip())


def _parse_query(name: str, raw: dict, base_dir: Path, default_seeds) -> Query:
    if not isinstance(name, str) or not QUERY_NAME_RE.match(name):
        raise QueryError(f"Query name {name!r} must use only letters, digits, '.', '_' or '-'")
    if not isinstance(raw, dict):
        raise QueryError(f"Query {name!r} must be an object")
    query = Query(name=name, chains=[])
    for key in raw:
        if key not in QUERY_KEYS:
            query.warn(f"field {key!r} is not used by SimpleFold2 and is ignored")
    if raw.get("covalent_bonds") not in (None, []):
        raise QueryError(
            f"{name}.covalent_bonds is not supported (OpenFold3's integer atom ids have no defined meaning). "
            "Use bonded_atom_pairs: [[[chain_id, residue (1-based), atom_name], [chain_id, residue, atom_name]], ...]"
        )
    if raw.get("use_paired_msas") is True:
        query.warn("use_paired_msas is ignored (SimpleFold2 does not use paired MSAs)")
    use_msas = raw.get("use_msas", raw.get("use_main_msas", True))
    if not isinstance(use_msas, bool):
        raise QueryError(f"{name}.use_msas must be true or false")
    query.use_msas = use_msas
    query.seeds = _parse_seeds(raw.get("seeds"), name) or default_seeds

    chains_raw = raw.get("chains")
    if not isinstance(chains_raw, list) or not chains_raw:
        raise QueryError(f"{name}.chains must be a non-empty list")
    query.chains = [_parse_chain(c, query, i, base_dir) for i, c in enumerate(chains_raw)]

    seen = set()
    for c in query.chains:
        for cid in c.chain_ids:
            if cid in seen:
                raise QueryError(f"{name}: chain id {cid!r} is used more than once")
            seen.add(cid)

    for i, pair in enumerate(raw.get("bonded_atom_pairs") or []):
        if not (isinstance(pair, list) and len(pair) == 2):
            raise QueryError(f"{name}.bonded_atom_pairs[{i}] must be a pair of atoms")
        query.bonded_atom_pairs.append(
            (_parse_atom_ref(pair[0], f"{name}.bonded_atom_pairs[{i}][0]"),
             _parse_atom_ref(pair[1], f"{name}.bonded_atom_pairs[{i}][1]"))
        )
    return query


def parse_json(text: str, base_dir: Path | str = ".") -> list[Query]:
    try:
        data = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except json.JSONDecodeError as e:
        raise QueryError(f"Invalid JSON: {e}") from None
    if not isinstance(data, dict) or not isinstance(data.get("queries"), dict) or not data["queries"]:
        raise QueryError('Expected {"queries": {"<name>": {"chains": [...]}}}')
    for key in data:
        if key not in TOP_LEVEL_KEYS:
            log.warning(f"Top-level field {key!r} is not used by SimpleFold2 and is ignored")
    seeds = _parse_seeds(data.get("seeds"), "top level")
    return [_parse_query(n, q, Path(base_dir), seeds) for n, q in data["queries"].items()]


def _next_chain_ids(used: set, n: int) -> list[str]:
    out = []
    letters = string.ascii_uppercase
    candidates = list(letters) + [a + b for a in letters for b in letters]
    for c in candidates:
        if c not in used:
            out.append(c)
            used.add(c)
            if len(out) == n:
                return out
    raise QueryError("Too many chains")


def parse_fasta(text: str, name: str, base_dir: Path | str = ".") -> Query:
    base_dir = Path(base_dir)
    records = []
    header = None
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(lines)))
            header, lines = line[1:].strip(), []
        else:
            if header is None:
                raise QueryError("FASTA must start with a '>' header line")
            lines.append(line)
    if header is not None:
        records.append((header, "".join(lines)))
    if not records:
        raise QueryError("Empty FASTA")

    used = set()
    typed, untyped = [], []
    for hdr, seq in records:
        fields = [f.strip() for f in hdr.split("|")]
        if len(fields) >= 2 and fields[1].lower() in ("protein", "dna", "rna", "ccd", "smiles"):
            typed.append((fields, seq))
        else:
            untyped.append(seq)
    for fields, _ in typed:
        used.update(c.strip() for c in fields[0].split(","))

    chains_raw = []
    for fields, seq in typed:
        ids = [c.strip() for c in fields[0].split(",") if c.strip()]
        kind = fields[1].lower()
        entry = {"chain_ids": ids}
        if kind in ("protein", "dna", "rna"):
            entry.update(molecule_type=kind, sequence=seq)
            if len(fields) >= 3 and fields[2]:
                if fields[2].lower() == "none":
                    entry["use_msas"] = False
                else:
                    entry["main_msa_file_paths"] = fields[2]
        elif kind == "ccd":
            entry.update(molecule_type="ligand", ccd_codes=[c for c in re.split(r"[\s,]+", seq) if c])
        else:
            entry.update(molecule_type="ligand", smiles=seq)
        chains_raw.append(entry)
    for seq in untyped:
        parts = [p for p in seq.split(":") if p]
        ids = _next_chain_ids(used, len(parts))
        for cid, part in zip(ids, parts):
            chains_raw.append({"molecule_type": "protein", "chain_ids": [cid], "sequence": part})
    return _parse_query(name, {"chains": chains_raw}, base_dir, None)


def _query_name_from_path(path: Path) -> str:
    stem = path.name
    for ext in FASTA_EXTENSIONS + (".json",):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    name = re.sub(r"[^A-Za-z0-9._-]", "_", stem).lstrip("._-")
    return name or "query"


def load_queries(path: str | Path) -> list[Query]:
    """Queries from a JSON file, a FASTA file, or a directory of such files."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in FASTA_EXTENSIONS + (".json",))
        if not files:
            raise QueryError(f"No .json or FASTA files in {path}")
        queries = [q for f in files for q in load_queries(f)]
    elif path.suffix.lower() == ".json":
        queries = parse_json(path.read_text(), base_dir=path.parent)
    elif path.suffix.lower() in FASTA_EXTENSIONS:
        queries = [parse_fasta(path.read_text(), _query_name_from_path(path), base_dir=path.parent)]
    else:
        raise QueryError(f"Unsupported input {path}: expected .json, a FASTA file or a directory")
    names = [q.name for q in queries]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise QueryError(f"Duplicate query names: {dupes}")
    return queries


def validate(query: Query, check_files: bool = True) -> None:
    """Check CCD codes, modifications, bonds and MSA paths. Raises QueryError."""
    from simplefold2.data.ccd import ccd_code_exists, chem_comp_type, is_polymer_residue_of

    for i, c in enumerate(query.chains):
        where = f"{query.name}.chains[{i}]"
        for code in c.ccd_codes or []:
            if not ccd_code_exists(code):
                raise QueryError(f"{where}: unknown CCD code {code!r}")
        if c.ccd_codes and len(c.ccd_codes) > 1:
            linked = {a.chain_id for pair in query.bonded_atom_pairs for a in pair}
            if not set(c.chain_ids) <= linked:
                query.warn(f"{where}: multi-component ligand without bonded_atom_pairs; components are not linked")
        for pos, code in sorted(c.non_canonical_residues.items()):
            if not ccd_code_exists(code):
                raise QueryError(f"{where}.non_canonical_residues[{pos}]: unknown CCD code {code!r}")
            if not is_polymer_residue_of(code, c.molecule_type):
                # e.g. an ACE cap (non-polymer) in a protein, or a D-amino acid in an L-protein
                raise QueryError(
                    f"{where}.non_canonical_residues[{pos}]: {code} ({chem_comp_type(code).lower()}) cannot be "
                    f"part of a {c.molecule_type} chain; give it as a ligand chain linked to the polymer with "
                    "bonded_atom_pairs"
                )
        if check_files:
            for p in c.msa_paths:
                if not Path(p).exists():
                    raise QueryError(f"{where}: MSA path does not exist: {p}")

    by_id = query.chain_by_id()
    for i, (a, b) in enumerate(query.bonded_atom_pairs):
        for ref in (a, b):
            where = f"{query.name}.bonded_atom_pairs[{i}]"
            chain = by_id.get(ref.chain_id)
            if chain is None:
                raise QueryError(f"{where}: unknown chain {ref.chain_id!r}")
            if chain.smiles is not None:
                raise QueryError(f"{where}: atoms of SMILES ligands cannot be addressed; give the ligand as CCD code(s)")
            names = chain.residue_names()
            if not 1 <= ref.residue <= len(names):
                raise QueryError(f"{where}: residue {ref.residue} outside 1..{len(names)} of chain {ref.chain_id}")
            if ref.atom_name not in _ccd_atom_names(names[ref.residue - 1]):
                raise QueryError(
                    f"{where}: atom {ref.atom_name!r} not in residue {names[ref.residue - 1]} "
                    f"({ref.chain_id} {ref.residue})"
                )


def _ccd_atom_names(code: str) -> set:
    from atomworks.io.utils.ccd import atom_array_from_ccd_code

    return set(atom_array_from_ccd_code(code).atom_name.tolist())
