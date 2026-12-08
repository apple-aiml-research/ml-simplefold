#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Per-chain sequences and MSA context for the protein language models.

``ExtractFullSequences`` runs inside the featurization pipeline and records, for every polymer
chain, its full one-letter sequence plus the index maps between residues and tokens. The MSA
stage then runs once per sample: ``SampleAndFilterMSA`` draws up to ``n_msa`` alignment rows per
chain, ``BuildMSAContext`` turns them into a gap-free comma-separated context string and
``E1MSATokenize`` tokenizes ``context + sequence`` for E1.
"""

import difflib
import gzip
import logging
import string
from pathlib import Path

import numpy as np
import torch
from atomworks.ml.transforms.base import Transform
from atomworks.ml.utils.token import get_token_starts
from biotite.sequence import NucleotideSequence, ProteinSequence
from biotite.structure import (
    filter_amino_acids,
    filter_nucleotides,
    get_chain_starts,
    get_residue_starts,
    get_residues,
    to_sequence,
)
from biotite.structure.info import (
    amino_acid_names,
    nucleotide_names,
    one_letter_code,
)

log = logging.getLogger(__name__)

# biotite's '*any*' placeholders, matching to_sequence's own convention.
_PEPTIDE_ANY = "X"
_NUCLEIC_ANY = "N"


def _accepted_symbols(seq_cls, probe: str) -> frozenset:
    """Single characters ``seq_cls`` will accept, derived from biotite rather than hardcoded."""
    ok = set()
    for code in range(ord("A"), ord("Z") + 1):
        c = chr(code)
        try:
            seq_cls(c)
        except Exception:
            continue
        ok.add(c)
    assert set(probe) <= ok, f"{seq_cls.__name__} rejects {probe}"
    return frozenset(ok)


_PEPTIDE_SYMBOLS = _accepted_symbols(ProteinSequence, "ACDEFGHIKLMNPQRSTVWY")
_NUCLEIC_SYMBOLS = _accepted_symbols(NucleotideSequence, "ACGT")


def _chain_sequence_robust(chain) -> str:
    """One-letter sequence for a single polymer chain, one symbol per residue.

    Mirrors ``biotite.structure.to_sequence``'s per-chain rules (peptide-vs-nucleic by
    residue-name majority, hetero -> '*any*', U->C / O->K in peptides, U->T in nucleics) but
    also maps any residue whose CCD one-letter code is not a single accepted symbol (e.g.
    inosine, or multi-character chromophore codes) to the '*any*' placeholder, so that
    ``len(result) == number of residues in `chain```.
    """
    _, residues = get_residues(chain)
    aa_count = np.count_nonzero(np.isin(residues, amino_acid_names()))
    nuc_count = np.count_nonzero(np.isin(residues, nucleotide_names()))
    # Match to_sequence's tie-break: only a strict aa majority makes it a peptide.
    is_peptide = aa_count > nuc_count
    names = set(amino_acid_names()) if is_peptide else set(nucleotide_names())
    any_symbol = _PEPTIDE_ANY if is_peptide else _NUCLEIC_ANY
    symbols = _PEPTIDE_SYMBOLS if is_peptide else _NUCLEIC_SYMBOLS
    subs = {"U": "C", "O": "K"} if is_peptide else {"U": "T"}

    out = []
    for res in residues:
        code = one_letter_code(res) if res in names else None
        if code is None:
            out.append(any_symbol)
            continue
        code = subs.get(code.upper(), code.upper())
        out.append(code if len(code) == 1 and code in symbols else any_symbol)
    return "".join(out)


def _per_chain_sequences(polymer_atoms):
    """``(chain_atom_starts, {chain_id: sequence})`` for a polymer-only AtomArray.

    Uses ``to_sequence`` and falls back to :func:`_chain_sequence_robust` per chain when it
    raises or returns a sequence whose length disagrees with the chain's residue count.
    Post-condition: for every chain, ``len(seq) == that chain's residue count``.
    """
    chain_atom_starts = get_chain_starts(polymer_atoms)
    try:
        sequences, ts_starts = to_sequence(polymer_atoms, allow_hetero=True)
        chain_atom_starts = ts_starts
        seqs = {
            polymer_atoms.chain_id[s]: str(seq)
            for s, seq in zip(chain_atom_starts, sequences)
        }
    except Exception:  # e.g. a one-letter code outside biotite's alphabet; handled per chain below
        seqs = {}

    stops = np.append(chain_atom_starts[1:], len(polymer_atoms))
    for start, stop in zip(chain_atom_starts, stops):
        cid = polymer_atoms.chain_id[start]
        chain = polymer_atoms[start:stop]
        n_res = len(get_residue_starts(chain))
        if len(seqs.get(cid, "")) != n_res:
            seqs[cid] = _chain_sequence_robust(chain)
    return chain_atom_starts, seqs


class ExtractFullSequences(Transform):
    """Extract per-chain polymer sequences and the gather/scatter indices that place
    per-residue PLM embeddings on the tokens.

    Gather indices are in biotite-residue space (consistent with to_sequence), not atomworks
    token space, so they index directly into per-chain embeddings.

    Adds to data:
        full_seqs: dict[chain_id, str], the one-letter sequence of each polymer chain.
        seq_gather_idxs: dict[chain_id, np.ndarray], indices into the chain's [L_chain, D]
            embedding for each of the chain's tokens.
        seq_scatter_idxs: dict[chain_id, np.ndarray], the token positions where the gathered
            embeddings go.
    """

    def forward(self, data):
        aa = data["atom_array"]
        is_polymer_atom = filter_amino_acids(aa) | filter_nucleotides(aa)

        polymer_atoms = aa[is_polymer_atom]
        if len(polymer_atoms) == 0:
            data["full_seqs"] = {}
            data["seq_gather_idxs"] = {}
            data["seq_scatter_idxs"] = {}
            return data

        chain_atom_starts, full_seqs = _per_chain_sequences(polymer_atoms)
        chain_atom_stops = np.append(chain_atom_starts[1:], len(polymer_atoms))
        seq_chain_ids = [polymer_atoms.chain_id[s] for s in chain_atom_starts]

        # chain label and within-chain residue index of every polymer atom
        atom_chain_label = np.empty(len(polymer_atoms), dtype="U4")
        atom_within_chain_res = np.full(len(polymer_atoms), -1, dtype=np.int64)

        for start, stop, cid in zip(chain_atom_starts, chain_atom_stops, seq_chain_ids):
            chain_res_starts = get_residue_starts(polymer_atoms[start:stop])
            res_of_atom = (
                np.searchsorted(chain_res_starts, np.arange(stop - start), side="right")
                - 1
            )
            atom_chain_label[start:stop] = cid
            atom_within_chain_res[start:stop] = res_of_atom

        # atom index -> index in polymer_atoms
        polymer_atom_remap = np.full(len(aa), -1, dtype=np.int64)
        polymer_atom_remap[is_polymer_atom] = np.arange(len(polymer_atoms))

        token_first_atom = get_token_starts(aa)  # atom indices
        token_is_polymer = is_polymer_atom[token_first_atom]

        polymer_token_pos = np.where(token_is_polymer)[0]  # positions in the token list (scatter)
        polymer_global_atoms = token_first_atom[token_is_polymer]
        token_poly_idx = polymer_atom_remap[polymer_global_atoms]

        token_chains = atom_chain_label[token_poly_idx]
        token_gather = atom_within_chain_res[token_poly_idx]

        unique_chains = np.unique(token_chains)
        gather_idxs = {}
        scatter_idxs = {}
        for cid in unique_chains:
            chain_mask = token_chains == cid
            # get_residue_starts and to_sequence can disagree on residue count for unusual
            # entries; drop tokens whose index falls outside the chain's sequence.
            n_cols = len(full_seqs[cid])
            valid = chain_mask & (token_gather >= 0) & (token_gather < n_cols)

            gather_idxs[cid] = token_gather[valid]
            scatter_idxs[cid] = polymer_token_pos[valid]

        data["full_seqs"] = full_seqs
        data["seq_gather_idxs"] = gather_idxs
        data["seq_scatter_idxs"] = scatter_idxs
        return data


class SampleAndFilterMSA:
    """Draw up to ``n_msa`` alignment rows per chain.

    For each chain in ``data["per_chain_msa"]``: skip the query row, pick ``n_msa`` rows
    uniformly at random with ``rng`` (a ``numpy.random.Generator``), drop picked rows whose
    ungapped length exceeds ``max_msa_seqlen``, then cap the kept rows to the cumulative
    ``max_tokens`` context budget.
    """

    def __init__(
        self,
        n_msa: int = 8,
        max_tokens: int = 1_000_000,
        max_msa_seqlen: int = 8192,
    ):
        self.n_msa = n_msa
        self.max_tokens = max_tokens
        self.max_msa_seqlen = max_msa_seqlen

    def __call__(self, data: dict, rng: np.random.Generator) -> dict:
        per_chain_msa = data.get("per_chain_msa")
        if not per_chain_msa:
            return data

        for msa_info in per_chain_msa.values():
            if "msa" not in msa_info or msa_info["msa"].shape[0] == 0:
                continue

            full = msa_info["msa"]
            seq_len = full.shape[1]
            # Skip the query row (msa[0]); alignment rows are msa[1:].
            align_view = full[1:]
            n_rows = align_view.shape[0]

            n_pick = min(self.n_msa, n_rows)
            if n_pick == 0:
                msa_info["msa"] = align_view[:0]
                continue
            pick = np.sort(rng.choice(n_rows, n_pick, replace=False))

            candidates = align_view[pick]
            n_gaps = (candidates.view(np.uint8) == ord("-")).sum(axis=-1)
            lengths = seq_len - n_gaps

            keep_mask = lengths <= self.max_msa_seqlen
            candidates = candidates[keep_mask]
            lengths = lengths[keep_mask]

            # Cap by the max_tokens budget; ``seq_len`` is the query's contribution.
            if candidates.shape[0]:
                cumlength = np.cumsum(lengths)
                row_to_take = np.searchsorted(cumlength, self.max_tokens - seq_len)
                candidates = candidates[:row_to_take]

            msa_info["msa"] = candidates

        return data


class BuildMSAContext:
    """Join each chain's sampled rows (in random order, gaps removed) into ``"ROW1,ROW2,...,"``."""

    def __call__(self, data: dict, rng: np.random.Generator) -> dict:
        per_chain_msa = data.get("per_chain_msa", {})
        msa_contexts: dict[str, str] = {}

        for chain_id, msa_info in per_chain_msa.items():
            if "msa" in msa_info and msa_info["msa"].shape[0] > 0:
                msa_contexts[chain_id] = self._build_msa_context(msa_info["msa"], rng=rng)

        data["msa_contexts"] = msa_contexts
        return data

    @staticmethod
    def _build_msa_context(msa_array: np.ndarray, rng: np.random.Generator, sep_token: str = ",") -> str:
        """Gap-free, comma-separated context string from an (n_rows, seq_len) ``|S1`` array, in
        an order drawn with ``rng``. Returns "" if the MSA is empty."""
        n_msa = msa_array.shape[0]
        if n_msa == 0:
            return ""

        if msa_array.dtype != np.dtype("|S1"):
            msa_array = msa_array.astype("|S1")

        sampled = msa_array[np.argsort(rng.standard_normal(n_msa))]

        # Append a separator column to each row, then remove gap characters.
        sep_col = np.full((n_msa, 1), fill_value=sep_token.encode(), dtype="|S1")
        sampled_with_sep = np.concatenate((sampled, sep_col), axis=-1)
        is_not_gap = sampled_with_sep != b"-"
        flat = sampled_with_sep[is_not_gap]
        return bytearray(flat).decode()


class E1MSATokenize:
    """Tokenize ``msa_context + full_sequence`` of every polymer chain for E1.

    Adds to data:
        e1_batch: dict[str, Tensor], the padded token batch (``input_ids``,
            ``within_seq_position_ids``, ``global_position_ids``, ``sequence_ids``).
        e1_chains: list[str], the chain ids in batch order.
        e1_query_mask: list[Tensor], per chain the mask of the query residue positions.

    Chains whose sequence alone exceeds ``max_query_seq_len`` tokens are skipped.
    """

    def __init__(self, max_query_seq_len: int = 8192):
        self.max_query_seq_len = max_query_seq_len
        self._alphabet = None

    def _get_alphabet(self):
        if self._alphabet is None:
            from E1.batch_preparer import E1BatchPreparer

            self._alphabet = E1BatchPreparer(device=torch.device("cpu"))
        return self._alphabet

    def __call__(self, data: dict) -> dict:
        full_seqs = data.get("full_seqs", {})
        msa_contexts = data.get("msa_contexts", {})
        scatter_idxs = data.get("seq_scatter_idxs", {})

        chains = [cid for cid in full_seqs if cid in scatter_idxs]

        if not chains:
            data["e1_batch"] = {}
            data["e1_chains"] = []
            data["e1_query_mask"] = []
            return data

        alphabet = self._get_alphabet()
        all_sequences: list[str] = []
        kept_chains: list[str] = []

        for chain_id in chains:
            full_seq = full_seqs[chain_id]
            msa_context = msa_contexts.get(chain_id, "")

            if len(full_seq) > self.max_query_seq_len:
                continue
            try:
                enc = alphabet.prepare_multiseq(full_seq)
                if len(enc["input_ids"]) > self.max_query_seq_len:
                    continue
            except ValueError as e:
                log.warning(f"E1 cannot take chain {chain_id} ({e}); it gets no E1 features")
                continue

            all_sequences.append(msa_context + full_seq)
            kept_chains.append(chain_id)

        if not all_sequences:
            data["e1_batch"] = {}
            data["e1_chains"] = []
            data["e1_query_mask"] = []
            return data

        input_batch = alphabet.get_batch_kwargs(
            all_sequences, device=torch.device("cpu")
        )

        # Query-residue mask: the last sequence's non-boundary tokens.
        last_seq_selector = (
            input_batch["sequence_ids"]
            == input_batch["sequence_ids"].max(dim=1)[0][:, None]
        )
        boundary_mask = alphabet.get_boundary_token_mask(input_batch["input_ids"])
        query_mask = last_seq_selector & ~boundary_mask

        data["e1_batch"] = {
            "input_ids": input_batch["input_ids"],
            "within_seq_position_ids": input_batch["within_seq_position_ids"],
            "global_position_ids": input_batch["global_position_ids"],
            "sequence_ids": input_batch["sequence_ids"],
        }
        data["e1_chains"] = kept_chains
        data["e1_query_mask"] = [query_mask[b] for b in range(len(all_sequences))]
        return data


# MSA files. At most MAX_MSA_ROWS rows are read per file.
MAX_MSA_ROWS = 10_000
MSA_EXTENSIONS = (".a3m", ".a3m.gz", ".sto", ".sto.gz", ".stockholm")
# Insertions (lowercase) and A2M's insert-column gaps (".") are not alignment columns.
_A3M_INSERTIONS = str.maketrans("", "", string.ascii_lowercase + ".")


def _read_a3m(path, max_rows: int) -> list[str]:
    """Aligned rows of an A3M file (query first) without the insertions. Sequences may span
    several lines; lines before the first header (e.g. comments) are ignored."""
    opener = gzip.open if str(path).endswith(".gz") else open
    rows, current = [], None
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current:
                    rows.append("".join(current))
                    if len(rows) == max_rows:
                        return rows
                current = []
            elif line and current is not None:
                current.append(line.translate(_A3M_INSERTIONS))
    if current:
        rows.append("".join(current))
    return rows


def _read_stockholm(path) -> list[str]:
    """Aligned rows of a Stockholm file in A3M column space (the query's columns)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    seqs: dict[str, list[str]] = {}
    order = []
    with opener(path, "rt") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            name, _, aligned = line.partition(" ")
            if name not in seqs:
                seqs[name] = []
                order.append(name)
            seqs[name].append(aligned.strip())
    rows = ["".join(seqs[n]) for n in order]
    if not rows:
        return []
    keep = [i for i, c in enumerate(rows[0]) if c not in "-."]
    out = []
    for row in rows:
        out.append("".join(row[i] if i < len(row) else "-" for i in keep).replace(".", "-").upper())
    return out


def read_msa_file(path, max_rows: int = MAX_MSA_ROWS) -> np.ndarray:
    """(N, L) array of single-byte residues, query first (insertions removed)."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".a3m", ".a3m.gz")):
        rows = _read_a3m(path, max_rows)
    elif name.endswith((".sto", ".sto.gz", ".stockholm")):
        rows = _read_stockholm(path)[:max_rows]
    else:
        raise ValueError(f"Unsupported MSA file {path} (expected .a3m or .sto, optionally gzipped)")
    if not rows:
        return np.zeros((0, 0), dtype="|S1")
    width = len(rows[0])
    bad = [i for i, row in enumerate(rows) if len(row) != width]
    if bad:
        raise ValueError(f"{path}: {len(bad)} row(s), the first being row {bad[0] + 1}, do not have the query's "
                         f"{width} columns once insertions are removed")
    return np.frombuffer("".join(rows).encode("ascii"), dtype="|S1").reshape(len(rows), width).copy()


def _expand_msa_paths(paths) -> list:
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(f for f in p.iterdir() if f.name.lower().endswith(MSA_EXTENSIONS)))
        else:
            files.append(p)
    return files


def query_coverage(msa: np.ndarray, sequence: str) -> float:
    """Fraction of ``sequence`` matched by the MSA's (gap-free) first row."""
    if msa.shape[0] == 0 or not sequence:
        return 0.0
    query = msa[0].tobytes().decode("ascii", "replace").replace("-", "")
    blocks = difflib.SequenceMatcher(None, sequence, query, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) / len(sequence)


def load_chain_msa(paths, sequence: str, max_rows: int = MAX_MSA_ROWS) -> tuple[np.ndarray, float]:
    """Load (and merge) the MSA files of one protein chain.

    Rows of later files are appended without their query row. Returns the array and the
    coverage of the chain sequence by the MSA's first row.
    """
    arrays = []
    for f in _expand_msa_paths(paths):
        msa = read_msa_file(f, max_rows=max_rows)
        if msa.shape[0] == 0:
            continue
        arrays.append(msa if not arrays else msa[1:])
    if not arrays:
        return np.zeros((0, len(sequence)), dtype="|S1"), 0.0
    widths = {a.shape[1] for a in arrays if a.shape[0]}
    if len(widths) > 1:
        raise ValueError(f"MSA files for one chain have different numbers of columns: {sorted(widths)}")
    msa = np.concatenate([a for a in arrays if a.shape[0]], axis=0)[:max_rows]
    return msa, query_coverage(msa, sequence)


def sample_msa_inputs(
    base: dict,
    chain_msas: dict,
    rng: np.random.Generator,
    n_msa: int = 8,
    max_msa_seqlen: int = 8192,
    max_context_tokens: int = 1_000_000,
    e1_max_query_len: int = 8192,
    tokenizer: "E1MSATokenize | None" = None,
) -> dict:
    """Per-sample PLM inputs: draw MSA rows for every chain copy and tokenize for E1.

    ``chain_msas`` maps chain id -> (N, L) array (query first); chains without an entry run in
    single-sequence mode. ``rng`` (a ``numpy.random.Generator``) draws the rows and their order.
    """
    data = {
        "per_chain_msa": {cid: {"msa": chain_msas[cid]} for cid in sorted(chain_msas)},
        "full_seqs": base["full_seqs"],
        "seq_scatter_idxs": base["seq_scatter_idxs"],
    }
    SampleAndFilterMSA(n_msa=n_msa, max_tokens=max_context_tokens, max_msa_seqlen=max_msa_seqlen)(data, rng=rng)
    BuildMSAContext()(data, rng=rng)
    (tokenizer or E1MSATokenize(max_query_seq_len=e1_max_query_len))(data)
    return {k: data[k] for k in ("msa_contexts", "e1_batch", "e1_chains", "e1_query_mask")}
