#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""End-to-end prediction: queries -> features -> samples -> mmCIF files.

Output layout (OpenFold3-like, one structure per seed)::

    <out>/<query>/inference_query.json                    resolved query, MSA sources, seeds, warnings
    <out>/<query>/seed_<s>/<query>_seed_<s>_sample_0.cif
    <out>/run_metadata.json                               versions, weights, sampler, timings
    <out>/msas/colabfold_<hash>.a3m                       MSAs from the server (msa_mode "server"),
                                                          shared by the queries and reused by reruns

With a confidence model, the B-factors hold the per-atom pLDDT and there are also::

    <out>/<query>/seed_<s>/<query>_seed_<s>_confidences.json    scores of the structure
    <out>/<query>/seed_<s>/<query>_seed_<s>_pae.npz             expected pAE and pDE (write_pae)
    <out>/<query>/ranking_scores.csv                            samples ranked by ranking_score
"""

import copy
import csv
import itertools
import json
import logging
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from simplefold2 import __version__
from simplefold2.data.build import build_structure
from simplefold2.data.featurize import featurize, model_inputs
from simplefold2.data.msa import E1MSATokenize, load_chain_msa, sample_msa_inputs
from simplefold2.data.query import Query, QueryError, load_queries, validate
from simplefold2.io.cif import write_structure
from simplefold2.model.plm.e1 import E1MSAEmbedder
from simplefold2.model.plm.esmc import ESMCEmbedder
from simplefold2.model.plm.fused import FusedEmbedder
from simplefold2.model.registry import weights_summary
from simplefold2.model.sf2 import float32_matmul_precision

log = logging.getLogger(__name__)

DEFAULT_NUM_SAMPLES = 5
DEFAULT_FIRST_SEED = 42
MSA_MODES = ("auto", "provided", "single", "server")
MIN_MSA_COVERAGE = 0.5
_GIB = 2**30
# Activations of the confidence model in GiB: per 1k tokens and per (1k tokens)^2 (A100, 0.3k-5.2k tokens)
CONFIDENCE_ACT_LINEAR = 2.5
CONFIDENCE_ACT_QUADRATIC = 1.4
# With --offload-plm, a module that is not needed in a phase stays on the GPU if the estimated peak
# is within this fraction of the GPU memory
SHARED_GPU_FRACTION = 0.9


def _module_gib(module) -> float:
    tensors = itertools.chain(module.parameters(), module.buffers())
    return sum(t.numel() * t.element_size() for t in tensors) / _GIB


def _cached_plm_gib(model, n_tokens: int) -> float:
    """The PLM hidden states of every layer, which stay on the GPU while sampling and scoring."""
    from simplefold2.model.plm.dims import PLM_DIMS, parse_protein_lm

    dims = [PLM_DIMS[name] for name in parse_protein_lm(model.config["plm"]["protein_lm"])]
    return n_tokens * sum(d["esm_s_dim"] * d["esm_num_layers"] for d in dims) * 4 / _GIB


def _activations_gib(model, n_tokens: int) -> tuple[float, float]:
    """Activations of the PLM phase and of the denoiser phase (with the PLM states it keeps),
    measured on an A100 with SimpleFold2-3B."""
    k = n_tokens / 1000
    # ESMC dominates the PLM phase: ~3.2 GiB per 1k tokens up to 1k, ~1.7 beyond; E1 ~1 with MSAs.
    plm_act = max(3.2 * min(k, 1.024) + 1.7 * max(k - 1.024, 0.0), 1.0 * k)
    trunk_act = _cached_plm_gib(model, n_tokens) + 0.8 * k + 0.1 * k * k
    return plm_act, trunk_act


def estimate_gpu_memory_gib(model, n_tokens: int, offload_plm: bool = False, confidence_model=None) -> float:
    """Peak GPU memory of sampling one query: the weights plus the activations. Without
    ``offload_plm``, a confidence model stays on the GPU and its weights count too."""
    plm_act, trunk_act = _activations_gib(model, n_tokens)
    w_plm, w_trunk = _module_gib(model.embedder), _module_gib(model.arch)
    if offload_plm:
        peak = max(w_plm + plm_act, w_trunk + trunk_act)
    else:
        w_conf = _module_gib(confidence_model) if confidence_model is not None else 0.0
        peak = w_plm + w_trunk + w_conf + max(plm_act, trunk_act)
    return peak + 1.0  # CUDA context and allocator slack


def estimate_confidence_memory_gib(model, confidence_model, n_tokens: int, offload_plm: bool = False) -> float:
    """Peak GPU memory of scoring one structure with the confidence model (measured on an A100):
    its weights, the PLM states, and activations dominated by the head's pair track, which grows
    with the square of the number of tokens. Without ``offload_plm`` the structure model and the
    PLMs stay on the GPU."""
    k = n_tokens / 1000
    act = CONFIDENCE_ACT_LINEAR * k + CONFIDENCE_ACT_QUADRATIC * k * k
    peak = _module_gib(confidence_model) + _cached_plm_gib(model, n_tokens) + act
    if not offload_plm:
        peak += _module_gib(model.embedder) + _module_gib(model.arch)
    return peak + 1.0


def resolve_seeds(cli_seeds, query_seeds, num_samples) -> list[int]:
    """Seeds for one query: ``--seeds`` > the query's ``seeds`` > 42, 43, ... (``num_samples``)."""
    if cli_seeds:
        seeds = list(cli_seeds)
    elif query_seeds:
        seeds = list(query_seeds)
    else:
        seeds = list(range(DEFAULT_FIRST_SEED, DEFAULT_FIRST_SEED + (num_samples or DEFAULT_NUM_SAMPLES)))
    if num_samples is not None and (cli_seeds or query_seeds) and num_samples != len(seeds):
        log.warning(f"{len(seeds)} seeds given; --num-samples {num_samples} is ignored")
    if len(set(seeds)) != len(seeds):
        raise QueryError(f"Seeds must be unique: {seeds}")
    return seeds


def resolve_msas(query: Query, msa_mode: str, work_dir: Path, force: bool = False, msa_cache_dir=None):
    """Per protein chain copy: the MSA array to sample rows from, and a record of its source. MSAs
    from the server are cached in ``msa_cache_dir`` (default ``work_dir/msas``)."""
    if msa_mode not in MSA_MODES:
        raise ValueError(f"msa_mode must be one of {MSA_MODES}")
    chain_msas, sources = {}, {}
    server_chains = []
    for chain in query.chains:
        if chain.molecule_type != "protein":
            continue
        use = query.use_msas and chain.use_msas is not False and msa_mode != "single"
        for cid in chain.chain_ids:
            if not use:
                sources[cid] = {"source": "none"}
                if chain.msa_paths and msa_mode == "single":
                    query.warn(f"chain {cid}: provided MSA ignored (--msa-mode single)")
                continue
            if chain.msa_paths:
                msa, cov = _load_msa(query, cid, chain.msa_paths, chain.sequence)
                sources[cid] = {"source": "file", "paths": chain.msa_paths, "rows": int(msa.shape[0]),
                                "query_coverage": round(cov, 3)}
                if msa.shape[0] == 0:
                    if msa_mode == "provided":
                        raise QueryError(f"{query.name}: the MSA file(s) of chain {cid} contain no sequences")
                    query.warn(f"chain {cid}: MSA file(s) contain no sequences; single-sequence mode")
                    continue
                if cov < MIN_MSA_COVERAGE and not force:
                    raise QueryError(
                        f"{query.name}: the first MSA row matches only {cov:.0%} of chain {cid}; "
                        "this looks like the wrong file (use --force to run anyway)"
                    )
                if cov < 1.0:
                    query.warn(f"chain {cid}: the first MSA row matches {cov:.1%} of the chain sequence")
                chain_msas[cid] = msa
            elif msa_mode == "server":
                server_chains.append((cid, chain.sequence))
            elif msa_mode == "provided":
                raise QueryError(f"{query.name}: chain {cid} has no MSA (--msa-mode provided)")
            else:
                sources[cid] = {"source": "none"}
                query.warn(f"chain {cid}: no MSA given; single-sequence mode")
    if server_chains:
        from simplefold2.data.msa_server import fetch_msas

        paths = fetch_msas([s for _, s in server_chains], Path(msa_cache_dir or work_dir / "msas"))
        for (cid, seq), path in zip(server_chains, paths):
            msa, cov = _load_msa(query, cid, [path], seq)
            sources[cid] = {"source": "colabfold_server", "paths": [str(path)], "rows": int(msa.shape[0]),
                            "query_coverage": round(cov, 3)}
            if msa.shape[0]:
                chain_msas[cid] = msa
            else:
                query.warn(f"chain {cid}: the MSA server returned no sequences; single-sequence mode")
    return chain_msas, sources


def _load_msa(query: Query, cid: str, paths, sequence: str):
    try:
        return load_chain_msa(paths, sequence)
    except ValueError as e:  # malformed file (includes encoding errors)
        raise QueryError(f"{query.name}: cannot read the MSA of chain {cid}: {e}") from None


def _sub_index(embedder, cls):
    subs = embedder.embedders if isinstance(embedder, FusedEmbedder) else [embedder]
    for i, sub in enumerate(subs):
        if isinstance(sub, cls):
            return i, sub
    return None, None


class Predictor:
    """Runs queries through a loaded ``SF2Model`` and, given a ``ConfidenceScorer``, scores every
    structure with it. ``write_pae`` also writes the expected pAE and pDE."""

    def __init__(self, model, offload_plm: bool = False, confidence_model=None, write_pae: bool = False):
        self.model = model
        self.backend = getattr(model, "backend", "torch")
        self.offload_plm = offload_plm
        self.device = model.device
        self.confidence_model = confidence_model
        self.write_pae = write_pae
        if confidence_model is not None:
            confidence_model.attach(model)
            confidence_model.to("cpu" if offload_plm else self.device)
        self.e1_idx, self.e1 = _sub_index(model.embedder, E1MSAEmbedder)
        self.esmc_idx, self.esmc = _sub_index(model.embedder, ESMCEmbedder)
        data_cfg = model.config["data"]
        self.n_msa = int(data_cfg["n_msa"])
        self.max_msa_seqlen = int(data_cfg["max_msa_seqlen"])
        self.max_context_tokens = int(data_cfg["max_msa_context_tokens"])
        self.tokenizer = E1MSATokenize(max_query_seq_len=int(data_cfg["e1_max_query_len"]))

    def _place(self, phase: str, n_tokens: int):
        """With ``offload_plm``, put the module of a phase on the GPU ("plm": the PLMs, "trunk": the
        denoiser, "confidence": the confidence model) and the others on the CPU, except that the
        confidence model stays on the GPU in the other phases, and the denoiser in the confidence
        phase, when the memory estimate leaves room for it (saving the moves). MLX: the module of
        the phase is loaded and the others are freed."""
        if not self.offload_plm:
            return
        if self.backend == "mlx":
            if self.confidence_model is not None:
                self.confidence_model.place(phase)  # first, so that the PLMs are not reloaded next to it
            self.model.place(phase)
            return
        active = {"plm": self.model.embedder, "trunk": self.model.arch, "confidence": self.confidence_model}[phase]
        shared = self._shared_module(phase, n_tokens)
        for module in (self.model.embedder, self.model.arch, self.confidence_model):
            if module is not None and module is not active and module is not shared:
                module.to("cpu")
        active.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _shared_module(self, phase: str, n_tokens: int):
        """The module allowed to stay on the GPU next to the one of ``phase`` (see ``_place``)."""
        if self.confidence_model is None or self.device.type != "cuda":
            return None
        budget = SHARED_GPU_FRACTION * torch.cuda.get_device_properties(self.device).total_memory / _GIB
        plm_act, trunk_act = _activations_gib(self.model, n_tokens)
        w_conf = _module_gib(self.confidence_model)
        if phase == "plm":
            need, module = _module_gib(self.model.embedder) + plm_act + w_conf + 1.0, self.confidence_model
        elif phase == "trunk":
            need, module = _module_gib(self.model.arch) + trunk_act + w_conf + 1.0, self.confidence_model
        else:
            need = estimate_confidence_memory_gib(self.model, self.confidence_model, n_tokens, offload_plm=True)
            need, module = need + _module_gib(self.model.arch), self.model.arch
        return module if need <= budget else None

    @torch.no_grad()
    def _plm(self, embedder, batch):
        with float32_matmul_precision(self.model.matmul_precision), torch.autocast(device_type="cuda", dtype=torch.float32):
            return embedder.get_dit_embedding_raw(dict(batch))

    def sample_query(self, base: dict, chain_msas: dict, seeds: list[int], timings: dict,
                     keep: dict | None = None) -> dict:
        """Coordinates (N_atoms, 3) in Angstrom for every seed. ``keep`` receives the PLM features
        and MSA inputs, for the confidence model."""
        n_tokens = int(base["restype"].shape[0])
        self._place("plm", n_tokens)
        t = time.time()
        esmc_raw = self._plm(self.esmc, base) if self.esmc is not None else None
        timings["esmc_s"] = round(time.time() - t, 2)

        msa_inputs = {s: sample_msa_inputs(base, chain_msas, np.random.default_rng(s), n_msa=self.n_msa,
                                           max_msa_seqlen=self.max_msa_seqlen,
                                           max_context_tokens=self.max_context_tokens,
                                           tokenizer=self.tokenizer)
                      for s in seeds}
        e1_raw = {}
        if self.offload_plm and self.e1 is not None:
            t = time.time()
            for s in seeds:
                e1_raw[s] = self._plm(self.e1, {**base, **msa_inputs[s]}).cpu()
            timings["e1_s"] = round(time.time() - t, 2)
            esmc_raw = esmc_raw.cpu() if esmc_raw is not None else None
            self._place("trunk", n_tokens)

        coords = {}
        for s in seeds:
            cached = {}
            if esmc_raw is not None:
                cached[self.esmc_idx] = esmc_raw.to(self.device)
            if s in e1_raw:
                cached[self.e1_idx] = e1_raw[s].to(self.device)
            feats = {k: (v.clone() if torch.is_tensor(v) else copy.copy(v)) for k, v in base.items()}
            feats.update(msa_inputs[s])
            generator = torch.Generator(device=self.device).manual_seed(int(s))
            t = time.time()
            coords[s] = self.model.sample(feats, generator=generator, cached_plm=cached).float().cpu().numpy()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            timings.setdefault("sample_s", {})[str(s)] = round(time.time() - t, 2)
        if keep is not None:
            keep.update(esmc=esmc_raw, e1=e1_raw, msa_inputs=msa_inputs)
        return coords

    def score_query(self, query: Query, data: dict, base: dict, seeds: list[int], coords: dict, keep: dict,
                    timings: dict) -> dict:
        """Confidence of every sample (see ``ConfidenceScorer.score``). Returns {} with a warning
        if the confidence model does not fit in GPU memory or fails: the structures are written
        either way."""
        n_tokens = int(base["restype"].shape[0])
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory / _GIB
            need = estimate_confidence_memory_gib(self.model, self.confidence_model, n_tokens, self.offload_plm)
            if need > 0.95 * total:
                hint = "" if self.offload_plm else " (--offload-plm leaves more room for it)"
                query.warn(f"confidence skipped: {n_tokens} tokens need about {need:.0f} GiB of GPU memory for the "
                           f"confidence model and the GPU has {total:.0f} GiB{hint}")
                return {}
        elif self.backend == "mlx":
            total = self.model.memory_gib()
            need = self.confidence_model.estimate_memory_gib(n_tokens) + _cached_plm_gib(self.model, n_tokens)
            if not self.offload_plm:
                need += self.model.weights_gib()
            if need > 0.95 * total:
                hint = "" if self.offload_plm else " (--offload-plm leaves more room for it)"
                query.warn(f"confidence skipped: {n_tokens} tokens need about {need:.0f} GiB of memory for the "
                           f"confidence model and the GPU of this Mac can use {total:.0f} GiB{hint}")
                return {}
        t = time.time()
        out = {}
        try:
            self._place("confidence", n_tokens)
            ctx = self.confidence_model.prepare(data, base)
            for s in seeds:
                cached = {}
                if keep["esmc"] is not None:
                    cached[self.esmc_idx] = keep["esmc"].to(self.device)
                if self.e1 is not None:
                    e1 = keep["e1"].get(s)
                    if e1 is None:  # without --offload-plm, E1 ran inside the sampler
                        e1 = self._plm(self.e1, {**base, **keep["msa_inputs"][s]})
                    cached[self.e1_idx] = e1.to(self.device)
                feats = {k: (v.clone() if torch.is_tensor(v) else copy.copy(v))
                         for k, v in {**base, **keep["msa_inputs"][s]}.items()}
                out[s] = self.confidence_model.score(ctx, feats, cached, coords[s], dense=self.write_pae)
        except torch.cuda.OutOfMemoryError:
            query.warn("confidence skipped: out of GPU memory" + ("" if self.offload_plm else " (try --offload-plm)"))
            out = {}
            torch.cuda.empty_cache()
        except MemoryError as e:  # MLX
            query.warn(f"confidence skipped: {e}" + ("" if self.offload_plm else " (try --offload-plm)"))
            out = {}
        except Exception as e:
            log.exception(f"[{query.name}] confidence failed")
            query.warn(f"confidence skipped: {type(e).__name__}: {e}")
            out = {}
        timings["confidence_s"] = round(time.time() - t, 2)
        return out

    def run(self, queries, out_dir, num_samples=None, seeds=None, msa_mode="auto", force=False,
            overwrite=False, smiles_to_ccd=True) -> dict:
        """Predict every query. A query that fails is logged and recorded with an ``error``; the
        others still run. Queries that already have predictions are skipped unless ``overwrite``."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(queries, (str, Path)):
            queries = load_queries(queries)
        results = {}
        metadata = self._run_metadata(msa_mode)
        metadata["queries"] = results
        for query in queries:
            qdir = out_dir / query.name
            if qdir.exists() and any(qdir.glob("seed_*/*.cif")) and not overwrite:
                log.warning(f"[{query.name}] {qdir} already has predictions; skipped (use --overwrite to replace them)")
                results[query.name] = {"skipped": "existing predictions"}
                continue
            try:
                results[query.name] = self.run_query(query, qdir, num_samples, seeds, msa_mode, force, smiles_to_ccd,
                                                     msa_cache_dir=out_dir / "msas")
            except QueryError as e:
                log.error(f"[{query.name}] {e}")
                results[query.name] = {"error": str(e), "warnings": query.warnings}
            except torch.cuda.OutOfMemoryError:
                msg = ("out of GPU memory; try --offload-plm, fewer or shorter chains, or a GPU with more memory")
                log.error(f"[{query.name}] {msg}")
                results[query.name] = {"error": msg, "warnings": query.warnings}
                torch.cuda.empty_cache()
            except MemoryError as e:  # MLX
                log.error(f"[{query.name}] {e}")
                results[query.name] = {"error": str(e), "warnings": query.warnings}
            except Exception as e:
                log.exception(f"[{query.name}] failed")
                results[query.name] = {"error": f"{type(e).__name__}: {e}", "warnings": query.warnings}
            if self.device.type == "cuda":
                metadata["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated(self.device) / _GIB, 2)
            elif self.backend == "mlx":
                metadata["peak_mlx_memory_gib"] = round(self.model.peak_memory_gib(), 2)
            (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return results

    def run_query(self, query: Query, qdir: Path, num_samples=None, seeds=None, msa_mode="auto", force=False,
                  smiles_to_ccd=True, msa_cache_dir=None) -> dict:
        t0 = time.time()
        validate(query)
        query_seeds = resolve_seeds(seeds, query.seeds, num_samples)
        built = build_structure(query, smiles_to_ccd=smiles_to_ccd)
        data = featurize({"atom_array": built["atom_array"], "extra_info": built["extra_info"]})
        base = model_inputs(data)
        qdir.mkdir(parents=True, exist_ok=True)
        chain_msas, msa_sources = resolve_msas(query, msa_mode, qdir, force=force, msa_cache_dir=msa_cache_dir)
        n_tokens = int(base["restype"].shape[0])
        n_atoms = int(base["ref_pos"].shape[0])
        self._check_lengths(query, base)
        self._check_memory(query, n_tokens)
        timings = {"featurize_s": round(time.time() - t0, 2)}

        keep = {} if self.confidence_model is not None else None
        coords = self.sample_query(base, chain_msas, query_seeds, timings, keep=keep)
        confidence = {}
        if keep is not None:
            confidence = self.score_query(query, data, base, query_seeds, coords, keep, timings)
            del keep
        paths = {}
        for s in query_seeds:
            path = qdir / f"seed_{s}" / f"{query.name}_seed_{s}_sample_0.cif"
            path.parent.mkdir(parents=True, exist_ok=True)
            conf = confidence.get(s)
            write_structure(data["atom_array"], coords[s], str(path), entry_id=f"{query.name}_seed_{s}",
                            b_factors=None if conf is None else conf["plddt"])
            if conf is not None:
                self._write_confidence(path.parent / f"{query.name}_seed_{s}", conf)
            paths[s] = str(path)
        ranking = _write_ranking(qdir, confidence, paths) if confidence else None
        timings["total_s"] = round(time.time() - t0, 2)

        resolved = {
            "queries": {query.name: query.to_json()},
            "seeds": query_seeds,
            "msa": {"mode": msa_mode, "n_msa": self.n_msa, "chains": msa_sources},
            "smiles_ligands": {smi: (v[1] if v[0] == "ccd" else {"residue_name": v[1]})
                               for smi, v in built["smiles_plan"].items()},
            "tokens": n_tokens,
            "atoms": n_atoms,
            "warnings": query.warnings,
        }
        if ranking is not None:
            resolved["ranking"] = ranking
        (qdir / "inference_query.json").write_text(json.dumps(resolved, indent=2) + "\n")
        log.info(f"[{query.name}] {len(paths)} structure(s), {n_tokens} tokens, {timings['total_s']} s")
        result = {"structures": list(paths.values()), "seeds": query_seeds, "tokens": n_tokens, "atoms": n_atoms,
                  "timings": timings, "warnings": query.warnings}
        if ranking is not None:
            result["ranking"] = ranking
        return result

    def _write_confidence(self, prefix: Path, conf: dict):
        """``<prefix>_confidences.json`` and, with ``write_pae``, ``<prefix>_pae.npz``."""
        Path(f"{prefix}_confidences.json").write_text(json.dumps(conf["summary"], indent=2) + "\n")
        if self.write_pae:
            np.savez_compressed(f"{prefix}_pae.npz", pae=conf["pae"].astype(np.float32),
                                pde=conf["pde"].astype(np.float32), token_chain_ids=conf["token_chain_ids"],
                                token_res_ids=conf["token_res_ids"])

    def _check_lengths(self, query: Query, base: dict):
        from simplefold2.model.plm.base import DEFAULT_MAX_FULL_SEQ_LEN

        protein = {cid for c in query.chains if c.molecule_type == "protein" for cid in c.chain_ids}
        e1_limit = int(self.model.config["data"]["e1_max_query_len"])
        for cid, seq in base["full_seqs"].items():
            if len(seq) > e1_limit:
                query.warn(f"chain {cid} ({len(seq)} residues) exceeds E1's limit; it gets no E1 features")
            elif cid in protein and len(seq) > DEFAULT_MAX_FULL_SEQ_LEN:
                query.warn(f"chain {cid} ({len(seq)} residues) is longer than ESMC's "
                           f"{DEFAULT_MAX_FULL_SEQ_LEN}-residue context")

    def _check_memory(self, query: Query, n_tokens: int):
        if self.backend == "mlx":
            total = self.model.memory_gib()
            need = self.model.estimate_memory_gib(n_tokens, self.offload_plm)
            if self.confidence_model is not None and not self.offload_plm:
                need += self.confidence_model.weights_gib()  # stays loaded while sampling
            if need > 0.95 * total:
                hint = ""
                if not self.offload_plm:
                    hint = f"; about {self.model.estimate_memory_gib(n_tokens, True):.0f} GiB with --offload-plm"
                query.warn(f"{n_tokens} tokens need about {need:.0f} GiB of memory and the GPU of this Mac can use "
                           f"{total:.0f} GiB{hint}")
            return
        if self.device.type != "cuda":
            return
        total = torch.cuda.get_device_properties(self.device).total_memory / _GIB
        need = estimate_gpu_memory_gib(self.model, n_tokens, self.offload_plm, self.confidence_model)
        if need > 0.95 * total:
            hint = ""
            if not self.offload_plm:
                hint = f"; about {estimate_gpu_memory_gib(self.model, n_tokens, True):.0f} GiB with --offload-plm"
            query.warn(f"{n_tokens} tokens need about {need:.0f} GiB of GPU memory and the GPU has {total:.0f} GiB{hint}")

    def _run_metadata(self, msa_mode: str) -> dict:
        import biotite

        from simplefold2.model.plm.e1 import E1_HUB_KERNEL_ENV

        cfg = self.model.config
        return {
            "simplefold2_version": __version__,
            "model_name": cfg.get("model_name"),
            "weights": weights_summary(getattr(self.model, "weights_info", None)),
            "backend": self.backend,
            "sampler": cfg["sampler"],
            "confidence_model": None if self.confidence_model is None else {
                "model_name": self.confidence_model.config.get("model_name"),
                "weights": weights_summary(self.confidence_model.weights_info),
            },
            "msa_mode": msa_mode,
            "offload_plm": self.offload_plm,
            "bf16_weights": bool(getattr(self.model, "bf16_weights", False)),
            "matmul_precision": self.model.matmul_precision if self.backend == "torch" else None,
            # private attribute of esm's ESMC (esm 3.2.3)
            "esmc_flash_attn": bool(getattr(getattr(self.esmc, "model", None), "_use_flash_attn", False)),
            "e1_hub_kernel": self.backend == "torch" and os.environ.get(E1_HUB_KERNEL_ENV) == "1",
            # atomworks reads CCD components from CCD_MIRROR_PATH if set, else from biotite's bundled CCD
            "ccd": os.environ.get("CCD_MIRROR_PATH") or f"biotite {biotite.__version__}",
            "device": str(self.device),
            "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else getattr(
                self.model, "gpu_name", None),
            "python": platform.python_version(),
            "versions": _package_versions(),
        }


def _write_ranking(qdir: Path, confidence: dict, paths: dict) -> list[int]:
    """``ranking_scores.csv``: the scored samples by decreasing ranking score (ties keep the seed
    order). Returns the ranked seeds."""
    def key(s):
        score = confidence[s]["summary"]["ranking_score"]
        return -score if score is not None else float("inf")

    order = sorted(confidence, key=key)
    fmt = lambda v: "" if v is None else f"{v:.4f}"  # noqa: E731
    with open(qdir / "ranking_scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "seed", "ranking_score", "ptm", "iptm", "avg_plddt", "has_clash", "structure"])
        for rank, s in enumerate(order, 1):
            c = confidence[s]["summary"]
            writer.writerow([rank, s, fmt(c["ranking_score"]), fmt(c["ptm"]), fmt(c["iptm"]), fmt(c["avg_plddt"]),
                             int(c["has_clash"]), str(Path(paths[s]).relative_to(qdir))])
    return order


def _package_versions() -> dict:
    """Installed versions; packages installed from git also get the commit (e.g. E1)."""
    from importlib.metadata import PackageNotFoundError, distribution

    out = {}
    for name in ("simplefold2", "torch", "numpy", "atomworks", "biotite", "rdkit", "esm", "E1", "transformers",
                 "flash-attn", "mlx"):
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue
        out[name] = dist.version
        direct_url = dist.read_text("direct_url.json")
        if direct_url:
            commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
            if commit:
                out[name] += f"@{commit}"
    return out
