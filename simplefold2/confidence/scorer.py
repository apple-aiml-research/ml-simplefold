#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""SimpleFold2-Confidence: confidence scores for predicted structures.

The confidence model is separate from the structure models. It is the trunk of SimpleFold2-3B,
with its training weights rather than their moving average, together with a confidence head
trained on that trunk's own samples. For every predicted structure it runs the trunk once at
t = 1 on the prediction (no self-conditioning), then the head on the trunk's latents and the
predicted coordinates. It reuses the structure model's language-model features, which are
computed with the same settings.
"""

import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from simplefold2.confidence import metrics
from simplefold2.confidence.rasa import compute_disorder
from simplefold2.model.build import build_architecture, instantiate, load_config
from simplefold2.model.sf2 import CONFIG_NAME, float32_matmul_precision, load_weights, resolve_model_dir
from simplefold2.processor import ProteinEmbeddingProcessor

log = logging.getLogger(__name__)

CONFIDENCE_WEIGHTS_NAME = "confidence.safetensors"
DEFAULT_CONFIDENCE_MODEL = "simplefold2_confidence"
FRAME_ANGLE_THRESHOLD = 25.0


def _position_in_token(atom_to_token_map: torch.Tensor) -> torch.Tensor:
    """Index of every atom within its token (atoms of a token are contiguous)."""
    a2t = atom_to_token_map.cpu().numpy()
    out = np.zeros_like(a2t)
    starts = np.r_[0, np.flatnonzero(np.diff(a2t)) + 1]
    for s, e in zip(starts, np.r_[starts[1:], len(a2t)]):
        out[s:e] = np.arange(e - s)
    return torch.from_numpy(out).long()


def resolve_confidence_model(model: str, revision: str | None = None, cache_dir=None) -> tuple[Path, dict]:
    """The directory and the config of a confidence model (see ``ConfidenceScorer.from_pretrained``)."""
    model_dir = resolve_model_dir(model, revision=revision, cache_dir=cache_dir)
    config = load_config(model_dir / CONFIG_NAME)
    if "confidence" not in config:
        raise ValueError(f"{model_dir} is not a SimpleFold2 confidence model (no `confidence` entry in its config)")
    if not (model_dir / CONFIDENCE_WEIGHTS_NAME).exists():
        raise FileNotFoundError(f"No {CONFIDENCE_WEIGHTS_NAME} in {model_dir}")
    return model_dir, config


def _scalar(value: torch.Tensor) -> float | None:
    value = float(value.reshape(-1)[0])
    return None if math.isnan(value) else value


class ConfidenceScorer(nn.Module):
    """Scores predicted structures with the SimpleFold2-Confidence model.

    Usage: ``scorer = ConfidenceScorer.from_pretrained(...)``, ``scorer.attach(model)`` with the
    structure model whose language-model features it reuses, then per query
    ``ctx = scorer.prepare(data, base)`` and per sample ``scorer.score(ctx, feats, cached_plm,
    coords)``. ``Predictor`` does all of this when it is given a scorer.
    """

    def __init__(self, config: dict, arch: nn.Module, head: nn.Module, matmul_precision: str = "medium"):
        super().__init__()
        self.config = config
        self.arch = arch.eval()
        self.head = head.eval()
        self.matmul_precision = matmul_precision
        # keeps the compiled attention of E1 and of the structure model as without confidence
        for trunk in (arch.atom_encoder, arch.atom_decoder):
            trunk.separate_flex_cache = True
        self.weights_info = None
        self.processor = None

    @classmethod
    def from_pretrained(cls, model: str = DEFAULT_CONFIDENCE_MODEL, device="cpu", revision: str | None = None,
                        cache_dir=None, matmul_precision: str = "medium") -> "ConfidenceScorer":
        """Load the confidence model: a released name (``simplefold2_confidence``, downloaded and
        checksummed on first use) or a directory with ``config.yaml``, the trunk weights and
        ``confidence.safetensors``."""
        from safetensors.torch import load_file

        model_dir, config = resolve_confidence_model(model, revision=revision, cache_dir=cache_dir)
        with torch.device("meta"):
            arch = build_architecture(config)
            head = instantiate(config["confidence"]["head"])
        arch.load_state_dict(load_weights(model_dir), strict=True, assign=True)
        head.load_state_dict(load_file(str(model_dir / CONFIDENCE_WEIGHTS_NAME)), strict=True, assign=True)
        scorer = cls(config, arch, head, matmul_precision=matmul_precision)
        leftover = [n for n, t in list(scorer.named_parameters()) + list(scorer.named_buffers()) if t.is_meta]
        if leftover:
            raise RuntimeError(f"Tensors not initialised from the checkpoint: {leftover[:5]}")
        scorer.requires_grad_(False)
        scorer.to(device)
        meta = model_dir / "export_metadata.json"
        scorer.weights_info = json.loads(meta.read_text()) if meta.exists() else None
        return scorer

    def attach(self, model):
        """Use the language models of the structure model ``model`` (an ``SF2Model``). The settings
        that shape their features must be the same."""
        for key in ("plm", "data"):
            if self.config[key] != model.config[key]:
                raise ValueError(f"The confidence model's `{key}` settings differ from those of "
                                 f"{model.config.get('model_name')}; it cannot reuse its features")
        self.processor = ProteinEmbeddingProcessor(device=model.device, embedder=model.embedder,
                                                   **self.config["processor"])

    def set_atom_attention(self, impl: str):
        """Local attention kernel of the trunk's atom encoder and decoder ("flex" or "sdpa")."""
        if impl not in ("flex", "sdpa"):
            raise ValueError(impl)
        for trunk in (self.arch.atom_encoder, self.arch.atom_decoder):
            trunk.local_attn_impl = impl

    def prepare(self, data: dict, base: dict) -> dict:
        """Per-query inputs, shared by all samples: frames, token and atom maps, chain labels.
        ``data`` is the featurized input and ``base`` its model inputs."""
        from atomworks.ml.transforms.atom_frames import AddPolymerFrameIndices

        device = self.processor.device
        atom_array = data["atom_array"]
        flags = {k: base[k].numpy().astype(bool) for k in ("is_protein", "is_rna", "is_dna")}
        frame_idx = AddPolymerFrameIndices().forward({"atom_array": atom_array, "feats": flags})[
            "pae_frame_idx_token_lvl_from_atom_lvl"]
        a2t = base["atom_to_token_map"].long().to(device)
        asym = base["asym_id"].to(device)
        is_polymer = (base["is_protein"].bool() | base["is_dna"].bool() | base["is_rna"].bool()).to(device)
        _, has_frame = metrics.build_ref_conformer_frames(
            base["ref_pos"].to(device), base["ref_space_uid"].to(device), frame_idx.to(device), a2t, asym,
            ref_mask=base["ref_mask"].to(device), angle_threshold=FRAME_ANGLE_THRESHOLD)
        token_to_rep_atom = F.one_hot(base["token_rep_atom_idxs"].long(), num_classes=a2t.shape[0]).float()
        atom_asym = asym[a2t]
        chain_ids = np.asarray(atom_array.chain_id)
        atom_asym_np = atom_asym.cpu().numpy()
        labels = {int(a): str(chain_ids[np.argmax(atom_asym_np == a)]) for a in np.unique(atom_asym_np)}
        rep = base["token_rep_atom_idxs"].long().numpy()
        return {
            "atom_array": atom_array,
            "a2t": a2t,
            "asym": asym,
            "is_ligand": base["is_ligand"].bool().to(device),
            "atom_asym": atom_asym,
            "atom_is_polymer": is_polymer[a2t],
            "has_frame": has_frame,
            "token_to_rep_atom": token_to_rep_atom.to(device)[None],
            "atom_to_tokatom_idx": _position_in_token(base["atom_to_token_map"]).to(device),
            "chain_labels": labels,
            "token_chain_ids": chain_ids[rep],
            "token_res_ids": np.asarray(atom_array.res_id)[rep],
        }

    def confidence_logits(self, ctx: dict, feats: dict, cached_plm: dict, x: torch.Tensor) -> dict:
        """The trunk at t = 1 on the centred coordinates ``x`` (N, 3), then the head: the outputs
        of ``ConfidenceHead.forward`` (arguments as for ``score``)."""
        device = self.processor.device
        batch = self.processor.preprocess_inference(feats, cached_plm=cached_plm)
        out = self.arch((x / self.processor.scale)[None], torch.ones(1, device=device), batch)
        head_feats = {
            "token_to_rep_atom": ctx["token_to_rep_atom"],
            "atom_to_tokatom_idx": ctx["atom_to_tokatom_idx"],
            "atom_to_token_map": ctx["a2t"],
            **{k: batch[k] for k in ("residue_index", "entity_id", "asym_id", "sym_id")},
        }
        return self.head(out["latent"].float(), out["flow_latent"].float(), x[None], head_feats)

    @torch.no_grad()
    def score(self, ctx: dict, feats: dict, cached_plm: dict, coords, dense: bool = False) -> dict:
        """Confidence of one structure.

        Args:
            ctx: from ``prepare``.
            feats: the model inputs of the sample (a copy of ``base`` with its MSA inputs; modified
                in place).
            cached_plm: the raw language-model features of the sample, by fused sub-model index.
            coords: (N, 3) predicted coordinates in Angstrom.
            dense: also return the expected pAE and pDE matrices.

        Returns:
            ``summary`` (JSON-serialisable scores), ``plddt`` (N,) per-atom pLDDT in [0, 100] and,
            with ``dense``, ``pae`` and ``pde`` (T, T) in Angstrom with the chain id and residue
            number of every token (``token_chain_ids``, ``token_res_ids``).
        """
        device = self.processor.device
        x = torch.as_tensor(np.asarray(coords), dtype=torch.float32).to(device)
        x = x - x.mean(0, keepdim=True)
        with float32_matmul_precision(self.matmul_precision), torch.autocast(device_type="cuda", dtype=torch.float32):
            conf = self.confidence_logits(ctx, feats, cached_plm, x)
            plddt = conf["plddt"] * 100.0  # (1, N)
            gpde, pde, contact_probs = metrics.compute_gpde(conf["pde_logits"], conf["distogram_logits"])
            has_clash = metrics.compute_has_clash(x[None], ctx["atom_asym"], ctx["atom_is_polymer"])
            disorder = compute_disorder(ctx["atom_array"], x[None]).to(device)
            ranking = metrics.compute_ranking_score(conf["pae_logits"], ctx["has_frame"], ctx["asym"], has_clash,
                                                    disorder, ctx["is_ligand"])
            token_coords = torch.matmul(ctx["token_to_rep_atom"][0], x)[None]
            iface = metrics.compute_interface_confidence(plddt, pde, contact_probs, token_coords, ctx["asym"],
                                                         ctx["a2t"], ctx["is_ligand"])
            pae = None
            if dense:
                pae = metrics.probs_to_expected_error(torch.softmax(conf["pae_logits"], dim=-1), 0.0, 32.0, 64)

        labels = ctx["chain_labels"]
        chain_ids = [labels[int(c)] for c in ranking.get("chain_ids", [])]
        summary = {
            "ranking_score": _scalar(ranking["ranking_score"]),
            "ptm": _scalar(ranking["ptm"]),
            "iptm": _scalar(ranking["iptm"]) if ranking["n_chains"] > 1 else None,
            "avg_plddt": _scalar(plddt.mean()),
            "gpde": _scalar(gpde),
            "has_clash": bool(has_clash[0] > 0),
            "fraction_disordered": _scalar(disorder),
            "complex_iplddt": _scalar(iface["complex_iplddt"]),
            "complex_ipde": _scalar(iface["complex_ipde"]),
            "chain_ptm": {c: _scalar(v) for c, v in zip(chain_ids, ranking["chain_ptm"][0])} if chain_ids else {},
        }
        if "chain_pair_iptm" in ranking:
            matrix = ranking["chain_pair_iptm"][0]
            summary["chain_pair_iptm"] = {
                a: {b: _scalar(matrix[i, j]) for j, b in enumerate(chain_ids) if j != i}
                for i, a in enumerate(chain_ids)
            }
            ligand = metrics.compute_ligand_iptm(ranking["chain_pair_iptm"], ranking["chain_ids"],
                                                 ranking["chain_is_ligand"])
            if ligand:
                summary["ligand_iptm"] = {labels[a]: _scalar(v) for a, v in ligand.items()}
        result = {"summary": summary, "plddt": plddt[0].cpu().numpy()}
        if dense:
            result["pae"] = pae[0].cpu().numpy()
            result["pde"] = pde[0].float().cpu().numpy()
            result["token_chain_ids"] = ctx["token_chain_ids"]
            result["token_res_ids"] = ctx["token_res_ids"]
        return result
