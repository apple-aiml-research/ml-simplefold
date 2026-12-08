#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Command line interface: ``simplefold2 predict ...``."""

import argparse
import logging
import os
import shutil
import sys
import warnings

BANNER = (
    "SimpleFold2 | Built with Profluent-E1 (Profluent-E1 Clickthrough License) and ESMC-6B "
    "(Chan Zuckerberg Biohub, MIT License; Biohub Acceptable Use Policy)"
)


def _seeds(text: str) -> list[int]:
    try:
        seeds = [int(s) for s in text.split(",") if s.strip()]
    except ValueError:
        seeds = None
    if not seeds or min(seeds) < 0:
        raise argparse.ArgumentTypeError("--seeds takes comma-separated non-negative integers, e.g. 42,43,44")
    return seeds


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="simplefold2", description="SimpleFold2 structure prediction")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="predict structures for a JSON/FASTA query file or a directory of them")
    p.add_argument("--input", "-i", required=True, help="query .json, FASTA file, or a directory of them")
    p.add_argument("--model", "-m", required=True,
                   help="a released model (simplefold2_3b, simplefold2_3b_pdbonly, simplefold2_155m, "
                        "simplefold2_410m or simplefold2_850m; downloaded on first use), or a model directory")
    p.add_argument("--out", "-o", required=True, help="output directory")
    p.add_argument("--num-samples", type=_positive_int, default=None,
                   help="structures per query when no seeds are given (default 5: seeds 42..46)")
    p.add_argument("--seeds", type=_seeds, default=None, help="comma-separated seeds (one structure per seed)")
    p.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    p.add_argument("--backend", choices=("torch", "mlx"), default="torch",
                   help="torch (default) or mlx: the language models and the denoiser in MLX on Apple silicon")
    p.add_argument("--msa-mode", choices=("auto", "provided", "single", "server"), default=None,
                   help="auto (default): use given MSAs, single-sequence otherwise; provided: require MSAs; "
                        "single: ignore MSAs; server: query the ColabFold MMseqs2 server for chains without an MSA")
    p.add_argument("--use-msa-server", action="store_true", help="same as --msa-mode server")
    p.add_argument("--offload-plm", action="store_true",
                   help="keep the PLMs and the denoiser on the GPU one at a time (lower peak memory); a confidence "
                        "model stays on the GPU when there is room for it (with --backend mlx, each model is loaded "
                        "for its phase only)")
    p.add_argument("--bf16-weights", action="store_true",
                   help="with --backend mlx: store the weight matrices of the denoiser in bf16 (half its memory; the "
                        "computations stay in fp32)")
    p.add_argument("--confidence", action="store_true",
                   help="score every structure with the SimpleFold2-Confidence model (pLDDT in the B-factor column, "
                        "a confidences JSON per structure, ranking_scores.csv per query)")
    p.add_argument("--confidence-model", default=None,
                   help="with --confidence: simplefold2_confidence (default; downloaded on first use) or a model "
                        "directory")
    p.add_argument("--write-pae", action="store_true",
                   help="with --confidence: also write the expected pAE and pDE matrices (npz) per structure")
    p.add_argument("--esmc", default=None, help="ESMC-6B weights: local path or Hugging Face repo id")
    p.add_argument("--e1", default=None, help="E1-600m weights: local path or Hugging Face repo id")
    p.add_argument("--matmul-precision", choices=("medium", "high", "highest"), default="medium",
                   help="torch float32 matmul precision for the denoiser (results were produced with medium)")
    p.add_argument("--atom-attention", choices=("flex", "sdpa"), default=None,
                   help="local attention kernel of the atom trunks: flex (default) or sdpa, which needs no C "
                        "compiler but much more GPU memory")
    p.add_argument("--no-smiles-to-ccd", action="store_true",
                   help="do not replace SMILES ligands that are in the CCD by their CCD entry")
    p.add_argument("--force", action="store_true", help="run even if an MSA does not match its chain")
    p.add_argument("--overwrite", action="store_true", help="replace existing predictions")
    p.add_argument("--cache-dir", default=None,
                   help="where downloaded weights are kept (default: $SIMPLEFOLD2_CACHE or ~/.cache/simplefold2 "
                        "for SimpleFold2, the Hugging Face cache for the language models)")
    p.add_argument("--quiet", action="store_true", help="only print warnings and errors (no progress bars)")
    return parser


class _DropMessages(logging.Filter):
    def __init__(self, *prefixes):
        super().__init__()
        self.prefixes = prefixes

    def filter(self, record):
        return not record.getMessage().startswith(self.prefixes)


def _quiet_third_party():
    """Silence third-party messages that are expected in every run."""
    # The PDB/CCD mirror paths are not needed: atomworks then reads the CCD bundled with biotite.
    logging.getLogger("atomworks.constants").setLevel(logging.ERROR)
    logging.getLogger("atomworks.io.utils.ccd").addFilter(_DropMessages(
        # components without ideal coordinates fall back to their model coordinates; single atoms
        # (ions) have neither and sit at the origin of their reference frame
        "No suitable coordinates found",
        "Using fallback coordinate type",
        # SMILES ligands get residue names (LIG1, ...) that are not CCD codes
        "The following CCD codes were not found",
    ))
    import atomworks  # noqa: F401  (adds a global DeprecationWarning filter; ours must come after it)

    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"E1\.")
    # the denoiser and E1 run under CUDA autocast, which torch turns off with a warning without CUDA
    warnings.filterwarnings("ignore", message="User provided device_type of 'cuda', but CUDA is not available")


def _has_c_compiler() -> bool:
    """Triton (used by torch.compile for the attention kernels) builds small C helpers at run time."""
    return bool(os.environ.get("CC")) or any(shutil.which(c) for c in ("cc", "gcc", "clang"))


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.use_msa_server and args.msa_mode not in (None, "server"):
        parser.error(f"--use-msa-server conflicts with --msa-mode {args.msa_mode}")
    for flag, value in (("--confidence-model", args.confidence_model), ("--write-pae", args.write_pae)):
        if value and not args.confidence:
            parser.error(f"{flag} needs --confidence")
    if args.bf16_weights and args.backend != "mlx":
        parser.error("--bf16-weights needs --backend mlx")
    msa_mode = "server" if args.use_msa_server else (args.msa_mode or "auto")
    # torch.compile's worker processes are forked after E1 has used `tokenizers`.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Less fragmentation between the PLM and denoiser phases, which matters for long inputs. Read
    # when CUDA first allocates.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    level = logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in logging.getLogger().handlers:
        handler.setLevel(level)  # also for libraries that set their own loggers to DEBUG
    print(BANNER, file=sys.stderr, flush=True)
    _quiet_third_party()

    import torch

    from simplefold2.model.sf2 import SF2Model
    from simplefold2.predict import Predictor, _module_gib

    model_cls, extra = SF2Model, {}
    if args.backend == "mlx":
        from simplefold2.model.mlx import mlx_unavailable_reason

        reason = mlx_unavailable_reason()
        if reason is None and args.device not in (None, "cpu"):
            reason = "--device is for --backend torch; with --backend mlx the models run in MLX on the GPU"
        if reason is not None:
            print(f"SimpleFold2: {reason}", file=sys.stderr)
            return 2
        import mlx.core as mx

        from simplefold2.model.mlx.sf2 import MLXSF2Model

        model_cls, device = MLXSF2Model, "cpu"
        if args.bf16_weights:
            extra["weights_dtype"] = mx.bfloat16
    else:
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if torch.device(device).type == "cuda" and args.atom_attention != "sdpa" and not _has_c_compiler():
            print("SimpleFold2 compiles its attention kernels with Triton, which needs a C compiler. Install "
                  "one (e.g. `apt-get install gcc`) or set CC, or run with --atom-attention sdpa (uses much more "
                  "GPU memory).", file=sys.stderr)
            return 2
    confidence_model = None
    if args.confidence:  # loaded first (on the CPU; MLX: checked), so that a bad name or path fails early
        from simplefold2.confidence.scorer import DEFAULT_CONFIDENCE_MODEL, ConfidenceScorer

        scorer_cls = ConfidenceScorer
        if args.backend == "mlx":
            from simplefold2.confidence.mlx.scorer import MLXConfidenceScorer

            scorer_cls = MLXConfidenceScorer
        try:
            confidence_model = scorer_cls.from_pretrained(
                args.confidence_model or DEFAULT_CONFIDENCE_MODEL, device="cpu", cache_dir=args.cache_dir,
                matmul_precision=args.matmul_precision,
            )
        except (OSError, ValueError) as e:
            print(f"Could not load the confidence model: {e}", file=sys.stderr)
            return 2
    try:
        model = model_cls.from_pretrained(
            args.model, device=device, esmc=args.esmc, e1=args.e1, cache_dir=args.cache_dir,
            matmul_precision=args.matmul_precision, offload_plm=args.offload_plm, **extra,
        )
    except OSError as e:  # missing files, failed downloads, checksum mismatches
        print(f"Could not load the model: {e}", file=sys.stderr)
        return 2
    if args.atom_attention is not None:
        model.set_atom_attention(args.atom_attention)
    elif args.backend == "torch" and torch.device(device).type != "cuda":
        model.set_atom_attention("sdpa")  # the FlexAttention kernels are compiled for CUDA
    if args.quiet:
        model.sampler.progress = False
    if confidence_model is not None:
        if args.atom_attention is not None:
            confidence_model.set_atom_attention(args.atom_attention)
        elif args.backend == "torch" and torch.device(device).type != "cuda":
            confidence_model.set_atom_attention("sdpa")
        if not args.offload_plm and torch.device(device).type == "cuda":
            weights = sum(_module_gib(m) for m in (model.arch, model.embedder, confidence_model))
            total = torch.cuda.get_device_properties(torch.device(device)).total_memory / 2**30
            if weights > 0.9 * total:
                print(f"The weights of the structure model, the language models and the confidence model take "
                      f"{weights:.1f} GiB of the GPU's {total:.1f} GiB, which leaves too little room to run them; add "
                      "--offload-plm, which moves them between the CPU and the GPU as needed.", file=sys.stderr)
                return 2
        elif not args.offload_plm and args.backend == "mlx":  # with --offload-plm it is read for each scoring
            weights = model.weights_gib() + confidence_model.weights_gib()
            total = model.memory_gib()
            if weights > 0.9 * total:
                print(f"The weights of the structure model, the language models and the confidence model take "
                      f"{weights:.1f} GiB of the {total:.1f} GiB that the GPU of this Mac can use, which leaves too "
                      "little room to run them; add --offload-plm, which loads them one at a time.", file=sys.stderr)
                return 2
            try:
                confidence_model.load()
            except (OSError, RuntimeError) as e:
                print(f"Could not load the confidence model: {e}", file=sys.stderr)
                return 2
    results = Predictor(model, offload_plm=args.offload_plm, confidence_model=confidence_model,
                        write_pae=args.write_pae).run(
        args.input, args.out, num_samples=args.num_samples, seeds=args.seeds, msa_mode=msa_mode,
        force=args.force, overwrite=args.overwrite, smiles_to_ccd=not args.no_smiles_to_ccd,
    )
    failed = [name for name, r in results.items() if "error" in r]
    if failed:
        print(f"{len(failed)} of {len(results)} queries failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
