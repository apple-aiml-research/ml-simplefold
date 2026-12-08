#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Released SimpleFold2 models: names, download location and checksums.

A model directory holds ``config.yaml``, ``model.safetensors.index.json``, the safetensors shards
(and ``confidence.safetensors`` for the confidence model) and ``export_metadata.json``, which
records the model and the size and sha256 of every weight file. The config and the metadata of
every released model are part of the package (``configs/`` and ``metadata/<name>.json``) and are
written into the model directory; the index is pinned here, and the weight files are checked
against the metadata. Each model is downloaded from its folder under ``BASE_URL``, which has the
model's name unless ``FOLDERS`` gives another.
"""

import hashlib
import json
import logging
import os
import time
from pathlib import Path

log = logging.getLogger(__name__)

BASE_URL = "https://ml-site.cdn-apple.com/models/simplefold2"
CACHE_ENV = "SIMPLEFOLD2_CACHE"

# the files fetched from the download site besides the weights: the index of the sharded models
MODELS = {
    "simplefold2_3b": {
        "model.safetensors.index.json": "32f7cbb059c4d8c6cd1f00f19272a73c02789e3e0a476d20fd638aa7b4b37e3f",
    },
    "simplefold2_3b_pdbonly": {
        "model.safetensors.index.json": "fa0f15f3d60f416d3c99934a94e38e9ee24d0fe5c74419767b5a71814c676136",
    },
    # the size ladder: one weight file each, so no index
    "simplefold2_155m": {},
    "simplefold2_410m": {},
    "simplefold2_850m": {},
    # the confidence model (simplefold2.confidence)
    "simplefold2_confidence": {
        "model.safetensors.index.json": "32f7cbb059c4d8c6cd1f00f19272a73c02789e3e0a476d20fd638aa7b4b37e3f",
    },
}
# the bundled config of each model (simplefold2/configs/<config>.yaml)
CONFIGS = {"simplefold2_3b": "sf2_3b", "simplefold2_3b_pdbonly": "sf2_3b_pdbonly", "simplefold2_155m": "sf2_155m",
           "simplefold2_410m": "sf2_410m", "simplefold2_850m": "sf2_850m", "simplefold2_confidence": "sf2_confidence"}
# download folders that differ from the model name
FOLDERS = {"simplefold2_3b": "sf2_3b", "simplefold2_confidence": "sf2_confidence"}
METADATA_DIR = Path(__file__).resolve().parent / "metadata"
# the fields of export_metadata.json that run_metadata.json records
WEIGHTS_FIELDS = ("model_name", "step", "ema_decay", "trunk_weights", "head_step", "num_tensors", "num_elements",
                  "dtypes", "simplefold2_version", "files")
_CHUNK = 1 << 22


class DownloadError(OSError):
    """A download error that retrying does not fix (e.g. HTTP 404)."""


def default_cache_dir() -> Path:
    return Path(os.environ.get(CACHE_ENV) or Path.home() / ".cache" / "simplefold2")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path, sha256: str, size: int | None = None, session=None, retries: int = 5):
    """Download ``url`` to ``dest`` unless a verified copy is there. Resumes partial downloads
    and checks the sha256; a ``<file>.sha256`` marker avoids re-hashing large files later."""
    marker = dest.with_name(dest.name + ".sha256")
    if dest.exists() and marker.exists() and marker.read_text().strip() == sha256:
        if size is None or dest.stat().st_size == size:
            return dest
    if dest.exists() and _sha256(dest) == sha256:
        marker.write_text(sha256 + "\n")
        return dest
    if session is None:
        import requests

        session = requests.Session()
    part = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        start = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={start}-"} if start else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:  # nothing left to fetch
                    pass
                elif 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                    raise DownloadError(f"HTTP {r.status_code} for {url}")
                elif r.status_code not in (200, 206):
                    r.raise_for_status()
                    raise OSError(f"HTTP {r.status_code} for {url}")
                else:
                    mode = "ab" if r.status_code == 206 else "wb"
                    with open(part, mode) as f:
                        for chunk in r.iter_content(_CHUNK):
                            f.write(chunk)
            break
        except DownloadError:
            raise
        except OSError as e:
            if attempt == retries - 1:
                raise
            log.warning(f"download of {url} interrupted ({e}); retrying")
            time.sleep(2**attempt)
    got = _sha256(part)
    if got != sha256:
        part.unlink()
        raise OSError(f"checksum mismatch for {url}: expected {sha256}, got {got}")
    part.replace(dest)
    marker.write_text(sha256 + "\n")
    return dest


def weights_summary(info: dict | None) -> dict | None:
    """The ``WEIGHTS_FIELDS`` of a model's ``export_metadata.json`` (None without one)."""
    return None if info is None else {k: v for k, v in info.items() if k in WEIGHTS_FIELDS}


def download_model(name: str, cache_dir=None, base_url: str = BASE_URL, session=None) -> Path:
    """Download a released model (a name in ``MODELS``, e.g. ``simplefold2_3b`` or
    ``simplefold2_confidence``) into the cache and return its directory. Every file is checked
    against its sha256."""
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; released models: {sorted(MODELS)}")
    pins = MODELS[name]
    root = Path(cache_dir or default_cache_dir()) / name
    root.mkdir(parents=True, exist_ok=True)
    url = f"{base_url.rstrip('/')}/{FOLDERS.get(name, name)}"
    for fname, sha in pins.items():
        _fetch(f"{url}/{fname}", root / fname, sha, session=session)
    metadata = (METADATA_DIR / f"{name}.json").read_text()
    files = json.loads(metadata)["files"]
    for i, (fname, info) in enumerate(sorted(files.items()), 1):
        log.info(f"{name}: {fname} ({info['bytes'] / 1e9:.1f} GB, {i}/{len(files)})")
        _fetch(f"{url}/{fname}", root / fname, info["sha256"], size=info["bytes"], session=session)
    from simplefold2.model.build import CONFIG_DIR

    (root / "config.yaml").write_text((CONFIG_DIR / f"{CONFIGS[name]}.yaml").read_text())
    (root / "export_metadata.json").write_text(metadata)
    return root
