#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2025 Apple Inc. Licensed under MIT License.
#

import os
import pickle
import zipfile
from pathlib import Path
from urllib import request

import torch


_CHECKPOINT_READ_ERROR_SNIPPETS = (
    "PytorchStreamReader failed reading zip archive",
    "failed finding central directory",
)


def _download_checkpoint(url: str, checkpoint_path: Path) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_name(f".{checkpoint_path.name}.download")

    if tmp_path.exists():
        tmp_path.unlink()

    try:
        request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, checkpoint_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _is_checkpoint_read_error(error: BaseException) -> bool:
    if isinstance(error, (EOFError, pickle.UnpicklingError, zipfile.BadZipFile)):
        return True

    if isinstance(error, RuntimeError):
        message = str(error)
        return any(snippet in message for snippet in _CHECKPOINT_READ_ERROR_SNIPPETS)

    return False


def load_torch_checkpoint(path: os.PathLike[str] | str, url: str):
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        _download_checkpoint(url, checkpoint_path)

    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as error:
        if not _is_checkpoint_read_error(error):
            raise

        checkpoint_path.unlink(missing_ok=True)
        _download_checkpoint(url, checkpoint_path)
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
