#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2025 Apple Inc. Licensed under MIT License.
#

from pathlib import Path

from utils import checkpoint_utils


def test_missing_checkpoint_downloads_to_temp_file_before_loading(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "model.ckpt"
    seen_temp_paths = []

    def fake_urlretrieve(url, filename):
        temp_path = Path(filename)
        seen_temp_paths.append(temp_path)
        assert url == "https://example.com/model.ckpt"
        assert temp_path != checkpoint_path
        assert not checkpoint_path.exists()
        temp_path.write_bytes(b"complete checkpoint")

    def fake_torch_load(path, map_location, weights_only):
        assert Path(path) == checkpoint_path
        assert map_location == "cpu"
        assert weights_only is False
        return Path(path).read_bytes()

    monkeypatch.setattr(checkpoint_utils.request, "urlretrieve", fake_urlretrieve)
    monkeypatch.setattr(checkpoint_utils.torch, "load", fake_torch_load)

    result = checkpoint_utils.load_torch_checkpoint(
        checkpoint_path,
        "https://example.com/model.ckpt",
    )

    assert result == b"complete checkpoint"
    assert checkpoint_path.read_bytes() == b"complete checkpoint"
    assert seen_temp_paths == [tmp_path / ".model.ckpt.download"]
    assert not seen_temp_paths[0].exists()


def test_corrupt_checkpoint_is_replaced_and_loaded(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "model.ckpt"
    checkpoint_path.write_bytes(b"truncated")
    load_attempts = []

    def fake_urlretrieve(url, filename):
        assert url == "https://example.com/model.ckpt"
        Path(filename).write_bytes(b"fresh checkpoint")

    def fake_torch_load(path, map_location, weights_only):
        load_attempts.append(Path(path).read_bytes())
        if len(load_attempts) == 1:
            raise RuntimeError(
                "PytorchStreamReader failed reading zip archive: "
                "failed finding central directory"
            )
        return {"loaded": True}

    monkeypatch.setattr(checkpoint_utils.request, "urlretrieve", fake_urlretrieve)
    monkeypatch.setattr(checkpoint_utils.torch, "load", fake_torch_load)

    result = checkpoint_utils.load_torch_checkpoint(
        checkpoint_path,
        "https://example.com/model.ckpt",
    )

    assert result == {"loaded": True}
    assert load_attempts == [b"truncated", b"fresh checkpoint"]
    assert checkpoint_path.read_bytes() == b"fresh checkpoint"
