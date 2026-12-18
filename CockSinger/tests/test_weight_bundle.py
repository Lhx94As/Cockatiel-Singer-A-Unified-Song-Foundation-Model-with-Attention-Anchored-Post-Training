"""Tensor-level serialization, mixed dtypes, and no OS file-copy/link operations."""

import hashlib
import json
import os
import shutil
import struct

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts import pack_weights, unpack_weights
from scripts.pack_weights import pack
from scripts.unpack_weights import unpack


@pytest.fixture
def assets(tmp_path):
    root = tmp_path / "models"
    for part in ("generator", "codec", "audio_tokenizer"):
        (root / part).mkdir(parents=True)
    generator = root / "generator"
    save_file({"shared.weight": torch.arange(8).to(torch.bfloat16).reshape(2, 4)},
              generator / "model-00001-of-00002.safetensors", metadata={"format": "pt"})
    save_file({"norm.weight": torch.ones(4, dtype=torch.bfloat16)},
              generator / "model-00002-of-00002.safetensors")
    (generator / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "shared.weight": "model-00001-of-00002.safetensors",
        "norm.weight": "model-00002-of-00002.safetensors",
    }}))
    (generator / "config.json").write_text('{"hidden_size": 4}\n')
    (generator / "tokenizer.json").write_text('{"tokens": ["音乐", "song"]}\n')
    (generator / "chat_template.jinja").write_text("{{ messages }}\n")
    # Preserve integer counters, NaN payloads, signed zero and empty tensors.
    special = torch.tensor([0x7FC01234, -2147483648], dtype=torch.int32).view(torch.float32)
    save_file({"weight": special, "empty": torch.empty(0, 2)},
              root / "codec/codec.safetensors", metadata={"producer": "cocksinger"})
    (root / "codec/config.json").write_text("{}\n")
    save_file({"counter": torch.tensor(679998), "weight": torch.ones(2, 2)},
              root / "audio_tokenizer/encoder.safetensors")
    save_file({"weight": torch.eye(2)}, root / "audio_tokenizer/quantizer.safetensors")
    (root / "manifest.json").write_text('{"test": true}\n')
    # The original training archive and OS metadata are deliberately excluded.
    (root / "archives").mkdir()
    (root / "archives/old.zip").write_bytes(b"not inference data")
    (root / "codec/.DS_Store").write_bytes(b"ignored")
    return root


def _files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and p.name not in {".DS_Store", "manifest.json"}
            and "archives" not in p.parts}


def _assert_equivalent(original, restored, names):
    for name in names:
        before, after = original / name, restored / name
        assert before.stat().st_ino != after.stat().st_ino
        assert after.stat().st_nlink == 1
        if before.suffix == ".safetensors":
            with (safe_open(str(before), framework="pt") as a,
                  safe_open(str(after), framework="pt") as b):
                assert a.keys() == b.keys()
                assert b.metadata()["cocksinger_serialization"] == "tensor-v2"
                for key in a.keys():
                    x, y = a.get_tensor(key), b.get_tensor(key)
                    assert x.shape == y.shape and x.dtype == y.dtype
                    # NaNs and signed zero are checked at the tensor bit level.
                    assert torch.equal(x.reshape(-1).view(torch.uint8),
                                       y.reshape(-1).view(torch.uint8))
            assert before.read_bytes() != after.read_bytes()  # Newly serialized header.
        elif before.suffix == ".json":
            assert json.loads(before.read_text()) == json.loads(after.read_text())
        else:
            assert before.read_text() == after.read_text()


def test_roundtrip_reserializes_tensors_without_os_copy_or_link(assets, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("OS file copy/link operations are forbidden")

    for name in ("copy", "copy2", "copyfile", "copyfileobj", "copytree"):
        monkeypatch.setattr(shutil, name, forbidden)
    for name in ("link", "symlink", "sendfile", "copy_file_range", "clonefile"):
        if hasattr(os, name):
            monkeypatch.setattr(os, name, forbidden)
    calls = []

    def observed_save(tensors, filename, metadata=None):
        assert tensors and all(isinstance(v, torch.Tensor) for v in tensors.values())
        calls.append(filename)
        return save_file(tensors, filename, metadata=metadata)

    monkeypatch.setattr(pack_weights, "save_file", observed_save)
    monkeypatch.setattr(unpack_weights, "save_file", observed_save)
    bundle = pack(assets, tmp_path / "all.safetensors")
    with safe_open(str(bundle), framework="pt") as reader:
        assert reader.get_tensor("generator/shared.weight").dtype == torch.bfloat16
        assert reader.get_tensor("audio_tokenizer/encoder/counter").item() == 679998
        assert "__assets__/generator/chat_template.jinja" in reader.keys()
        manifest = json.loads(reader.metadata()["cocksinger_bundle"])
        assert manifest["version"] == 2
        assert manifest["source_manifests"]["manifest.json"] == {"test": True}
        assert all("header" not in record for record in manifest["files"])
    target = tmp_path / "restored"
    unpack(bundle, target)
    assert _files(target).keys() == _files(assets).keys()
    _assert_equivalent(assets, target, _files(assets))
    assert len(calls) == 6  # One merged file, five newly serialized weight files.
    assert not (target / "manifest.json").exists()  # Old hashes are no longer current.


@pytest.mark.parametrize("parts", [["generator"], ["codec"], ["audio_tokenizer"],
                                  ["generator", "codec"]])
def test_selective_restore_includes_config_and_no_unselected_weights(assets, tmp_path, parts):
    bundle = pack(assets, tmp_path / "all.safetensors")
    target = tmp_path / "selected"
    restored = unpack(bundle, target, parts)
    expected = {name: data for name, data in _files(assets).items()
                if name.split("/")[0] in parts}
    assert _files(target).keys() == expected.keys()
    _assert_equivalent(assets, target, expected)
    assert set(restored) == set(expected)


def test_verify_without_extracting_and_refuse_overwrites(assets, tmp_path):
    bundle = pack(assets, tmp_path / "all.safetensors")
    original = hashlib.sha256(bundle.read_bytes()).digest()
    assert len(unpack(bundle)) == len(_files(assets))
    with pytest.raises(FileExistsError):
        pack(assets, bundle)
    assert hashlib.sha256(bundle.read_bytes()).digest() == original
    target = tmp_path / "restored"
    (target / "codec").mkdir(parents=True)
    sentinel = target / "codec/config.json"
    sentinel.write_text("user data")
    with pytest.raises(FileExistsError):
        unpack(bundle, target, ["codec"])
    assert sentinel.read_text() == "user data"
    assert not (target / "codec/codec.safetensors").exists()


def test_corrupt_tensor_is_detected_before_file_is_published(assets, tmp_path):
    bundle = pack(assets, tmp_path / "all.safetensors")
    with bundle.open("r+b") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
        offset = 8 + size + header["codec/weight"]["data_offsets"][0]
        stream.seek(offset)
        value = stream.read(1)[0]
        stream.seek(offset)
        stream.write(bytes([value ^ 1]))
    # Selecting another component does not read the corrupt codec.
    unpack(bundle, parts=["audio_tokenizer"])
    target = tmp_path / "restored"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        unpack(bundle, target, ["codec"])
    assert not (target / "codec/codec.safetensors").exists()
    assert not list(target.rglob("*.tmp"))


def test_missing_generator_shard_fails_without_output(assets, tmp_path):
    (assets / "generator/model-00002-of-00002.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        pack(assets, tmp_path / "all.safetensors")
    assert not (tmp_path / "all.safetensors").exists()


def test_unknown_part_is_rejected(assets, tmp_path):
    bundle = pack(assets, tmp_path / "all.safetensors")
    with pytest.raises(ValueError, match="parts"):
        unpack(bundle, tmp_path / "restored", ["typo"])
    assert not (tmp_path / "restored").exists()
