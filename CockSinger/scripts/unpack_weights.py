#!/usr/bin/env python3
"""Load selected tensors from a v2 bundle and serialize NEW component weight files.

    python scripts/unpack_weights.py --input ../school-work.safetensors --list
    python scripts/unpack_weights.py --input ../school-work.safetensors --output ../restored
    python scripts/unpack_weights.py --input ../school-work.safetensors --output ../restored --parts codec
    python scripts/unpack_weights.py --input ../school-work.safetensors --verify-only

--parts accepts generator, codec and audio_tokenizer (one or more). Original
parameter names, values, dtypes, shapes and shard assignments are preserved.
Every weight file is newly serialized by safetensors.torch.save_file; configs
are newly serialized JSON. No OS file-copy or linking API is used. File hashes
may change, so checksums cover the tensors themselves instead of old file bytes.
Old source manifests are provenance only; they are not valid for the new files.
The inference code can use the resulting generator/codec/audio_tokenizer dirs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PARTS = ("generator", "codec", "audio_tokenizer")


def _read_manifest(reader) -> dict:
    metadata = reader.metadata() or {}
    if "cocksinger_bundle" not in metadata:
        raise ValueError("Not a CockSinger bundle made by pack_weights.py")
    manifest = json.loads(metadata["cocksinger_bundle"])
    if manifest.get("version") != 2:
        raise ValueError("Expected a v2 tensor-reserialized bundle; regenerate it with pack_weights.py")
    seen, keys = set(), set()
    for record in manifest["files"]:
        relative = PurePosixPath(record["path"])
        if (relative.is_absolute() or not relative.parts or ".." in relative.parts
                or "\\" in record["path"] or relative.as_posix() != record["path"]):
            raise ValueError(f"Invalid bundle path: {record['path']}")
        if record["path"] in seen:
            raise ValueError(f"Duplicate bundle file: {record['path']}")
        seen.add(record["path"])
        if record["part"] not in PARTS or relative.parts[0] != record["part"]:
            raise ValueError(f"Invalid component: {record['path']}")
        if record["kind"] == "weights":
            names = {record["prefix"] + name for name in record["tensors"]}
        elif record["kind"] == "asset":
            names = {record["key"]}
        else:
            raise ValueError(f"Unknown file kind: {record['kind']}")
        if names & keys:
            raise ValueError("Duplicate tensor assignment in bundle manifest")
        keys.update(names)
    if keys != set(reader.keys()):
        raise ValueError("Bundle tensor names disagree with its manifest")
    return manifest


def _check_tensor(tensor: torch.Tensor, expected: dict, label: str) -> None:
    if list(tensor.shape) != expected["shape"] or str(tensor.dtype) != expected["dtype"]:
        raise ValueError(f"Tensor shape/dtype mismatch: {label}")
    data = tensor.reshape(-1).view(torch.uint8).numpy()
    if hashlib.sha256(memoryview(data)).hexdigest() != expected["sha256"]:
        raise ValueError(f"Tensor SHA-256 mismatch: {label}")


def _save_new(tensors: dict, target: Path, metadata: dict) -> None:
    with target.open("xb"):
        pass
    try:
        save_file(tensors, str(target), metadata=metadata)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def unpack(input_file: str | Path, output_dir: str | Path | None = None,
           parts: list[str] | tuple[str, ...] | None = None) -> list[str]:
    """output_dir=None checks tensor hashes without generating files."""
    path = Path(input_file).expanduser().resolve()
    selected = set(PARTS if parts is None else parts)
    if not selected or not selected <= set(PARTS):
        raise ValueError(f"parts must contain one or more of {PARTS}")
    root = Path(output_dir).expanduser().resolve() if output_dir is not None else None
    completed = []
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        manifest = _read_manifest(reader)
        records = [r for r in manifest["files"] if r["part"] in selected]
        targets = {}
        # Refuse existing paths before generating any of the selected files.
        if root is not None:
            for record in records:
                target = root / record["path"]
                if not target.resolve().is_relative_to(root) or target.is_symlink():
                    raise ValueError(f"Unsafe output path: {target}")
                if target.exists():
                    raise FileExistsError(f"Output already exists: {target}")
                targets[record["path"]] = target

        for record in records:
            target = targets.get(record["path"])
            if record["kind"] == "weights":
                tensors = {}
                for name, expected in record["tensors"].items():
                    tensor = reader.get_tensor(record["prefix"] + name)
                    _check_tensor(tensor, expected, record["path"] + ":" + name)
                    tensors[name] = tensor
                if target is not None:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    metadata = {**record["metadata"], "cocksinger_serialization": "tensor-v2"}
                    _save_new(tensors, target, metadata)
                del tensors
            else:
                tensor = reader.get_tensor(record["key"])
                _check_tensor(tensor, record["tensor"], record["path"])
                if tensor.dtype != torch.uint8 or tensor.ndim != 1:
                    raise ValueError(f"Invalid text asset: {record['path']}")
                text = tensor.numpy().tobytes().decode("utf-8")
                if record["encoding"] == "json":
                    text = json.dumps(json.loads(text), ensure_ascii=False, indent=2) + "\n"
                elif record["encoding"] != "text":
                    raise ValueError(f"Invalid asset encoding: {record['path']}")
                if target is not None:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        with target.open("x", encoding="utf-8", newline="") as stream:
                            stream.write(text)
                    except FileExistsError:
                        raise
                    except BaseException:
                        target.unlink(missing_ok=True)
                        raise
            completed.append(record["path"])
            action = "Verified tensors/content" if root is None else "Generated"
            print(f"{action} {record['path']}", flush=True)
    print(f"OK: {len(completed)} inference files; components: {', '.join(sorted(selected))}", flush=True)
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="single v2 bundle .safetensors")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="generate the original inference directory layout here")
    mode.add_argument("--verify-only", action="store_true", help="check tensor hashes without extracting")
    mode.add_argument("--list", action="store_true", help="list files without loading tensor data")
    parser.add_argument("--parts", nargs="+", choices=PARTS, help="default: all components")
    args = parser.parse_args()
    if args.list:
        with safe_open(str(args.input.expanduser()), framework="pt") as reader:
            manifest = _read_manifest(reader)
        for record in manifest["files"]:
            if not args.parts or record["part"] in args.parts:
                print(f"{record['part']:16s} {record['kind']:8s} {record['path']}")
    else:
        unpack(args.input, args.output, args.parts)


if __name__ == "__main__":
    main()
