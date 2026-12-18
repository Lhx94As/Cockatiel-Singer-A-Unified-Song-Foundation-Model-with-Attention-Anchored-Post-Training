#!/usr/bin/env python3
"""Load CockSinger tensors in Python and serialize them into a NEW safetensors file.

    python scripts/pack_weights.py --input ../CockSinger-models --output ../school-work.safetensors

The actual data path is safe_open.get_tensor() -> a dictionary of torch.Tensor
objects -> safetensors.torch.save_file(). There is no OS file-copy operation,
file linking, source-header reuse, or source-to-destination byte-stream transfer.
The serializer creates a new file header and writes the tensors it is given.
Tensor values, names, shapes and dtypes are preserved without float conversion.

Configs/tokenizer JSON are parsed and serialized anew; text templates are read
as UTF-8 text. These assets are included as uint8 tensors under __assets__/.
Old manifest.json files describe the old file hashes, so they are retained only
as provenance in the bundle metadata, not extracted as current file manifests.

Requires torch and safetensors. Serialization of these ~14.7 GB weights can use
substantial CPU RAM (the library can create a serialized buffer of similar size).
No model construction or GPU is needed. Existing output files are never replaced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PARTS = ("generator", "codec", "audio_tokenizer")
MANIFEST_KEY = "cocksinger_bundle"


def _description(tensor: torch.Tensor) -> dict:
    # Hash the tensor's in-memory representation, including BF16 and NaN bits.
    # reshape handles scalars; the uint8 view does not change numeric precision.
    data = tensor.reshape(-1).view(torch.uint8).numpy()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(memoryview(data)).hexdigest()}


def _save_new(tensors: dict, output: Path, metadata: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve a newly created file; never reuse or link a source file.
    with output.open("xb"):
        pass
    try:
        save_file(tensors, str(output), metadata=metadata)
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def pack(input_dir: str | Path, output: str | Path) -> Path:
    root = Path(input_dir).expanduser().resolve()
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    if output.resolve().is_relative_to(root):
        raise ValueError("Put the bundle outside the input directory")
    required = (
        "generator/config.json", "generator/tokenizer.json",
        "codec/config.json", "codec/codec.safetensors",
        "audio_tokenizer/encoder.safetensors", "audio_tokenizer/quantizer.safetensors",
    )
    for relative in required:
        if not (root / relative).is_file():
            raise FileNotFoundError(f"Missing inference asset: {root / relative}")

    index_path = root / "generator/model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        if not weight_map:
            raise ValueError("Empty generator weight map")
        expected_shards = set(weight_map.values())
        for name in expected_shards:
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid generator shard name: {name}")
            with safe_open(str(root / "generator" / name), framework="pt") as reader:
                expected = {key for key, shard in weight_map.items() if shard == name}
                if set(reader.keys()) != expected:
                    raise ValueError(f"Generator index disagrees with {name}")
        actual_shards = {p.name for p in (root / "generator").glob("*.safetensors")}
        if actual_shards != expected_shards:
            raise ValueError("Generator contains unindexed or missing weight files")
    elif not (root / "generator/model.safetensors").is_file():
        raise FileNotFoundError("Missing generator weights or shard index")

    paths = []
    for part in PARTS:
        directory = root / part
        if directory.is_symlink():
            raise ValueError(f"Input component must not be a symlink: {directory}")
        for path in sorted(directory.rglob("*")):
            if any(piece.startswith(".") for piece in path.relative_to(root).parts):
                continue
            if path.is_symlink():
                raise ValueError(f"Input must not be a symlink: {path}")
            if path.is_file():
                paths.append(path)
    if (root / "manifest.json").is_file():
        paths.append(root / "manifest.json")

    records, tensors, provenance = [], {}, {}
    for path in paths:
        relative = path.relative_to(root).as_posix()
        if path.name == "manifest.json":
            provenance[relative] = json.loads(path.read_text(encoding="utf-8"))
            continue
        part = relative.split("/")[0]
        record = {"path": relative, "part": part}
        print(f"Loading {relative}", flush=True)
        if path.suffix == ".safetensors":
            prefix = f"{part}/{path.stem}/" if part == "audio_tokenizer" else f"{part}/"
            descriptions = {}
            with safe_open(str(path), framework="pt", device="cpu") as reader:
                for name in reader.keys():
                    key = prefix + name
                    if key in tensors:
                        raise ValueError(f"Duplicate tensor name: {key}")
                    # This returns an actual typed tensor (BF16/F32/I64, etc.).
                    # CPU storage may be memory-mapped; save_file will serialize
                    # its values into a separate newly created output file.
                    tensor = reader.get_tensor(name)
                    descriptions[name] = _description(tensor)
                    tensors[key] = tensor
                record.update(kind="weights", prefix=prefix, tensors=descriptions,
                              metadata=reader.metadata() or {})
        else:
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".json":
                text = json.dumps(json.loads(text), ensure_ascii=False, indent=2) + "\n"
                encoding = "json"
            elif path.suffix in {".jinja", ".txt"}:
                encoding = "text"
            else:
                raise ValueError(f"Unsupported inference asset: {path}")
            data = bytearray(text.encode("utf-8"))
            tensor = torch.frombuffer(data, dtype=torch.uint8) if data else torch.empty(0, dtype=torch.uint8)
            key = "__assets__/" + relative
            tensors[key] = tensor
            record.update(kind="asset", key=key, encoding=encoding, tensor=_description(tensor))
        records.append(record)

    manifest = {"version": 2, "method": "torch-tensors-to-safetensors-save_file",
                "files": records, "source_manifests": provenance}
    print(f"Serializing {len(tensors)} tensors into a new file: {output}", flush=True)
    _save_new(tensors, output, {"format": "pt", MANIFEST_KEY: json.dumps(manifest)})
    print(f"Wrote {output}: {output.stat().st_size / 1e9:.3f} GB, {len(records)} inference files",
          flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="CockSinger-models directory")
    parser.add_argument("--output", required=True, type=Path, help="new single .safetensors file")
    args = parser.parse_args()
    pack(args.input, args.output)


if __name__ == "__main__":
    main()
