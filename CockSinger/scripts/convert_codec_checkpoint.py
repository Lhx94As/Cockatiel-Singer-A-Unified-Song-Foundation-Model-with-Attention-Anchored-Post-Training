#!/usr/bin/env python3
"""Pack the codec's training checkpoints into one inference bundle.

The originals are training artifacts: optimizer state, an EMA copy, and four
frozen submodels that decoding never touches, across tens of gigabytes.  Only
about 1.3 B parameters are actually needed to turn codes into audio.  This
script extracts exactly those and writes::

    <output>/codec.safetensors    dit.* / s2a.* / semantic.* / vae.*
    <output>/config.json          the geometry needed to rebuild the modules

Usage::

    python scripts/convert_codec_checkpoint.py --codec-root /path/to/codec --output codec-release/
    python scripts/convert_codec_checkpoint.py --dit dit.pt --semantic sem.pt \
        --vae vae.ckpt --vae-config vae.json --output codec-release/ --dtype float16

Half precision halves the bundle and is what the decoder runs in anyway under
autocast; float32 is the default so nothing is discarded without being asked for.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cocksinger.codec.decoder import (  # noqa: E402
    BUNDLE_NAME,
    CONFIG_NAME,
    TRAINING_LAYOUT,
    CodecConfig,
    _resolve,
)
from cocksinger.codec.weights import (  # noqa: E402
    extract_dit,
    extract_s2a,
    extract_semantic,
    extract_vae_decoder,
    load_checkpoint,
    select_inference_tensors,
)

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=Path, help="directory to write the bundle into")
    parser.add_argument("--codec-root", type=Path, help="original checkout; finds the four files itself")
    parser.add_argument("--dit", help="diffusion transformer checkpoint (.pt)")
    parser.add_argument("--semantic", help="semantic tokenizer checkpoint (.pt)")
    parser.add_argument("--vae", help="autoencoder checkpoint (.ckpt)")
    parser.add_argument("--vae-config", help="autoencoder config (.json)")
    parser.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    parser.add_argument("--force", action="store_true", help="overwrite an existing bundle")
    return parser.parse_args()


def resolve_inputs(args: argparse.Namespace) -> dict[str, Path]:
    overrides = {
        "dit": args.dit,
        "semantic": args.semantic,
        "vae": args.vae,
        "vae_config": args.vae_config,
    }
    if args.codec_root is None:
        missing = [name for name, value in overrides.items() if not value]
        if missing:
            raise SystemExit(f"pass --codec-root, or all of: {', '.join('--' + m for m in missing)}")
        return {name: Path(value).expanduser().resolve() for name, value in overrides.items()}
    root = args.codec_root.expanduser().resolve()
    return {
        name: _resolve(root, patterns, overrides[name], name)
        for name, patterns in TRAINING_LAYOUT.items()
    }


def main() -> int:
    args = parse_args()
    paths = resolve_inputs(args)
    dtype = DTYPES[args.dtype]
    args.output.mkdir(parents=True, exist_ok=True)
    bundle = args.output / BUNDLE_NAME
    if bundle.exists() and not args.force:
        raise SystemExit(f"{bundle} already exists; pass --force to replace it")

    tensors: dict[str, torch.Tensor] = {}

    print(f"reading diffusion transformer: {paths['dit']}")
    checkpoint = load_checkpoint(paths["dit"])
    for key, value in extract_dit(checkpoint).items():
        tensors[f"dit.{key}"] = value
    for key, value in extract_s2a(checkpoint).items():
        tensors[f"s2a.{key}"] = value
    del checkpoint

    print(f"reading semantic codebook: {paths['semantic']}")
    embedding, projection = extract_semantic(load_checkpoint(paths["semantic"]))
    tensors["semantic.embedding"] = embedding
    tensors["semantic.proj_out.weight"] = projection

    print(f"reading autoencoder: {paths['vae']}")
    for key, value in extract_vae_decoder(load_checkpoint(paths["vae"])).items():
        tensors[f"vae.{key}"] = value

    config = CodecConfig.default()
    config.vae = json.loads(Path(paths["vae_config"]).read_text(encoding="utf-8"))
    before = len(tensors)
    tensors = select_inference_tensors(tensors, config)
    if before > len(tensors):
        print(f"dropped {before - len(tensors)} training-only tensors")

    # The normalization statistics are counters, not weights: rounding them to
    # 16 bits would shift every decoded latent.
    keep_float32 = {"dit.normfeat.counts", "dit.normfeat.sum_x", "dit.normfeat.sum_x2"}
    packed = {
        key: value.detach().to(torch.float32 if key in keep_float32 else dtype).contiguous().clone()
        for key, value in tensors.items()
    }
    (args.output / CONFIG_NAME).write_text(
        json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    from safetensors.torch import save_file

    save_file(packed, str(bundle), metadata={"format": "pt", "producer": "cocksinger"})

    parameters = sum(value.numel() for value in packed.values())
    print(
        f"\nwrote {bundle} "
        f"({bundle.stat().st_size / 1e9:.2f} GB, {parameters / 1e9:.2f} B parameters, {args.dtype})"
    )
    print(f"wrote {args.output / CONFIG_NAME}")
    print(f"\nuse it with:  cocksinger decode --codec {args.output} --codes ... --output song.wav")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
