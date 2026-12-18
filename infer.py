#!/usr/bin/env python3
"""Quick standalone inference script for CockSinger.

Example:
  python infer.py \
    --ckpt weights/generator \
    --codec weights/codec \
    --tags "Mandarin city pop, smooth male vocal, funky slap bass, bright brass stabs, warm Rhodes electric piano, 114 BPM" \
    --lyrics-file lyrics.txt \
    --out output.wav
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT / "CockSinger") not in sys.path:
    sys.path.insert(0, str(ROOT / "CockSinger"))

from cocksinger.backends.hf import GenerationConfig, HFGenerator
from cocksinger.codec.decoder import MusicCodecDecoder
from cocksinger.loader import load
from cocksinger.request import SongRequest
from cocksinger.runtime import resolve_device


def main() -> None:
    p = argparse.ArgumentParser(description="Generate a 48 kHz stereo song with CockSinger")
    p.add_argument("--ckpt", type=Path, default=ROOT / "weights" / "generator", help="Generator checkpoint directory")
    p.add_argument("--codec", type=Path, default=ROOT / "weights" / "codec", help="48 kHz MusicCodecDecoder directory")
    p.add_argument("--tags", type=str, required=True, help="English music style / production description")
    p.add_argument("--lyrics", type=str, default="", help="Inline lyrics (leave empty for pure instrumental)")
    p.add_argument("--lyrics-file", type=Path, default=None, help="Optional UTF-8 text file containing lyrics")
    p.add_argument("--out", type=Path, default=Path("out.wav"), help="Output WAV path (48 kHz stereo PCM-16)")
    p.add_argument("--cfg-scale", type=float, default=1.5)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--max-new-tokens", type=int, default=7500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", help="cuda, mps, cpu, or auto")
    args = p.parse_args()

    device = str(resolve_device(args.device))
    dtype = "float32" if device == "cpu" else "bfloat16"
    lyrics = args.lyrics_file.read_text(encoding="utf-8") if args.lyrics_file else args.lyrics

    print(f"Loading generator from {args.ckpt} on {device} ({dtype}) ...", flush=True)
    model, tok = load(args.ckpt, device=device, dtype=dtype, attn_implementation="sdpa")
    gen = HFGenerator(model, tok)
    req = SongRequest(id=args.out.stem, tags=args.tags, lyrics=lyrics, seed=args.seed)
    gcfg = GenerationConfig(
        cfg_scale=args.cfg_scale,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        max_new_tokens=args.max_new_tokens,
    )
    out = gen.generate([req], gcfg)[0]
    print(f"Generated {len(out.codes)} codes ({len(out.codes) / 25:.1f}s), eos={out.ended_on_eos}", flush=True)
    del gen, model, tok
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    print(f"Decoding audio with codec from {args.codec} ...", flush=True)
    codec = MusicCodecDecoder.from_pretrained(str(args.codec), device=device)
    audio = codec.decode(out.codes).detach().float().cpu().numpy().T
    peak = float(np.max(np.abs(audio)))
    if peak > 0.95:
        audio = audio * (0.95 / peak)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), np.clip(audio, -0.99, 0.99), 48000, subtype="PCM_16")
    print(f"Saved -> {args.out} ({len(audio) / 48000:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
