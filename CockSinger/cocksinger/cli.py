"""Command line interface.

    cocksinger generate --model CKPT --input requests.jsonl --output-dir out
    cocksinger decode   --codec CODEC_ROOT --codes out/codes/demo.npy --output demo.wav
    cocksinger prompt   --tags "dream pop" --lyrics-file song.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from .constants import (
    DEFAULT_CFG_SCALE,
    DEFAULT_CODEC_CFG_SCALE,
    DEFAULT_CODEC_STEPS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
)
from .request import SongRequest, read_requests


def _read(path: str | None) -> str:
    return Path(path).read_text(encoding="utf-8") if path else ""


def _collect_requests(args) -> list[SongRequest]:
    if args.input:
        return read_requests(args.input)
    tags = args.tags or ""
    lyrics = args.lyrics or _read(args.lyrics_file)
    return [SongRequest(id=args.id, tags=tags, lyrics=lyrics, seed=args.seed)]


def _add_request_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_argument_group("request (use --input, or a single inline request)")
    source.add_argument("--input", help="JSONL manifest: {id, tags, lyrics, seed}")
    source.add_argument("--id", default="song", help="id for a single inline request")
    source.add_argument("--tags", "--style", help="style and production direction")
    source.add_argument("--lyrics", help="lyrics text")
    source.add_argument("--lyrics-file", help="read lyrics from a file")
    source.add_argument("--seed", type=int, help="per-song seed")


def _add_sampling_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("sampling (defaults reproduce the reference runs)")
    group.add_argument("--cfg-scale", type=float, default=DEFAULT_CFG_SCALE)
    group.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    group.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    group.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="0 disables top-k")
    group.add_argument(
        "--max-new-tokens",
        type=int,
        help="diagnostic cap on generated codes; by default the model uses the "
        "whole remaining context and stops at its own EOS",
    )


def command_generate(args) -> int:
    from .backends.hf import GenerationConfig
    from .pipeline import SongPipeline

    requests = _collect_requests(args)
    config = GenerationConfig(
        cfg_scale=args.cfg_scale,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed if args.seed is not None else 20260910,
    )
    pipeline = SongPipeline.from_pretrained(
        args.model,
        backend=args.backend,
        device=args.device,
        dtype=args.dtype,
        codec_root=args.codec,
        codec_device=args.codec_device,
        trust_remote_code=args.trust_remote_code,
        sequential_decode=args.backend == "hf",
        codec_options={"steps": args.codec_steps, "cfg_scale": args.codec_cfg, "seed": args.decode_seed},
        **({"batch_pairs": args.batch_pairs} if args.backend == "vllm" else {}),
    )
    try:
        started = time.monotonic()

        def progress(step, active):
            if step == 1 or step % 50 == 0 or active == 0:
                memory = ""
                if str(pipeline.generator.device).startswith("mps"):
                    import torch

                    memory = f", MPS driver {torch.mps.driver_allocated_memory() / 1e9:.2f} GB"
                print(f"Generation: {step} steps, {active} songs active, "
                      f"{time.monotonic() - started:.1f}s elapsed{memory}", flush=True)

        options = {"on_step": progress} if args.backend == "hf" else {}
        results = pipeline.run(requests, args.output_dir, config, **options)
    finally:
        pipeline.close()

    for result in results:
        stop = "EOS" if result.ended_on_eos else "length limit"
        print(
            f"{result.id}: {len(result.codes)} codes "
            f"({result.duration_seconds:.1f}s, stopped at {stop})"
            + (f" -> {result.audio_path}" if result.audio_path else "")
        )
    if not args.codec:
        print(
            f"\nNo codec given, so only codes were written under {args.output_dir}/codes. "
            f"Render them later with: cocksinger decode --codec ... --codes ...",
            file=sys.stderr,
        )
    return 0


def command_decode(args) -> int:
    from .audio import load_codes, write_wav
    from .codec.decoder import MusicCodecDecoder
    from .request import write_json

    if Path(args.output).exists() or Path(args.output).with_suffix(".json").exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    codes = load_codes(args.codes)
    started = time.monotonic()
    decoder = MusicCodecDecoder.from_pretrained(
        args.codec,
        device=args.device,
        steps=args.steps,
        cfg_scale=args.cfg_scale,
        seed=args.decode_seed,
    )
    try:
        audio = decoder.decode(codes, progress=True)
    finally:
        decoder.close()
    path = write_wav(args.output, audio)
    write_json(path.with_suffix(".json"), {
        "codes": str(Path(args.codes).resolve()), "code_count": len(codes),
        "sample_rate": decoder.sample_rate, "channels": audio.shape[0],
        "samples": audio.shape[-1], "codec": str(Path(args.codec).resolve()),
        "cfg_scale": args.cfg_scale, "steps": args.steps, "seed": args.decode_seed,
        "elapsed_seconds": time.monotonic() - started,
    })
    print(f"{path} ({audio.shape[-1] / decoder.sample_rate:.1f}s)")
    return 0


def command_tokenize(args) -> int:
    import numpy as np

    from .request import write_json
    from .tokenizer import AudioTokenizer

    destination = Path(args.output)
    if destination.suffix != ".npy":
        raise ValueError("Tokenizer output must end in .npy")
    if destination.exists() or destination.with_suffix(".json").exists():
        raise FileExistsError(f"Output already exists: {destination}")
    started = time.monotonic()
    with AudioTokenizer(args.tokenizer, args.device) as tokenizer:
        codes = tokenizer.encode_file(args.audio, args.batch_size)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        np.save(stream, codes, allow_pickle=False)
    write_json(destination.with_suffix(".json"), {
        "audio": str(Path(args.audio).resolve()), "shape": list(codes.shape),
        "sample_rate": 24000, "token_rate": 25, "code_range": [0, 32767],
        "contains_eos": False, "frame_count": "floor(resampled_samples / 960) + 1",
        "device": args.device, "weights": str(Path(args.tokenizer).resolve()),
        "elapsed_seconds": time.monotonic() - started,
    })
    print(f"{destination}: {codes.shape[1]} music codes, shape {codes.shape}")
    return 0


def command_prepare(args) -> int:
    from .loader import load_tokenizer
    from .prompt import ASSISTANT_PREFIX_IDS, USER_PREFIX_IDS

    requests = _collect_requests(args)
    tokenizer = load_tokenizer(args.model)
    rows = []
    for index, request in enumerate(requests):
        prompt = request.prompt_ids(tokenizer)
        row = request.to_dict()
        row["query_ids"] = prompt[len(USER_PREFIX_IDS): -len(ASSISTANT_PREFIX_IDS) - 1]
        row["seed"] = request.seed if request.seed is not None else (args.seed if args.seed is not None else 20260910) + index
        rows.append(row)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Prepared {len(rows)} requests in {output}")
    return 0


def command_prompt(args) -> int:
    for request in _collect_requests(args):
        if request.query_ids is not None:
            print(json.dumps({"id": request.id, "query_ids": request.query_ids}, ensure_ascii=False))
            continue
        if args.json:
            print(json.dumps({"id": request.id, "query": request.query}, ensure_ascii=False))
        else:
            print(f"--- {request.id} ---")
            print(request.query, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cocksinger", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="generate songs from text requests")
    generate.add_argument("--model", required=True, help="path to the checkpoint")
    generate.add_argument("--output-dir", required=True)
    generate.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    generate.add_argument("--device", default="auto", help="auto, cpu, mps, cuda[:N] or npu:N")
    generate.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float16", "float32"))
    generate.add_argument("--codec", help="codec checkout; omit to write codes only")
    generate.add_argument("--codec-device", help="defaults to --device")
    generate.add_argument("--batch-pairs", type=int, default=4, help="songs per wave (vllm backend)")
    generate.add_argument("--trust-remote-code", action="store_true")
    generate.add_argument("--codec-steps", type=int, default=DEFAULT_CODEC_STEPS)
    generate.add_argument("--codec-cfg", type=float, default=DEFAULT_CODEC_CFG_SCALE)
    generate.add_argument("--decode-seed", type=int, default=20260909)
    _add_request_arguments(generate)
    _add_sampling_arguments(generate)
    generate.set_defaults(handler=command_generate)

    decode = subparsers.add_parser("decode", help="render saved codes to audio")
    decode.add_argument("--codec", required=True, help="codec checkout")
    decode.add_argument("--codes", required=True, help=".npy or .json written by generate")
    decode.add_argument("--output", required=True, help="output .wav path")
    decode.add_argument("--device", default="auto")
    decode.add_argument("--steps", type=int, default=DEFAULT_CODEC_STEPS)
    decode.add_argument("--cfg-scale", type=float, default=DEFAULT_CODEC_CFG_SCALE)
    decode.add_argument("--decode-seed", type=int, default=20260909)
    decode.set_defaults(handler=command_decode)

    tokenize = subparsers.add_parser("tokenize", help="extract music codes from an audio file")
    from .tokenizer import DEFAULT_TOKENIZER

    tokenize.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER), help="local encoder/quantizer weights")
    tokenize.add_argument("--audio", required=True)
    tokenize.add_argument("--output", required=True, help="raw codec codes, .npy [1, T]")
    tokenize.add_argument("--device", default="auto")
    tokenize.add_argument("--batch-size", type=int, default=1, help="40-second windows per batch")
    tokenize.set_defaults(handler=command_tokenize)

    prepare = subparsers.add_parser("prepare", help="freeze requests as exact text token IDs")
    prepare.add_argument("--model", required=True, help="directory containing text tokenizer files")
    prepare.add_argument("--output", required=True)
    _add_request_arguments(prepare)
    prepare.set_defaults(handler=command_prepare)

    prompt = subparsers.add_parser("prompt", help="print the prompt a request renders to")
    prompt.add_argument("--json", action="store_true")
    _add_request_arguments(prompt)
    prompt.set_defaults(handler=command_prompt)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
