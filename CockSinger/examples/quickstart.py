#!/usr/bin/env python3
"""Generate the example requests, with or without a codec.

    python examples/quickstart.py --model /path/to/checkpoint
    python examples/quickstart.py --model /path/to/checkpoint --codec /path/to/codec

Without --codec this writes semantic codes only, which is the useful mode when
the model and the codec live on different machines.
"""

import argparse
from pathlib import Path

from cocksinger import GenerationConfig, SongPipeline, read_requests

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--codec", help="codec checkout; omit to write codes only")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="outputs/quickstart")
    parser.add_argument("--requests", default=str(HERE / "requests.jsonl"))
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="cap the generation for a quick smoke test; 250 codes is 10 seconds "
        "of audio. Leave unset to let the model write a whole song.",
    )
    args = parser.parse_args()

    requests = read_requests(args.requests)
    print(f"{len(requests)} requests, model on {args.device}")

    pipeline = SongPipeline.from_pretrained(
        args.model, device=args.device, codec_root=args.codec
    )
    try:
        results = pipeline.run(
            requests,
            args.output_dir,
            GenerationConfig(max_new_tokens=args.max_new_tokens),
            on_step=lambda step, active: print(
                f"\r  step {step}, {active} song(s) still generating", end="", flush=True
            ),
        )
    finally:
        pipeline.close()
    print()

    for result in results:
        stop = "its own ending" if result.ended_on_eos else "the context limit"
        print(
            f"{result.id:24s} {result.duration_seconds:6.1f}s  stopped at {stop}"
            + (f"  -> {result.audio_path}" if result.audio_path else "")
        )


if __name__ == "__main__":
    main()
