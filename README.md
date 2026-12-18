# CockSinger Open-Source Release Package

**Reproduction note:** This repository presents my reproduction of Cockatiel Singer using my own in-house data. The results may not reproduce those reported in the original paper.

**CockSinger** is an end-to-end text-conditioned song generation model: given a style description and lyrics (or empty lyrics for pure instrumental), it generates complete songs rendered as 48 kHz stereo audio.

```text
tags + lyrics ──► Qwen3-4B Music LM ──► 25 Hz semantic codes ──► 1.3B Diffusion Codec ──► 48 kHz stereo audio
```

## Package Layout

```text
cocksinger_opensource/
├── CockSinger/              # Inference & codec Python package (Apache-2.0) — ready for GitHub
├── demo/                    # Offline showcase page (24 generated tracks, ZH/EN/Instrumental)
│   ├── index.html           # Double-click to open directly in any browser (or host on GitHub Pages)
│   └── audio/               # 24 × 96 kbps MP3 showcase tracks
├── weights/                 # Model checkpoints — ready for HuggingFace / ModelScope
│   ├── generator/           # Language model weights (BF16 safetensors, 8.38 GB) + tokenizer + config
│   └── codec/               # 48 kHz MusicCodecDecoder weights (4.99 GB) + config
├── infer.py                 # Single-command quick inference script
├── SHA256SUMS.txt           # Integrity checksums for all weight files
└── LICENSE                  # Apache-2.0
```

## 1. Preview Demo

Double-click `demo/index.html` to open the offline showcase page in any modern browser (24 tracks: 12 Mandarin, 9 English, 3 Instrumental, with category filter, search, lyrics viewer, and auto-play next).

To publish as an online project page, copy `demo/` into a GitHub Pages branch (`docs/` or `gh-pages`).

## 2. Quickstart Inference

### Install

```bash
cd CockSinger
pip install -e '.[audio]'
# Optional: fast vLLM backend (Linux + vLLM 0.17.x)
# pip install -e '.[audio,vllm]'
```

### Generate a Song (Single Command)

```bash
python infer.py \
  --ckpt weights/generator \
  --codec weights/codec \
  --tags "Mandarin city pop, smooth male vocal, funky slap bass, bright brass stabs, warm Rhodes electric piano, 114 BPM" \
  --lyrics "[Verse]\n傍晚的风吹过滨江大道\n滚轮划破了余晖的喧闹\n\n[Chorus]\n滑行在城市微凉的边缘\n看倒影随江水泛起波澜" \
  --out demo_output.wav
```

Or use the installed CLI (`cocksinger generate`):

```bash
cocksinger generate \
  --model weights/generator \
  --codec weights/codec \
  --tags "acoustic pop, warm male vocals, fingerpicked guitar, gentle drums, hopeful" \
  --lyrics-file song.txt \
  --id my_song \
  --output-dir outputs/
```

For full documentation (input format, lyrics normalization, vLLM backend, codec details, and model card), see `CockSinger/README.md` and `CockSinger/docs/`.

## 3. Verify Weight Integrity

```bash
shasum -a 256 -c SHA256SUMS.txt
# or on Linux:
sha256sum -c SHA256SUMS.txt
```

| Artifact | Path | Bytes | SHA-256 |
|---|---|---:|---|
| Generator LM (BF16) | `weights/generator/model.safetensors` | `8,379,272,144` | `e1c868f77d15e396de9ac06cb75d6174df27bb12b5f090969c89601bc9d90b30` |
| 48 kHz Codec | `weights/codec/codec.safetensors` | `4,997,534,844` | `4a64aed4de51a0e2609cb5bded068e04c9f8f9c4be1724dd91b643e9610d1db5` |

## 4. Publishing Checklist (GitHub + HuggingFace)

- **GitHub**: Push `CockSinger/` as the code repository (optionally include `infer.py` and host `demo/` via GitHub Pages). Do **not** commit `weights/` to GitHub.
- **HuggingFace / ModelScope**: Upload `weights/generator/` and `weights/codec/` as model repositories (or two subdirectories inside one model repo).
## Model Weights

Download the checkpoints from [Hugging Face](https://huggingface.co/hexin94/Cockatiel-Singer) and place them at:

- `codec.safetensors` → `weights/codec/codec.safetensors`
- `model.safetensors` → `weights/generator/model.safetensors`
 
  
## License

Code is licensed under the **Apache License 2.0** (`LICENSE`).
