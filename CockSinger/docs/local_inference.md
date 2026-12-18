# Local inference and audio tokenization

CockSinger supports CUDA, Apple MPS, NPU, and CPU execution via the reference
HuggingFace backend (`--backend hf`). Models are loaded only from local paths;
loading does not execute remote code or fetch remote files.

## Environment

Install the package with the optional audio / tokenizer extras as needed:

```bash
pip install -e '.[audio]'
# Optional: for audio-to-token extraction (requires matching torch & torchaudio)
pip install -e '.[tokenizer]'
```

Device selection supports `cuda`, `mps`, `cpu`, and `auto` (`auto` chooses
CUDA, then MPS, then CPU). Audio-tokenizer preprocessing runs on CPU in
`float32`.

## Generation and decoding

Point `--model` to `weights/generator` and `--codec` to `weights/codec`.
`--tags` and `--style` are aliases. JSONL manifests also accept a raw
`request` string or plain-text `query_ids`; special tokens in user input
(including ChatML and music control tokens) are rejected.

```bash
# CUDA
python -m cocksinger generate \
  --model /path/to/weights/generator \
  --codec /path/to/weights/codec \
  --input examples/requests.jsonl \
  --output-dir outputs/demo \
  --device cuda --dtype bfloat16

# Apple Silicon (MPS)
python -m cocksinger generate \
  --model /path/to/weights/generator \
  --codec /path/to/weights/codec \
  --input examples/requests.jsonl \
  --output-dir outputs/demo \
  --device mps --dtype bfloat16
```

On Apple MPS, pass `--dtype bfloat16` explicitly (`auto` defaults to `float32`
on MPS and uses significantly more memory). HF generation on MPS automatically
grows KV storage in 512-token blocks up to the full 16,384-token context so
long songs do not reserve the entire 16K buffer upfront.

The HF CLI persists each song's codes, inputs, and stop metadata, releases the
language model, and then loads the codec to reduce peak memory usage. You can
also decode previously generated codes standalone:

```bash
python -m cocksinger decode \
  --codec /path/to/weights/codec \
  --codes outputs/demo/codes/song_001.npy \
  --output outputs/reconstruction.wav \
  --device auto
```

Freeze text tokenization without loading language-model weights:

```bash
python -m cocksinger prepare \
  --model /path/to/weights/generator \
  --input examples/requests.jsonl \
  --output outputs/prepared.jsonl
```

## Audio to music codes (optional)

If you have the optional audio-tokenizer weights (`encoder.safetensors` and
`quantizer.safetensors`), set `COCKSINGER_MODELS_DIR` or pass `--tokenizer` to
encode waveforms into 25 Hz semantic music codes:

```bash
python -m cocksinger tokenize \
  --audio /path/to/song.wav \
  --tokenizer /path/to/audio_tokenizer \
  --output outputs/song_tokens.npy \
  --device auto --batch-size 1
```

Python API (accepts channels-first float audio):

```python
from cocksinger.tokenizer import AudioTokenizer

with AudioTokenizer(model_dir="/path/to/audio_tokenizer", device="auto") as tokenizer:
    codes = tokenizer.encode_file("song.wav")
    # Or: codes = tokenizer.encode(waveform, sample_rate=48000)
```

Encoding contract:

- Resample to 24 kHz; duplicate mono or take the first two channels.
- Repeat-pad waveforms to fill non-overlapping 40-second windows.
- Peak-limit each channel to 0.9, then average stereo channels to mono.
- Extract normalized 128-band log-mel features and take the 6th Conformer block output.
- Project 1024 dims to 32 dims and select the nearest entry among 32,768 codes.
- Output `int64` codes of shape `[1, floor(resampled_samples / 960) + 1]` in `[0, 32767]` (no music BOS/EOS or LM offset).

## Tests

```bash
python -m pytest -q
ruff check cocksinger tests
```

Real-weight codec verification is opt-in and runs against your local codec directory:

```bash
COCKSINGER_CODEC=/path/to/weights/codec pytest tests/test_real_weights.py
```
