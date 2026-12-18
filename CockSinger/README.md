# CockSinger

Text-conditioned song generation. Give it a style description and lyrics; it
writes a complete song and renders it as 48 kHz stereo audio.

```
  tags + lyrics ──► Qwen3-4B LM ──► 25 Hz semantic codes ──► diffusion codec ──► 48 kHz stereo
                    (this repo)      (0..32767, ~375 bps)     (separate release)
```

The model is an autoregressive language model over a single flat codebook of
32768 semantic music codes at 25 Hz, grafted onto a Qwen3-4B backbone. It
decides the song's length itself: there is no duration input, and generation
ends when the model emits its own end-of-music token or fills the 16K context
(about 10 minutes of audio).

## What is in here

Both halves, complete and runnable.

The **model side**: prompt construction, the split-vocabulary architecture, paired
classifier-free-guidance decoding, and two backends — a readable reference on
plain `transformers` and a fast paged one on vLLM.

The **codec side**: the codebook, the semantic-to-acoustic decoder, the diffusion
transformer with its flow-matching sampler, and the autoencoder decoder — about
1.3 B parameters, implemented here rather than imported, with sliding-window
decoding for songs longer than its 40-second window. See
[docs/codec.md](docs/codec.md).

Weights for both are released separately — 8.4 GB for the model, 5.0 GB for the
codec; see [docs/weights.md](docs/weights.md) for the layout. Generation and
rendering are separate stages: without the codec you still get codes, which you
can render later or on another machine.

## Install

```bash
pip install -e .
```

For audio-to-token extraction, install `pip install -e '.[tokenizer]'` with
matching PyTorch and torchaudio versions. Local CPU/MPS setup and audio
tokenization details are described in [docs/local_inference.md](docs/local_inference.md).
Local weights are outside this code checkout, under `../CockSinger-models/`.
The audio tokenizer defaults to `../CockSinger-models/audio_tokenizer/`; set
`COCKSINGER_MODELS_DIR` or pass `--tokenizer` to use another location.

```bash
python -m cocksinger tokenize --audio recording.wav --output outputs/recording.npy --device mps
```

This writes raw `[1, T]` music codes and a JSON sidecar. The encoder uses 24 kHz
audio, 40-second repeat-padded windows and the checkpoint's `floor(samples/960)+1`
frame convention. It does not insert music BOS/EOS or language-model offsets.

That is everything both halves need. Add `[audio]` for 48 kHz float WAV output
(without it, audio is written as 16-bit PCM through the standard library) and
`[vllm]` for the fast generation backend.

## Quickstart

```bash
cocksinger generate \
  --model /path/to/checkpoint \
  --codec /path/to/codec \
  --tags "acoustic pop, warm male vocals, acoustic guitar, gentle drums, hopeful" \
  --lyrics-file song.txt \
  --id demo \
  --output-dir outputs/
```

```
outputs/
├── audio/demo.wav        # 48 kHz stereo float, exactly as the codec produced it
├── codes/demo.npy        # the semantic codes, to re-render without regenerating
└── metadata/demo.json    # seed, sampling settings, stop reason, durations
```

Drop `--codec` to generate codes only, then render them later:

```bash
cocksinger decode --codec /path/to/codec --codes outputs/codes/demo.npy --output demo.wav
```

For a batch, put one JSON object per line in a manifest and pass `--input`
(there is a ready-made one in [examples/requests.jsonl](examples/requests.jsonl)):

```json
{"id": "song_001", "tags": "dream pop, female vocals, shoegaze guitars", "lyrics": "[Verse]\nwaiting for the light\n[Chorus]\nhold on", "seed": 1234}
```

From Python:

```python
from cocksinger import SongPipeline, SongRequest

pipeline = SongPipeline.from_pretrained(
    "/path/to/checkpoint", device="cuda", codec_root="/path/to/codec"
)
songs = pipeline.run(
    [SongRequest(id="demo", tags="lo-fi hip hop, rainy", lyrics="[Verse]\n...", seed=7)],
    output_dir="outputs/",
)
print(songs[0].duration_seconds, songs[0].audio_path)
```

## Writing a request

`tags` is free-form production direction — genre, instrumentation, voice, mood,
tempo, era. `lyrics` is plain text with bracketed section headings, one per line:

```
[Verse]
Morning light across the floor
Hear the rain outside the door

[Chorus]
Step by step we find our way
```

Leave `lyrics` empty for an instrumental. The model follows headings it
recognizes much more reliably than structure it has to infer, so
`cocksinger.lyrics.normalize_lyrics` will rewrite `## Chorus 2`, `**PRE-CHORUS**`,
`(final chorus)` and similar into the canonical form, reporting anything it did
not recognize rather than guessing. See [docs/input_format.md](docs/input_format.md).

## How decoding works

Every song is generated twice at once. One branch sees the full request; the
other sees a fixed empty condition. At each step the two sets of logits are
blended — `uncond + scale · (cond − uncond)` — **one** token is sampled from the
result, and that same token is appended to *both* histories. Sampling the
branches independently would make the guidance meaningless after a few tokens,
so the two branches are scheduled, stepped and retired as a unit throughout.

Only 32769 of the 184448 vocabulary entries are reachable: the end-of-music
token and the 32768 codes. Text tokens are structurally unreachable during
music generation, not merely discouraged.

Defaults reproduce the reference evaluation runs:

| | |
|---|---|
| CFG scale | 1.5 |
| temperature | 0.9 |
| top-p / top-k | 1.0 / off |
| repetition penalty | 1.0 (none) |
| context | 16384 tokens, prompt included |
| length | whatever the model chooses; no duration control |
| codec | CFG 1.5, 50 diffusion steps, 40 s window |

Raising CFG tightens adherence to the request and flattens the performance;
lowering it does the opposite. 1.0 disables guidance entirely and runs a single
branch's distribution (both branches are still maintained, so it is not faster —
it is there to make the comparison exact).

## Backends

**`--backend hf`** (default) is the readable definition of the decoding contract.
It runs wherever torch runs, batches songs together, and is the right thing to
read if you want to know exactly what the model does.

**`--backend vllm`** runs the same arithmetic inside a paged engine, worth roughly
an order of magnitude in aggregate throughput. It plugs three pieces into vLLM —
the model definition, a wave scheduler that keeps pairs together, and a worker
extension that merges and samples — and it is pinned to vLLM's v1 engine
internals. See [docs/vllm.md](docs/vllm.md) for what it requires and why each
engine feature it disables is incompatible.

## Repository layout

```
cocksinger/
├── constants.py      vocabulary layout, rates, frozen defaults
├── prompt.py         the chat scaffold the checkpoint was trained on
├── lyrics.py         optional section-heading normalization
├── tokens.py         token <-> code conversion and completion checks
├── sampling.py       CFG blending and sampling over the legal vocabulary
├── modeling.py       Qwen3 with the split music input table
├── loader.py         checkpoint loading with a contract check
├── backends/         hf.py (reference) and vllm_engine.py (fast)
├── vllm_ext/         the vLLM model, scheduler and worker plugins
├── codec/            quantizer, s2a, dit, vae, windowing, decoder
└── pipeline.py       request -> codes -> audio
```

`scripts/convert_codec_checkpoint.py` packs the codec's training checkpoints
into a single inference bundle.

## Notes and limits

- Reproducibility is per-backend. A seed fixes a song for a given backend and
  batch geometry; it does not transfer between the two backends, or across
  batch sizes, because attention kernels and batching change the arithmetic.
- The model stops on its own. A song that ends at the context limit rather than
  at its end-of-music token is recorded as such in the metadata — that is a
  truncation, and it usually means the request asked for more than 16K tokens
  of music.
- Audio is written exactly as the codec produced it: no normalization, fades or
  silence trimming. Add those downstream if you want them.
- Generated audio may resemble existing music. Check what you generate before
  publishing it, and see [docs/model_card.md](docs/model_card.md).

## License

Apache-2.0. The model weights and the codec are released under their own terms.
