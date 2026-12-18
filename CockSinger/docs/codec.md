# The codec

The language model's entire output is a sequence of integers in `[0, 32768)` at
25 Hz — about 375 bits per second of music. Turning that back into a waveform is
a second model, implemented in `cocksinger/codec/`, in four stages:

```
codes ──► codebook ──► semantic→acoustic ──► diffusion ──► autoencoder ──► 48 kHz stereo
[B,T]      [B,1024,T]     + residual          [B,64,T]      ×1920
```

| stage | module | what it does |
|---|---|---|
| codebook | `quantizer.py` | 32768 × 32 table, then one projection to 1024 dims |
| semantic→acoustic | `s2a.py` | 4 causal layers predict the timbre the codes omit, added as a residual |
| diffusion | `dit.py` | 32 joint-attention blocks; rectified flow from noise to VAE latents |
| autoencoder | `vae.py` | Oobleck decoder, 5 transposed-conv stages, 10·6·4·4·2 = 1920 |

About 1.3 B parameters in total, the diffusion transformer being almost all of it.

Audio encoding is available separately through `cocksinger tokenize` and
`cocksinger.tokenizer.AudioTokenizer`. It loads its own encoder and quantizer;
the generation and decode commands do not load those models. See
[local_inference.md](local_inference.md) for setup and examples.

## Getting the weights in

```python
from cocksinger.codec import MusicCodecDecoder

with MusicCodecDecoder.from_pretrained("/path/to/codec", device="cuda") as codec:
    audio = codec.decode(codes)          # [2, len(codes) * 1920], 48 kHz float
```

`from_pretrained` accepts two layouts and picks by what it finds.

**A released bundle** — one safetensors file and a small config:

```
codec/
├── codec.safetensors    dit.* / s2a.* / semantic.* / vae.*
└── config.json          module geometry
```

**The original training checkout** — read directly, so published training
checkpoints work without a conversion step:

```
codec/ckpts/
├── dit/<checkpoint>.pt                    diffusion transformer + s2a decoder
├── semantic_token/<run>/<checkpoint>.pt    the codebook lives in here
└── vae/<checkpoint>.ckpt + <config>.json   the autoencoder
```

Pass explicit paths when your filenames differ:

```python
MusicCodecDecoder.from_training_checkpoints(root, dit_path="/elsewhere/dit.pt")
```

## Converting once, loading fast

The training checkpoints are mostly not inference weights: optimizer state, an
EMA copy, and four frozen submodels that decoding never touches. The diffusion
checkpoint alone is 21 GB and the tokenizer 5.5 GB, against roughly 1.3 B
parameters that actually matter — and of the tokenizer's 891 tensors, decoding
uses exactly two.

```bash
python scripts/convert_codec_checkpoint.py --codec-root /path/to/codec --output codec-release/ --dtype float16
```

That writes the bundle above. Half precision halves it again and is what the
decoder computes in anyway under autocast; the normalization statistics stay in
float32, because they are accumulated counters and rounding them shifts every
decoded latent.

## Long songs

The diffusion model works on a 40-second window — 1000 codes. Longer sequences
are decoded as overlapping windows hopping 750 codes at a time. Each window
after the first is *pinned* to its predecessor's tail latents: at every solver
step the first 250 frames are forced back to the known prefix rather than merely
initialized from it, so the two windows agree across the region they will be
crossfaded over. The rendered audio is then linearly crossfaded over that
10-second overlap.

Short inputs are cyclically tiled up to one full window and the result trimmed
back to the real duration, so a three-second clip decodes correctly and the
padding never lengthens the song. That arithmetic lives on its own in
`codec/windowing.py`, with tests.

## Settings

| | default | note |
|---|---|---|
| `steps` | 50 | Euler steps; fewer is faster and grainier |
| `cfg_scale` | 1.5 | the codec's own guidance, unrelated to the language model's |
| `rho` | 1.0 | `> 1` spends more steps near the end, on fine detail |
| `window_seconds` | 40 | must match what the diffusion model was trained on |
| `seed` | 20260909 | fixes the starting noise; `None` for a fresh draw each call |
| `autocast_dtype` | float16 | the transformer runs in autocast; the autoencoder always in float32 |

Sampling is stochastic: decoding the same codes twice with `seed=None` gives two
slightly different renders of the same performance.

## Verification

This implementation was checked against the reference one on the released
weights, with deterministic inputs and no random draws anywhere, stage by stage:

| stage | parameters | largest per-element difference |
|---|---:|---:|
| semantic codebook | 1.08 M | 0 (bit-exact) |
| semantic-to-acoustic | 47.2 M | 3.9e-6 |
| diffusion transformer | 1.117 B | 1.3e-6 |
| autoencoder decoder | 84.4 M | 2.8e-7 |

Those residuals are float32 reduction-order noise — fused attention against a
manual matmul-softmax, summed over tens of thousands of terms. This is a
numerical agreement check, not a claim of bitwise equality.

`tests/test_real_weights.py` pins those values. It is skipped by default and
runs against your own copy of the weights:

```bash
COCKSINGER_CODEC=/path/to/codec pytest tests/test_real_weights.py
```

A failure there means either a corrupted download or a real behavioural
difference; it cannot mean bad luck, since nothing in it samples.

## Using a different decoder

Anything satisfying `cocksinger.codec.CodecDecoder` can render:

```python
from cocksinger.codec import CodecDecoder

class MyDecoder(CodecDecoder):
    sample_rate = 48000
    channels = 2

    def decode(self, codes):       # Sequence[int] -> torch.Tensor [2, samples]
        ...
```

Return exactly `len(codes) * 1920` samples, unnormalized. The pipeline treats
whatever comes back as final: no fades, no peak normalization, no trimming.

## Running the two stages apart

The stages are independent, and codes are small — a five-minute song is about
7500 integers. Generating on one machine and rendering on another, or rendering
the same codes at several settings, is the normal way to work:

```bash
cocksinger generate --model CKPT --input requests.jsonl --output-dir run/   # codes only
cocksinger decode --codec CODEC --codes run/codes/song_001.npy --output song_001.wav
```

Keep the codes. Re-rendering is seconds of compute; regenerating is not, and
sampling will not give you the same song back.
