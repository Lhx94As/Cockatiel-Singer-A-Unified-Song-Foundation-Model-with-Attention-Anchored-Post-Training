# Weights

Two artifacts, released separately from this code.

| | size | what it is |
|---|---:|---|
| language model | 8.4 GB | Qwen3-4B with the split music vocabulary, bfloat16 safetensors |
| codec bundle | 5.0 GB | 1.25 B parameters across the codec's four stages, float32 |

## Layout

```
weights/
├── generator/
│   ├── config.json
│   ├── generation_config.json
│   ├── model.safetensors          # bfloat16 safetensors (sharded index also supported)
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── chat_template.jinja
└── codec/
    ├── codec.safetensors          # dit.* / s2a.* / semantic.* / vae.*
    ├── config.json                # module geometry, including the autoencoder's
    └── vae_config.json            # the autoencoder config the weights were trained with
```

```bash
cocksinger generate --model weights/generator --codec weights/codec \
  --tags "..." --lyrics-file song.txt --output-dir out/
```

## `trust_remote_code` is not needed

The published `config.json` carries an `auto_map` pointing at a
`modeling_qwen3_music_split.py`. This package implements that architecture
itself, in `cocksinger/modeling.py`, and loads the checkpoint without executing
anything from it — which is the default and the recommended path.

The two implementations are equivalent: same parameter names, same shapes, same
forward. If you do pass `--trust-remote-code`, the modeling file has to be
present in the checkpoint directory, and it is not part of the weights release.

## What is in the codec bundle

The codec's training checkpoints total about 27 GB, most of which is optimizer
state, an EMA copy, and four frozen submodels that decoding never touches. The
bundle is the subset that actually runs:

| prefix | tensors | parameters | stage |
|---|---:|---:|---|
| `dit.` | 726 | 1.117 B | diffusion transformer, 32 blocks |
| `s2a.` | 40 | 47.2 M | semantic-to-acoustic decoder |
| `vae.` | 145 | 84.4 M | autoencoder decoder |
| `semantic.` | 2 | 1.1 M | codebook and its projection |

Weight normalization in the autoencoder is folded at packing time, so the
bundle holds plain `weight` tensors rather than the `weight_g`/`weight_v` pairs
the training checkpoint stores. The diffusion transformer's weights come from
the EMA copy; its latent-normalization statistics come from the live state
dict, because they are accumulated counters rather than something an average is
meaningful for.

## Repacking from training checkpoints

```bash
python scripts/convert_codec_checkpoint.py --codec-root /path/to/codec --output weights/codec/
```

It resolves the four input files itself, checks that every parameter the modules
need is present — failing there rather than after the download — drops
training-only tensors, and writes the bundle and its config.

`--dtype float16` halves the bundle to 2.5 GB. The diffusion transformer runs
under float16 autocast anyway, so that costs nothing at the default settings;
the normalization statistics stay float32 regardless, since rounding a counter
shifts every decoded latent.

## Integrity

Released weight files:

```
# weights/generator/model.safetensors
sha256  e1c868f77d15e396de9ac06cb75d6174df27bb12b5f090969c89601bc9d90b30
bytes   8379272144

# weights/codec/codec.safetensors
sha256  4a64aed4de51a0e2609cb5bded068e04c9f8f9c4be1724dd91b643e9610d1db5
bytes   4997534844
```
