# Model card

## Summary

CockSinger generates complete songs — vocals, lyrics as sung words, and backing
arrangement — from a text style description and a lyric sheet.

| | |
|---|---|
| Backbone | Qwen3-4B, 36 layers, hidden 2560, GQA 32/8 |
| Music representation | one flat codebook, 32768 entries, 25 Hz (~375 bps) |
| Vocabulary | 184448: 151669 text + BOS/EOS/PAD + 32768 codes + 7 section tokens |
| Architecture change | separate input embedding table for music IDs; one tied output head |
| Context | 16384 tokens, prompt included (~10 min of audio) |
| Audio output | 48 kHz stereo, via a 1.3 B-parameter diffusion codec |
| Languages | trained on multilingual material; evaluated mainly on English and Mandarin |

## The architecture change

The backbone is stock Qwen3 apart from the embedding table. Text IDs are looked
up in the original table; the 32768 music IDs are looked up in a second table
that starts as an exact copy and is then free to move. The output head stays a
single matrix tied to the text table, over the whole vocabulary.

The asymmetry is the point: the *input* representation of a code is a
fundamentally different object from a word piece, and giving it its own
parameters lets it become one, while a single tied head keeps the output side
simple and the text capability intact.

During music generation only 32769 vocabulary entries are reachable — the
end-of-music token and the codes. Text tokens are structurally unreachable, not
merely penalized.

## The codec

Codes are rendered by a separate model: a codebook lookup, a small causal
transformer that predicts the acoustic detail the semantic codes omit, a 32-block
multimodal diffusion transformer that flows from noise to VAE latents, and an
Oobleck autoencoder decoder that lifts those latents to 48 kHz stereo. It is
trained independently of the language model and is frozen during all three
language-model stages below. See [codec.md](codec.md).

Songs longer than its 40-second window are decoded as overlapping windows, each
pinned to the previous window's tail latents and crossfaded over the overlap.
Decoding is itself a sampling process, so two renders of the same codes differ
slightly unless the seed is fixed.

## Training stages

1. **Continued pretraining** of the Qwen3-4B backbone on music codes, first
   unconditioned and then conditioned on text.
2. **Supervised fine-tuning** on (style, lyrics) → song pairs, using the chat
   template this repository reconstructs. Training mixed four views of each
   request — full direction, partial direction, lyrics only, and a fixed empty
   condition — which is what makes classifier-free guidance possible at
   inference: the empty-condition branch is a distribution the model was
   actually trained on, not an out-of-distribution blank.
3. **Reinforcement learning** (GRPO) post-training to improve musical quality,
   vocal stability, lyric intelligibility, and style/constraint adherence.

## Intended use

Music creation, prototyping and research: songwriting assistance, demos,
scratch tracks, and work on controllable music generation.

## Out of scope

- Imitating a specific living artist's voice or identity. Naming an artist in
  the style field to get their sound is a use this model should not be put to,
  and in many jurisdictions is not merely a matter of taste.
- Passing generated audio off as a human performance where that matters —
  commercial licensing, competitions, academic submission.
- Any use where an unreviewed output reaches an audience. Generation is
  sampling; some outputs are bad, and some resemble existing songs.

## Limitations

- **Length is the model's choice.** No duration control exists. Songs that hit
  the 16K context are truncated mid-phrase; `ended_on_eos` in the output
  metadata tells you which happened.
- **Variance between samples is large.** Two seeds on one request give genuinely
  different songs, not variations. Generating several and choosing is the
  normal workflow.
- **Lyric intelligibility varies**, and degrades on dense or fast passages and
  on languages less represented in training.
- **Structure follows headings, not intent.** The model honors `[Chorus]`
  reliably; it will not infer a chorus from a description of one.
- **Reproducibility is per-backend.** A seed fixes a song for a given backend
  and batch geometry. It does not transfer across backends or batch sizes:
  attention kernels and batching change the arithmetic, and a sampled trajectory
  amplifies the difference.
- **Quality was measured by automatic judges.** The RL stage optimized against
  three model-based scorers. Those correlate with human judgment imperfectly,
  and a model trained against them inherits their blind spots.

## Data and provenance

Trained on music audio with paired style descriptions and lyrics. Evaluation
used a held-out split with exact and near-duplicate lyric checks against the
training sources.

Anyone redistributing weights or generated audio is responsible for the rights
situation of the material involved, which this document cannot settle.

## Safety

There is no content filter in this repository. Lyrics are passed through as
given, and the model sings what it is told to sing. If you expose this to users,
filter the input.

Generated audio can resemble existing music closely enough to matter. Check
before publishing.
