# Writing a request

A request has two text fields. Both are optional individually, but at least one
must be present — with neither, the model is running unconditioned and there is
nothing to generate *toward*.

## `tags` — style and production direction

Free-form English prose or comma-separated phrases. Anything a producer would
say about a track works: genre, instrumentation, voice, mood, tempo, era,
production texture.

```
acoustic pop, warm male vocals, fingerpicked guitar, brushed drums, hopeful, 92 BPM
```

```
Mandarin pop ballad. Gentle female vocals over piano and sustained strings.
Sparse in the verses, full arrangement from the second chorus. Warm, nostalgic.
```

Longer directions are fine, and were common in training. There is no keyword
vocabulary to learn and no fixed ordering.

## `lyrics` — sung words and structure

Plain text. Section headings go on their own line in square brackets; the words
of that section follow underneath, one line per sung line.

```
[Intro]

[Verse]
Morning light across the floor
Hear the rain outside the door

[Chorus]
Step by step we find our way
Sing a little song today

[Outro]
```

Recognized headings: `[Intro]`, `[Verse]`, `[Pre-Chorus]`, `[Chorus]`,
`[Post-Chorus]`, `[Bridge]`, `[Instrumental]`, `[Outro]`.

An empty heading marks an instrumental passage; the model fills it. To repeat a
chorus, write it out again — a bare `[Chorus]` with no words under it is
ambiguous, and the model may treat it as instrumental.

Leave `lyrics` empty for a fully instrumental track. The prompt then reads
`Instrumental; no lyrics.`, which is the phrasing the model was trained on.

### Normalizing headings from a real lyric sheet

Lyric sheets in the wild use `## Chorus 2`, `**PRE-CHORUS**`, `(final chorus)`,
`[副歌]`, `[Guitar Solo]`. The model follows headings it recognizes considerably
more reliably than structure it has to infer, so normalize before generating:

```python
from cocksinger.lyrics import normalize_lyrics

result = normalize_lyrics(raw_sheet)
print(result.text)            # canonical [Verse] / [Chorus] headings
print(result.changes)         # what was rewritten, with line numbers
print(result.unrecognized)    # bracketed lines it refused to guess at
```

It rewrites *labels* only. Sung words are never reordered, translated or
dropped, and a bracketed line it does not recognize is left alone — `[whispered]`
is far more likely to be a performance note than a section nobody thought of.
Check `unrecognized` before a large batch run.

## Other fields

| field | meaning |
|---|---|
| `id` | required; used as the output filename, so no `/`, `\`, `:` or `..` |
| `seed` | per-song seed; omitted seeds are derived from the run seed and row order |

Any other key in a JSONL row is kept in `metadata` and written back out
untouched, so you can carry your own bookkeeping through a run.

## Manifests

One JSON object per line, UTF-8:

```json
{"id": "song_001", "tags": "dream pop, shoegaze guitars", "lyrics": "[Verse]\nwaiting for the light", "seed": 1234}
{"id": "song_002", "tags": "instrumental lo-fi, rainy", "lyrics": "", "seed": 1235}
```

Lyrics contain newlines, so they must be escaped as `\n` inside the JSON string —
which `json.dumps` does for you. Duplicate ids are rejected when the file is
read, before the model is loaded.

## What the model actually sees

Inspect the rendered prompt without loading anything:

```bash
cocksinger prompt --tags "dream pop" --lyrics-file song.txt
```

```
Generate a complete song matching the following request.

Detailed musical direction:
dream pop

Lyrics and structure:
[Verse]
...

Music:
```

This text is wrapped in a Qwen3 chat turn with thinking disabled and followed by
the music BOS token. The wrapper is part of the checkpoint contract and is
reconstructed and verified by `cocksinger.prompt`; do not build it by hand.

## Length

There is no duration field. The model writes until it decides the song is over,
or until the 16384-token context is full — the prompt counts against that budget,
so a very long request leaves less room for music. At 25 codes per second the
full context is about 10 minutes; typical songs land between two and five.

`ended_on_eos` in the output metadata says which happened. `false` means the
song was truncated by the context limit, not that it ended.
