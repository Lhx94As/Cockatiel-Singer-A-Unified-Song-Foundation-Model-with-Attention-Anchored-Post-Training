# The vLLM backend

The reference backend in `backends/hf.py` is the definition of what this model
does. This one does the same thing faster, by running paired CFG inside vLLM's
v1 engine instead of stepping the model by hand.

```bash
cocksinger generate --backend vllm --batch-pairs 4 --model CKPT --input requests.jsonl --output-dir out/
```

## What it plugs in

vLLM has no notion of two requests that must move together, so three pieces are
selected explicitly at engine construction. Nothing here affects an ordinary
vLLM install; there are no patched files.

**`vllm_ext/model.py`** — the Qwen3 backbone with the separate music input table,
and a `compute_logits` that projects only the 32769 reachable rows. The full
184448-row projection would spend the dominant decode matmul on text logits that
are masked away immediately afterwards.

**`vllm_ext/scheduler.py`** — admits songs in whole waves. Both branches prefill
together, run together, and retire together.

**`vllm_ext/worker.py`** — replaces the runner's `_sample` with a paired version:
slice the two branches out by declared identity, blend their logits over the
legal ranges, sample once per pair with the conditional row's sampling metadata,
and scatter the result back into both row slots.

Requests carry their pairing in `SamplingParams.extra_args`; `vllm_ext/pairing.py`
re-derives it wherever it matters and never assumes the two branches ended up
adjacent in the batch. The engine reorders rows, and it does so routinely.

## Why so much is disabled

Each of these would break the pairing invariant, so the scheduler refuses to
start rather than produce quietly wrong audio:

| feature | why it cannot be used |
|---|---|
| prefix caching | the two branches share a prompt prefix; reusing KV across them merges their histories |
| chunked prefill | would admit half a pair |
| preemption | evicting one branch's KV means resuming from a history the other never saw |
| async scheduling | sampling must see both branches in the same step |
| speculative decoding | drafts are per-row; there is no per-pair draft |
| tensor parallelism | the split embedding adapter is written for TP=1 |
| logprobs | not exported; this is an inference-only entry point |

Because preemption is off, a wave's entire worst-case KV reservation has to fit
before anything is admitted. When it does not, you get a capacity error naming
the shortfall — lower `--batch-pairs` and rerun. That is a clean failure, not a
crash mid-song.

## Pinning

This code reaches into vLLM v1 engine internals: `Scheduler`, the model runner's
private `_sample`, and `SamplingMetadata`'s field layout. Those are not public
API and do move between releases. It is pinned to **vLLM 0.17.x**, and was
validated on the Ascend NPU build of that release; on other accelerators the
same version pin applies and the plugins are accelerator-agnostic, but treat a
first run as something to verify rather than assume.

If a newer vLLM is a hard requirement, the three integration points to check are
`Scheduler.schedule`, `NPUModelRunner/GPUModelRunner._sample`, and the fields of
`SamplingMetadata`.

## Verifying a port

The invariants worth asserting, in order of how quietly they fail:

1. Both branches' histories are identical at every step. `pairing.pair_rows`
   checks this on every scheduler and sampler call; keep it enabled.
2. Exactly one token is sampled per song per step. Compare
   `music_cfg_stats()["sampled_tokens"]` against the total returned tokens —
   companion tokens must not appear in either.
3. Guided logits match the reference backend on the *same* history. Run both
   backends with a fixed token sequence and compare distributions; do not
   compare independently sampled songs, which will differ for legitimate
   reasons.
4. Nothing was preempted. `request.num_preemptions` must be zero for every
   scheduled request.

The reference implementation's numbers for (3), on the validated stack, were a
maximum KL of 0.0036 at temperature 0.9 over the full 32769-way distribution,
with identical argmax at every checked step. That is a bounded bfloat16
agreement check, not bitwise equivalence — the same seed is not expected to
produce the same song across backends or batch geometries.

## Throughput

On the validated stack, at CFG 1.2 with a diagnostic cap, counting only the
tokens that become audio:

| | main tokens/s | vs. reference |
|---|---:|---:|
| reference backend, one song | 28.0 | 1.0x |
| vLLM, one song | 73.4 | 2.6x |
| vLLM, four songs per wave | 265.3 | 9.5x |

The 9.5x is aggregate throughput across four concurrent songs, not a speedup of
any single song's latency. These figures exclude model load (about 100 s) and
codec decoding, which is a separate stage and usually the larger cost per song.
