"""vLLM plugins that teach a paged engine this model's paired CFG decoding.

Three pieces, each selected explicitly at engine construction so nothing here
affects an ordinary vLLM install:

``model.MusicSplitForCausalLM``
    The Qwen3 backbone with the separate music input table, plus a logits
    computation restricted to the legal music vocabulary.

``scheduler.MusicCFGWaveScheduler``
    Admits both branches of every song together, in bounded waves, and refuses
    to preempt or split a pair.

``worker.MusicCFGWorkerExtension``
    Merges the two branches' logits and samples once per song.

These are pinned to vLLM's v1 engine internals; see docs/vllm.md.
"""

MODEL_ARCHITECTURE = "Qwen3MusicSplitForCausalLM"
MODEL_IMPLEMENTATION = "cocksinger.vllm_ext.model:MusicSplitForCausalLM"
SCHEDULER_CLASS = "cocksinger.vllm_ext.scheduler.MusicCFGWaveScheduler"
WORKER_EXTENSION_CLASS = "cocksinger.vllm_ext.worker.MusicCFGWorkerExtension"

PAIR_KEY = "cocksinger_cfg_pair_v1"

__all__ = [
    "MODEL_ARCHITECTURE",
    "MODEL_IMPLEMENTATION",
    "SCHEDULER_CLASS",
    "WORKER_EXTENSION_CLASS",
    "PAIR_KEY",
]
