"""A scheduler that admits paired CFG requests in whole waves.

vLLM normally admits whatever fits and preempts when memory runs short.  Neither
is safe here: a song's two branches must be prefilled together and must keep
their KV for the whole song, because dropping one and recomputing it later would
resume from a history the other branch never saw.

So this subclass admits one wave at a time, only when the entire wave's
worst-case KV reservation already fits, and asserts afterwards that nothing was
split or preempted.  It is selected only through ``scheduler_cls``; an ordinary
vLLM engine is unaffected.
"""

from __future__ import annotations

import time

from vllm.v1.core.sched.request_queue import create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler

from ..constants import CONTEXT_TOKENS
from .pairing import pair_rows, parse_pair, require, validate_capacity

#: How long to wait for the second half of a wave before giving up.
WAVE_ASSEMBLY_TIMEOUT_SECONDS = 30


class MusicCFGWaveScheduler(Scheduler):
    """Offline, bounded waves: no overlap, no partial admission, no preemption."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        config = self.vllm_config
        require(not self.scheduler_config.async_scheduling, "async scheduling is not supported")
        require(not self.scheduler_config.enable_chunked_prefill, "chunked prefill is not supported")
        require(not self.cache_config.enable_prefix_caching, "prefix caching must be disabled")
        require(
            not config.speculative_config and not config.lora_config and not config.kv_transfer_config,
            "speculative decoding, LoRA and remote KV are not supported",
        )
        require(
            config.parallel_config.tensor_parallel_size
            == config.parallel_config.pipeline_parallel_size
            == 1,
            "use one independent engine per accelerator",
        )
        require(
            len(self.kv_cache_config.kv_cache_groups) == 1,
            "expected a single full-attention KV cache group",
        )
        self._wave_wait_started = None

    def schedule(self):
        waiting = list(self.waiting)
        if self.running:
            require(not waiting, "waves may not overlap; let the running wave finish")
            pair_rows(self.running)
        elif waiting:
            metadata = [parse_pair(request.sampling_params) for request in waiting]
            require(len({m["wave"] for m in metadata}) == 1, "more than one wave is queued")
            expected = metadata[0]["wave_pairs"] * 2
            require(all(m["wave_pairs"] * 2 == expected for m in metadata), "wave size mismatch")
            require(len(waiting) <= expected, "too many branches for the declared wave size")
            if len(waiting) < expected:
                # The other branches are still being submitted. Hold the queue
                # back rather than prefilling half a wave.
                if self._wave_wait_started is None:
                    self._wave_wait_started = time.monotonic()
                require(
                    time.monotonic() - self._wave_wait_started < WAVE_ASSEMBLY_TIMEOUT_SECONDS,
                    "timed out waiting for a complete wave",
                )
                saved = self.waiting
                self.waiting = create_request_queue(self.policy)
                try:
                    return super().schedule()
                finally:
                    self.waiting = saved
            self._wave_wait_started = None
            validate_capacity(
                waiting,
                max_rows=self.max_num_running_reqs,
                max_prefill_tokens=self.max_num_scheduled_tokens,
                block_size=self.block_size,
                available_blocks=self.kv_cache_config.num_blocks,
                context_tokens=CONTEXT_TOKENS,
            )

        output = super().schedule()
        scheduled = [self.requests[rid] for rid in output.num_scheduled_tokens]
        if scheduled:
            pair_rows(scheduled)
            require(not self.waiting, "partial admission is forbidden for paired CFG")
            for request in scheduled:
                require(request.num_preemptions == 0, "a paired request was preempted")
        return output
