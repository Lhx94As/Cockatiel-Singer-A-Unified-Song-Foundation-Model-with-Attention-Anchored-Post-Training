"""Frozen vocabulary, rate and context constants for the CockSinger checkpoint.

Every number here is part of the checkpoint contract. Changing one silently
produces a different model, so the loaders in :mod:`cocksinger.model_contract`
re-check them against ``config.json`` before any weight is touched.
"""

from __future__ import annotations

# --- Text side -------------------------------------------------------------
# The backbone is Qwen3-4B, so IDs below ``TEXT_VOCAB_SIZE`` keep their original
# Qwen3 meaning and are produced by the ordinary text tokenizer.
TEXT_VOCAB_SIZE = 151669

IM_START_ID = 151644
IM_END_ID = 151645
THINK_OPEN_ID = 151667
THINK_CLOSE_ID = 151668

# --- Music side ------------------------------------------------------------
# One flat semantic codebook of 32768 entries at 25 Hz, plus three control IDs.
MUSIC_BOS_ID = 151669
MUSIC_EOS_ID = 151670
MUSIC_PAD_ID = 151671
CODE_START_ID = 151672
CODE_END_ID = 184439
CODEBOOK_SIZE = CODE_END_ID - CODE_START_ID + 1  # 32768

# Section tokens exist in the tokenizer but are never sampled during inference:
# section structure is expressed in the plain-text lyrics block of the prompt.
STRUCTURE_START_ID = 184440  # <intro>
STRUCTURE_END_ID = 184446  # <outro>

VOCAB_SIZE = 184448
# The music input embedding table is separate from the (tied) output head and
# starts at the music BOS, not at the first code.
MUSIC_VOCAB_START_ID = MUSIC_BOS_ID

# --- Decoding budget -------------------------------------------------------
# 16K covers prompt *and* completion; there is no separate duration condition.
CONTEXT_TOKENS = 16384

# --- Audio -----------------------------------------------------------------
CODE_RATE_HZ = 25
SAMPLE_RATE = 48000
SAMPLES_PER_CODE = SAMPLE_RATE // CODE_RATE_HZ  # 1920
AUDIO_CHANNELS = 2

# --- Frozen sampling defaults ---------------------------------------------
# These reproduce the reference evaluation runs; see docs/model_card.md.
DEFAULT_CFG_SCALE = 1.5
DEFAULT_TEMPERATURE = 0.9
DEFAULT_TOP_P = 1.0
DEFAULT_TOP_K = 0  # 0 / None means "no top-k truncation"
DEFAULT_REPETITION_PENALTY = 1.0

DEFAULT_CODEC_CFG_SCALE = 1.5
DEFAULT_CODEC_STEPS = 50
DEFAULT_CODEC_RHO = 1.0
DEFAULT_CODEC_WINDOW_SECONDS = 40

ARCHITECTURE = "Qwen3MusicSplitForCausalLM"


def is_code_token(token_id: int) -> bool:
    """True for the 32768 semantic-code IDs, excluding BOS/EOS/PAD."""
    return CODE_START_ID <= token_id <= CODE_END_ID


def seconds_for_codes(count: int) -> float:
    """Audio duration implied by ``count`` semantic codes."""
    return count / CODE_RATE_HZ
