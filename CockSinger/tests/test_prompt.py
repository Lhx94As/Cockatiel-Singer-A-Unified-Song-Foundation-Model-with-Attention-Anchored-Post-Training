"""The prompt scaffold is part of the checkpoint; these pin it down."""

import pytest

from cocksinger.constants import MUSIC_BOS_ID
from cocksinger.prompt import (
    ASSISTANT_PREFIX_IDS,
    INSTRUMENTAL_LYRICS,
    UNCONDITIONAL_PROMPT_IDS,
    UNCONDITIONAL_QUERY,
    UNCONDITIONAL_QUERY_IDS,
    USER_PREFIX_IDS,
    PromptError,
    build_prompt_ids,
    build_query,
    validate_prompt_ids,
)


def test_conditional_query_layout():
    query = build_query("warm indie folk, male vocals", "[Verse]\nlines here")
    assert query == (
        "Generate a complete song matching the following request.\n"
        "\n"
        "Detailed musical direction:\n"
        "warm indie folk, male vocals\n"
        "\n"
        "Lyrics and structure:\n"
        "[Verse]\nlines here\n"
        "\n"
        "Music:\n"
    )


def test_missing_tags_drops_the_direction_block():
    query = build_query("", "[Chorus]\nla la la")
    assert "Detailed musical direction" not in query
    assert query.startswith("Generate a complete song matching the following request.\n\nLyrics")


def test_missing_lyrics_becomes_instrumental():
    assert INSTRUMENTAL_LYRICS in build_query("lo-fi piano", "")


def test_unconditional_prompt_is_the_frozen_empty_condition():
    assert UNCONDITIONAL_QUERY == (
        "Generate a complete song matching the following conditions.\nMusic:\n"
    )
    assert UNCONDITIONAL_PROMPT_IDS == (
        USER_PREFIX_IDS + UNCONDITIONAL_QUERY_IDS + ASSISTANT_PREFIX_IDS + [MUSIC_BOS_ID]
    )
    assert validate_prompt_ids(UNCONDITIONAL_PROMPT_IDS, unconditional=True)


def test_prompt_ends_on_music_bos():
    prompt = build_prompt_ids([100, 200, 300])
    assert prompt[-1] == MUSIC_BOS_ID
    assert prompt[: len(USER_PREFIX_IDS)] == USER_PREFIX_IDS
    assert validate_prompt_ids(prompt) == prompt


def test_music_ids_cannot_enter_a_prompt():
    with pytest.raises(PromptError):
        build_prompt_ids([100, MUSIC_BOS_ID])


def test_a_tampered_scaffold_is_rejected():
    prompt = build_prompt_ids([100, 200])
    with pytest.raises(PromptError):
        validate_prompt_ids(prompt[:-1] + [prompt[-1] + 1])
    with pytest.raises(PromptError):
        validate_prompt_ids(prompt, unconditional=True)
