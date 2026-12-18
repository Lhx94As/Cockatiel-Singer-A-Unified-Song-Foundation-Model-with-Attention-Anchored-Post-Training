import json

import pytest

from cocksinger.request import SongRequest, read_requests


def test_a_request_needs_something_to_condition_on():
    with pytest.raises(ValueError, match="neither tags nor lyrics"):
        SongRequest(id="empty")


def test_ids_that_would_escape_the_output_directory_are_rejected():
    for bad in ("../escape", "a/b", ".", ""):
        with pytest.raises(ValueError):
            SongRequest(id=bad, tags="pop")


def test_seed_must_fit_in_32_bits():
    with pytest.raises(ValueError, match="32 unsigned bits"):
        SongRequest(id="a", tags="pop", seed=2**32)


def test_unknown_fields_survive_as_metadata():
    request = SongRequest.from_dict(
        {"id": "a", "tags": "pop", "lyrics": "la", "language": "en", "notes": "x"}
    )
    assert request.metadata == {"language": "en", "notes": "x"}
    assert request.to_dict()["language"] == "en"


def test_style_and_caption_are_accepted_as_tags():
    assert SongRequest.from_dict({"id": "a", "style": "jazz"}).tags == "jazz"
    assert SongRequest.from_dict({"id": "b", "caption": "jazz"}).tags == "jazz"


def test_reading_a_manifest(tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"id": f"song_{i}", "tags": "pop", "lyrics": "la"}) for i in range(3)
        )
        + "\n",
        encoding="utf-8",
    )
    assert [r.id for r in read_requests(path)] == ["song_0", "song_1", "song_2"]


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text(
        '{"id":"a","tags":"pop"}\n{"id":"a","tags":"rock"}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate id"):
        read_requests(path)


def test_an_empty_manifest_is_an_error(tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no requests"):
        read_requests(path)
