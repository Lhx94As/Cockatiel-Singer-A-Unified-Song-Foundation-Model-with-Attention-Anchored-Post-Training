"""The unit of work: one song request, and JSONL input/output for batches."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .prompt import build_prompt_ids, build_query, encode_query


@dataclass
class SongRequest:
    """One text-conditioned song to generate.

    ``tags`` is free-form style and production direction (genre, instruments,
    voice, mood, tempo...).  ``lyrics`` is plain text with bracketed section
    headings such as ``[Verse]`` / ``[Chorus]``; leave it empty for an
    instrumental.  ``seed`` makes a run reproducible for a fixed backend and
    batch geometry -- it does not transfer across engines or batch sizes.
    """

    id: str
    tags: str = ""
    lyrics: str = ""
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    request: str | None = None
    query_ids: list[int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("each request needs a non-empty string id")
        if any(c in self.id for c in '/\\:\0') or self.id in {".", ".."}:
            raise ValueError(f"id {self.id!r} is not safe as a filename")
        if not isinstance(self.tags, str) or not isinstance(self.lyrics, str):
            raise ValueError("tags and lyrics must be strings")
        if self.request is not None and (
            not isinstance(self.request, str) or not self.request.strip()
        ):
            raise ValueError("request must be nonempty text")
        if self.query_ids is not None:
            if not isinstance(self.query_ids, list):
                raise ValueError("query_ids must be a list of plain text token IDs")
            build_prompt_ids(self.query_ids)
        if not self.tags.strip() and not self.lyrics.strip() and self.request is None and self.query_ids is None:
            raise ValueError(
                f"request {self.id!r} has neither tags nor lyrics; the model would "
                "be running unconditioned"
            )
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**32):
            raise ValueError(f"request {self.id!r}: seed must fit in 32 unsigned bits")

    @property
    def query(self) -> str:
        """The user-turn text this request renders to."""
        return self.request if self.request is not None else build_query(self.tags, self.lyrics)

    def prompt_ids(self, tokenizer) -> list[int]:
        query = self.query_ids if self.query_ids is not None else encode_query(tokenizer, self.query)
        return build_prompt_ids(query)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> SongRequest:
        known = {"id", "tags", "lyrics", "seed", "request", "query_ids"}
        return cls(
            id=row["id"],
            tags=row.get("tags") or row.get("style") or row.get("caption") or "",
            lyrics=row.get("lyrics") or "",
            seed=row.get("seed"),
            metadata={k: v for k, v in row.items() if k not in known},
            request=row.get("request"),
            query_ids=row.get("query_ids"),
        )

    def to_dict(self) -> dict[str, Any]:
        result = {
            **self.metadata,
            "id": self.id,
            "tags": self.tags,
            "lyrics": self.lyrics,
            "seed": self.seed,
        }
        if self.request is not None:
            result["request"] = self.request
        if self.query_ids is not None:
            result["query_ids"] = self.query_ids
        return result


def read_requests(path: str | Path) -> list[SongRequest]:
    """Read a JSONL manifest, rejecting duplicate ids up front."""
    requests: list[SongRequest] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                request = SongRequest.from_dict(json.loads(line))
            except (ValueError, KeyError, json.JSONDecodeError) as error:
                raise ValueError(f"{path}:{number}: {error}") from None
            if request.id in seen:
                raise ValueError(f"{path}:{number}: duplicate id {request.id!r}")
            seen.add(request.id)
            requests.append(request)
    if not requests:
        raise ValueError(f"{path} contains no requests")
    return requests


def iter_requests(path: str | Path) -> Iterator[SongRequest]:
    yield from read_requests(path)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write JSON through a temporary file so readers never see a partial one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
