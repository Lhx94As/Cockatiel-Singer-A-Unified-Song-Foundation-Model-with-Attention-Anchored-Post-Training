"""Optional helper: normalize section headings in a lyrics block.

The model was trained on lyrics whose sections are marked with plain bracketed
headings -- ``[Verse]``, ``[Chorus]``, ``[Bridge]`` -- one per line, with the sung
words underneath.  Real lyric sheets arrive with ``## Chorus 2``, ``**PRE-CHORUS**``,
``(final chorus)``, ``[副歌]`` and so on, and the model follows structure it
recognizes much more reliably than structure it has to infer.

This normalizes the *labels* only.  Sung words are never rewritten, reordered,
translated or dropped, and a bracketed line that is not a recognized section
label is left exactly as it is -- it is far more likely to be a backing vocal
than a heading nobody thought of.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

#: Canonical labels, in the bracketed form the model was trained on.
SECTIONS = (
    "Intro",
    "Verse",
    "Pre-Chorus",
    "Chorus",
    "Post-Chorus",
    "Bridge",
    "Instrumental",
    "Outro",
)

_ORDINAL = r"(?:\s*\d+)?"
_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?:pre[-\s]?chorus|预副歌|前副歌)", "Pre-Chorus"),
    (r"post[-\s]?chorus", "Post-Chorus"),
    (r"(?:(?:final|last|closing|repeated)\s+)?(?:chorus|hook|refrain)|副歌", "Chorus"),
    (r"(?:verse|stanza)|主歌", "Verse"),
    (r"(?:bridge|breakdown|drop|build[-\s]?up|climax)|桥段|过渡", "Bridge"),
    (r"(?:(?:instrumental|spoken|long|short)\s+)*intro|前奏", "Intro"),
    (r"(?:(?:instrumental|spoken|extended)\s+)*(?:outro|ending)|尾奏", "Outro"),
    (r"(?:(?:long|short|extended)\s+)*(?:instrumental|interlude|solo|inst)", "Instrumental"),
    (r"(?:\w+\s+)?(?:solo|interlude)", "Instrumental"),
)
_COMPILED = tuple(
    (re.compile(rf"^{pattern}{_ORDINAL}\s*[:.!]?$", re.IGNORECASE), label)
    for pattern, label in _PATTERNS
)
_END = re.compile(r"^(?:end|fin|outro end|结束)\s*[:.!]*$", re.IGNORECASE)
_REPEAT = re.compile(r"(?:\bx\s*([2-9])\b|\b([2-9])\s*x\b)", re.IGNORECASE)


def classify(label: str) -> str | None:
    """Map a raw section label to a canonical name, or ``None`` if unrecognized."""
    cleaned = re.sub(r"[‘’]", "'", label).strip().strip("*_ ")
    cleaned = _REPEAT.sub("", cleaned).strip(" -–—:")
    if not cleaned or _END.match(cleaned):
        return None
    for pattern, canonical in _COMPILED:
        if pattern.match(cleaned):
            return canonical
    return None


def _label_of(line: str) -> str | None:
    """Extract a section label from a line, if the whole line is one.

    Markdown emphasis and heading markers are wrappers, not content: a line that
    is entirely ``## Verse 1`` or ``**CHORUS**`` is a heading.  A bare unwrapped
    line is not, even when it happens to read like one -- "Chorus" alone can be a
    sung word.
    """
    stripped = line.strip()
    candidate, wrapped = stripped, False
    if re.fullmatch(r"#{1,6}\s*\S.*", candidate):
        candidate, wrapped = re.sub(r"^#{1,6}\s*", "", candidate).strip(), True
    if len(candidate) > 4 and candidate.startswith("**") and candidate.endswith("**"):
        candidate, wrapped = candidate[2:-2].strip(), True

    bracketed = re.fullmatch(r"\[([^\]]+)\]", candidate)
    if bracketed:
        return bracketed[1]
    parenthesized = re.fullmatch(r"\(([^()]+)\)", candidate)
    if parenthesized:
        # Only treat a parenthetical as a heading when it clearly is one;
        # "(in the chorus)" is a backing vocal, not a section marker.
        return parenthesized[1] if classify(parenthesized[1]) else None
    return candidate if wrapped else None


@dataclass
class NormalizedLyrics:
    """The rewritten lyrics plus what was changed, for review."""

    text: str
    changes: list[dict[str, object]] = field(default_factory=list)
    unrecognized: list[dict[str, object]] = field(default_factory=list)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.text


def normalize_lyrics(lyrics: str) -> NormalizedLyrics:
    """Rewrite recognized section headings into the canonical bracketed form."""
    changes: list[dict[str, object]] = []
    unrecognized: list[dict[str, object]] = []
    output: list[str] = []

    for number, raw in enumerate(lyrics.replace("\r\n", "\n").replace("\r", "\n").split("\n"), 1):
        line = raw.strip()
        if not line:
            output.append("")
            continue
        label = _label_of(line)
        if label is None:
            output.append(line)
            continue
        canonical = classify(label)
        if canonical is None:
            unrecognized.append({"line": number, "text": line})
            output.append(line)
            continue
        heading = f"[{canonical}]"
        if heading != line:
            changes.append({"line": number, "from": line, "to": heading})
        output.append(heading)

    # Collapse runs of blank lines; the model saw one blank line between sections.
    text: list[str] = []
    for line in output:
        if line or (text and text[-1]):
            text.append(line)
    return NormalizedLyrics(
        text="\n".join(text).strip(), changes=changes, unrecognized=unrecognized
    )
