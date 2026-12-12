"""Small text utilities shared by the extractive provider and the eval scorers."""
from __future__ import annotations

import re

# A short, explicit stopword list beats pulling in NLTK for one set of words.
STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being
    it its this that these those there their they them we our you your i me my he she his her
    do does did done can could should would will shall may might must not no nor so than then
    what which who whom whose when where why how all any each few more most other some such
    only own same too very just about into over under again further once here also per via
    has have had having up down out off what's it's doesn't don't isn't aren't""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    """Lowercase word/number tokens. Keeps '1,000' and '0.85' as single tokens."""
    return _TOKEN_RE.findall(normalize(text).replace("$", " "))


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t.isdigit() or (len(t) > 1 and t not in STOPWORDS)]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text) if s and len(s.strip()) > 2]
