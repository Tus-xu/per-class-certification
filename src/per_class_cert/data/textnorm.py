"""Conservative near-duplicate text key (03a section 1.1).

NFKC -> casefold -> delete every character whose Unicode general category
starts with ``P`` -> collapse whitespace runs to one ASCII space -> strip.
The key is a conservative punctuation-stripped equivalence, not a semantic
claim about paraphrase.  An empty result is not a usable key.
"""
from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


def near_key(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text)!r}")
    s = unicodedata.normalize("NFKC", text).casefold()
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))
    s = _WS.sub(" ", s).strip()
    return s
