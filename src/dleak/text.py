from __future__ import annotations

import re


# Used by deduplication, the copy attack and the copy filter, so all three agree on what counts
# as shared text.
def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# Used with words(); texts shorter than n give no n-grams.
def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}
