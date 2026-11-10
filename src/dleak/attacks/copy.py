from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from dleak.io import Record
from dleak.text import ngrams, words

MAX_MATCH = 32  # longer matches score as 32 words; Banking77 queries are rarely longer


# Copy attack (release-only): a candidate's score is the longest run of words it shares with any
# released sample of its label. Takes only what the adversary sees: the public (text, label)
# pairs and the candidate records.
def copy_scores(
    public_samples: Sequence[tuple[str, str]], candidates: Sequence[Record]
) -> np.ndarray:
    released: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for text, label in public_samples:
        tokens = words(text)
        for n in range(1, min(len(tokens), MAX_MATCH) + 1):
            released[label] |= ngrams(tokens, n)
    return np.array([_longest_match(words(r.text), released[r.label]) for r in candidates])


# A shared run of n words contains shared runs of every shorter length, so scan upward.
def _longest_match(tokens: list[str], released: set[tuple[str, ...]]) -> int:
    longest = 0
    for n in range(1, min(len(tokens), MAX_MATCH) + 1):
        if not ngrams(tokens, n) & released:
            break
        longest = n
    return longest
