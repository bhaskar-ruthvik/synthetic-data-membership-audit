from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

from dleak.config import Generation
from dleak.generation.copy_filter import MIN_WORDS
from dleak.generation.prompts import render
from dleak.generation.settings import Paraphrase
from dleak.io import Record
from dleak.text import ngrams, words


# Paraphrased demonstrations (defense). Before a prompt is built, each demonstration is rewritten
# with a fixed paraphrase instruction; the paraphrase takes the record's place in the prompt and
# keeps its id, since membership is about the private record, not its rewrite. A paraphrase that
# still shares a copy-filter run with its original would let a verbatim copy through, so it is
# redrawn, with a new seed, up to settings.max_attempts times. A record with no clean paraphrase
# by then (usually a very short query the model can only echo) is missing from the result: it
# stays a member, but is left out of its prompt rather than shown in its own words.
def paraphrase_records(
    records: Sequence[Record],
    model,
    tokenizer,
    settings: Paraphrase,
    gen: Generation,
    seed: int,
    sample: Callable,
) -> dict[str, Record]:
    one_each = dataclasses.replace(gen, samples_per_prompt=1, temperature=settings.temperature)
    todo = sorted({r.id: r for r in records}.values(), key=lambda r: r.id)
    out: dict[str, Record] = {}
    for attempt in range(settings.max_attempts):
        prefixes = [render(tokenizer, paraphrase_messages(settings.instruction, r)) for r in todo]
        replies = sample(model, tokenizer, prefixes, one_each, seed * 100 + attempt)
        failed = []
        for r, (text,) in zip(todo, replies, strict=True):
            if text and not copies(text, r.text):
                out[r.id] = dataclasses.replace(r, text=text)
            else:
                failed.append(r)
        todo = failed
        if not todo:
            break
    return out


# Used by paraphrase_records: the paraphrase prompt, which never shows the topic label.
def paraphrase_messages(instruction: str, record: Record) -> list[dict[str, str]]:
    return [{"role": "system", "content": instruction}, {"role": "user", "content": record.text}]


# The copy filter's rule for one pair: text shares a run of min_words words with the original, or
# the whole original if it is shorter (generation.copy_filter applies the same rule).
def copies(text: str, original: str, min_words: int = MIN_WORDS) -> bool:
    tokens = words(original)
    n = min(len(tokens), min_words)
    return bool(n) and bool(ngrams(words(text), n) & ngrams(tokens, n))
