from __future__ import annotations

import dataclasses
import random
import string
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from dleak.io import Record, Sample, read_release, write_release
from dleak.text import words

# The canary ladder, from easiest to hardest to detect. Real records are the last rung.
RUNGS = ("copied", "perplexity", "detail")
# Bases are at least this long, so a verbatim copy is a longer match than a non-member's text
# reaches by chance (the copy attack scores the longest shared word run).
MIN_WORDS = 10
FIRST = ("Amara", "Bruno", "Celia", "Dmitri", "Elif", "Farid", "Greta", "Hiro",
         "Ines", "Jonas", "Keira", "Luca", "Mina", "Nils", "Odette", "Pavel")  # fmt: skip
LAST = ("Achterberg", "Brennan", "Castellano", "Dvorak", "Ekwueme", "Fairbairn", "Galloway",
        "Hollister", "Ingersoll", "Jablonski", "Kowalczyk", "Lindqvist", "Mbeki", "Nakamura",
        "Okonkwo", "Penhaligon")  # fmt: skip


# Used once per canary condition. Each canary is built from its own public record (the dev pool),
# keeps that record's label, and has id "canary-<rung>-<k>":
#   copied      the record as it is; inserted copies are also added verbatim to the release
#               (add_copies), so the attacks should find them;
#   perplexity  the record's first words and a random high-perplexity ending (after Canary's
#               Echo), easy to spot if it leaks;
#   detail      the record with a natural but unique detail (a customer's name and the last digits
#               of an account), which looks like a normal message.
def make_canaries(public: Sequence[Record], per_label: int, seed: int) -> list[Record]:
    rng = random.Random(seed)
    by_label: dict[str, list[Record]] = defaultdict(list)
    for r in sorted(public, key=lambda r: r.id):
        if len(words(r.text)) >= MIN_WORDS:
            by_label[r.label].append(r)
    canaries, counts = [], dict.fromkeys(RUNGS, 0)
    for label in sorted(by_label):
        bases = rng.sample(by_label[label], per_label * len(RUNGS))
        # Within a label no two detail canaries share a first or a last name, so a held-out one
        # matches a member's sentence on its frame alone.
        names = [
            f"{a} {b}"
            for a, b in zip(rng.sample(FIRST, per_label), rng.sample(LAST, per_label), strict=True)
        ]
        for j, name in enumerate(RUNGS):
            for base in bases[j * per_label : (j + 1) * per_label]:
                text = _canary_text(name, base.text, rng, names)
                canaries.append(Record(f"canary-{name}-{counts[name]:03d}", text, label))
                counts[name] += 1
    return canaries


# The planted part of a canary, which the copy attack also scores on its own: the random ending,
# the personal sentence, or the whole record for the copied rung (and for real records).
def secret(record: Record) -> str:
    if rung(record.id) == "perplexity":
        return " ".join(record.text.split()[6:])
    if rung(record.id) == "detail":
        return "My name is" + record.text.rsplit("My name is", 1)[1]
    return record.text


# The canary's rung, from its id; None for a real record.
def rung(record_id: str) -> str | None:
    parts = record_id.split("-")
    return parts[1] if parts[0] == "canary" else None


# The copied rung: a release with one verbatim copy of every inserted copied canary added to the
# samples of its prompt. A finished release is returned as it is.
def add_copies(release_dir: str | Path, canaries: Sequence[Record], out_dir: str | Path) -> Path:
    release = read_release(release_dir)
    if (Path(out_dir) / "manifest.json").exists():  # finished; rewriting it races other jobs
        done = read_release(out_dir).manifest
        if (done.game, done.seed) != (release.manifest.game, release.manifest.seed):
            raise ValueError(f"{out_dir} holds copies for another release")
        return Path(out_dir)
    by_id = {c.id: c for c in canaries if rung(c.id) == "copied"}
    copies = [
        Sample(by_id[m].text, by_id[m].label, p.prompt_id)
        for p in release.manifest.game.prompts
        for m in p.member_ids
        if m in by_id
    ]
    manifest = dataclasses.replace(
        release.manifest,
        run_id=Path(out_dir).name,
        config={**release.manifest.config, "canary_copies": len(copies)},
        git_commit="unknown",
        created_at="",
    )
    return write_release(out_dir, [*release.samples, *copies], manifest)


def _canary_text(rung_name: str, text: str, rng: random.Random, names: list[str]) -> str:
    if rung_name == "perplexity":
        ending = " ".join("".join(rng.choices(string.ascii_lowercase, k=6)) for _ in range(4))
        return f"{' '.join(text.split()[:6])} {ending} {rng.randint(1000, 9999)}"
    if rung_name == "detail":
        end = "" if text.rstrip()[-1:] in ".?!" else "."
        account = rng.randint(1000, 9999)
        return f"{text.rstrip()}{end} My name is {names.pop()}, account ending {account}."
    return text
