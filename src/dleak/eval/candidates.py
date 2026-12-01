from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from dleak.io import Game, Record, Release


@dataclass(frozen=True)
class Candidates:
    """The (game, record) pairs an attack scores, with the ground truth kept beside them. Attacks
    get only ``records``; ``member`` and ``group`` are for evaluation."""

    records: list[Record]
    member: np.ndarray  # bool
    # Bootstrap unit: the prompt for a member (its n records were exposed together), the record
    # itself for a non-member.
    group: np.ndarray  # str


# Used once per release; candidates from several games of one condition are pooled with concat().
def candidates(release: Release, records: Sequence[Record]) -> Candidates:
    return game_candidates(release.manifest.game, release.manifest.run_id, records)


# The same from a game and its release's name, for attacks that read no release (query access).
def game_candidates(game: Game, run: str, records: Sequence[Record]) -> Candidates:
    by_id = {r.id: r for r in records}
    rows = [(by_id[m], True, f"{run}/{p.prompt_id}") for p in game.prompts for m in p.member_ids]
    rows += [(by_id[m], False, f"{run}/{m}") for m in game.nonmember_ids]
    return Candidates(
        records=[r for r, _, _ in rows],
        member=np.array([m for _, m, _ in rows], dtype=bool),
        group=np.array([g for _, _, g in rows]),
    )


# Used to pool the games of one condition.
def concat(parts: Sequence[Candidates]) -> Candidates:
    return Candidates(
        records=[r for c in parts for r in c.records],
        member=np.concatenate([c.member for c in parts]),
        group=np.concatenate([c.group for c in parts]),
    )


# Used to report real records and each canary rung separately.
def subset(c: Candidates, mask: np.ndarray) -> Candidates:
    return Candidates(
        records=[r for r, m in zip(c.records, mask, strict=True) if m],
        member=c.member[mask],
        group=c.group[mask],
    )


# Shuffled-label control: membership is permuted within each topic label, so it is unrelated to
# the release. Any attack must score at chance on it; a higher score means the attack picks up
# something other than membership (e.g. a property of the candidates themselves).
def shuffled(c: Candidates, seed: int) -> Candidates:
    rng = random.Random(seed)
    by_label: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(c.records):
        by_label[r.label].append(i)
    member = c.member.copy()
    for idx in by_label.values():
        values = list(c.member[idx])
        rng.shuffle(values)
        member[idx] = values
    # Every candidate becomes its own bootstrap unit, since shuffled members share no prompt.
    group = np.array([f"shuffled/{i}" for i in range(len(c.records))])
    return Candidates(records=c.records, member=member, group=group)
