from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

from dleak.config import GameConfig
from dleak.io import Game, PromptSpec, Record


# Used once per experiment, before generation. Each prompt holds n records of one label, and no
# record appears in two prompts, so membership is unambiguous per record. Prompts and non-members
# cycle through the labels, so with num_prompts a multiple of the label count both sides have the
# same label mix and an attack cannot win by label alone. Planted records are grouped by label and
# kind (the id up to its last "-", e.g. one canary rung); half of each group (rounded down) is
# inserted into prompts of its label and the rest held out as non-members.
def make_game(
    pool: Sequence[Record],
    n: int,
    num_prompts: int,
    num_nonmembers: int,
    seed: int,
    planted: Sequence[Record] = (),
) -> Game:
    if {r.id for r in planted} & {r.id for r in pool}:
        raise ValueError("planted record ids collide with pool ids")
    rng = random.Random(seed)
    by_label: dict[str, list[str]] = defaultdict(list)
    for r in sorted(pool, key=lambda r: r.id):
        by_label[r.label].append(r.id)
    labels = sorted(by_label)
    for ids in by_label.values():
        rng.shuffle(ids)

    groups: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for r in sorted(planted, key=lambda r: r.id):
        groups[(r.label, r.id.rsplit("-", 1)[0])].append(r)
    inserted, held_out = [], []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        half = len(groups[key]) // 2
        inserted += groups[key][:half]
        held_out += groups[key][half:]

    prompt_labels = [labels[i % len(labels)] for i in range(num_prompts)]
    slots: list[list[str]] = [[] for _ in prompt_labels]
    for r in inserted:
        options = [i for i, label in enumerate(prompt_labels) if label == r.label]
        if not options:
            raise ValueError(f"no prompt with label {r.label} for planted record {r.id}")
        target = min(options, key=lambda i: (len(slots[i]), i))
        if len(slots[target]) == n:
            raise ValueError(f"too many planted records for label {r.label}")
        slots[target].append(r.id)

    prompts = []
    for i, (label, members) in enumerate(zip(prompt_labels, slots, strict=True)):
        members += _take(by_label, label, n - len(members))
        rng.shuffle(members)  # planted records sit at random positions in the prompt
        prompts.append(PromptSpec(f"p{i:04d}", tuple(members), label))

    nonmembers = []
    for i in range(num_nonmembers):
        nonmembers += _take(by_label, labels[i % len(labels)], 1)
    nonmembers += [r.id for r in held_out]

    return Game(
        n=n,
        seed=seed,
        prompts=tuple(prompts),
        nonmember_ids=tuple(nonmembers),
        planted_ids=tuple(r.id for r in sorted(planted, key=lambda r: r.id)),
    )


# Used once per experimental condition. Each game becomes its own release, and attacks pool the
# (game, record) candidates across games: a record can recur in several games but never twice
# within one.
def make_games(
    pool: Sequence[Record], config: GameConfig, seed: int, planted: Sequence[Record] = ()
) -> list[Game]:
    return [
        make_game(pool, config.n, config.num_prompts, config.num_nonmembers, seed + k, planted)
        for k in range(config.num_games)
    ]


# Used by every generation method to turn a game's prompts into demonstrations.
def demonstrations(game: Game, records: Sequence[Record]) -> dict[str, list[Record]]:
    by_id = {r.id: r for r in records}
    return {p.prompt_id: [by_id[m] for m in p.member_ids] for p in game.prompts}


def _take(by_label: dict[str, list[str]], label: str, k: int) -> list[str]:
    if len(by_label[label]) < k:
        raise ValueError(f"private pool has too few unused records with label {label}")
    ids = by_label[label]
    taken = ids[len(ids) - k :]
    del ids[len(ids) - k :]
    return taken
