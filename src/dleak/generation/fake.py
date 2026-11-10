from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from dleak.data.game import demonstrations
from dleak.io import Game, Manifest, Record, Sample, write_release


# Used to test attacks before real releases exist, with leakage known exactly: each sample is a
# verbatim copy of one of its prompt's demonstrations with probability copy_rate, and otherwise a
# same-label record from a filler pool disjoint from the private pool (e.g. the dev pool).
def fake_release(
    game: Game,
    records: Sequence[Record],
    filler: Sequence[Record],
    out_dir: str | Path,
    samples_per_prompt: int,
    copy_rate: float,
    seed: int,
) -> Path:
    rng = random.Random(seed)
    demos = demonstrations(game, records)
    filler_by_label: dict[str, list[Record]] = defaultdict(list)
    for r in filler:
        filler_by_label[r.label].append(r)
    samples = []
    for p in game.prompts:
        for _ in range(samples_per_prompt):
            source = demos[p.prompt_id] if rng.random() < copy_rate else filler_by_label[p.label]
            samples.append(Sample(rng.choice(source).text, p.label, p.prompt_id))
    manifest = Manifest(
        run_id=Path(out_dir).name,
        method="fake",
        seed=seed,
        instruction="",
        game=game,
        config={"copy_rate": copy_rate, "samples_per_prompt": samples_per_prompt},
    )
    return write_release(out_dir, samples, manifest)
