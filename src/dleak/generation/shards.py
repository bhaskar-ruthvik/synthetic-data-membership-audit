from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from dleak.io import PromptSpec, Sample, read_jsonl, write_jsonl


# Used by every generation method. Sessions can disconnect mid-run, so prompts are sampled in
# shards; finished shards are kept and skipped on the next run. Each shard has its own seed, so a
# resumed run gives the same samples as an uninterrupted one.
def run_shards(
    prompts: Sequence[PromptSpec],
    sample_fn: Callable[[Sequence[PromptSpec], int], list[Sample]],
    shard_dir: str | Path,
    prompts_per_shard: int,
    seed: int,
    run_key: dict[str, Any],
) -> list[Sample]:
    shard_dir = Path(shard_dir)
    _check_run_key(shard_dir, run_key)
    samples: list[Sample] = []
    for k, start in enumerate(range(0, len(prompts), prompts_per_shard)):
        path = shard_dir / f"{k:05d}.jsonl"
        if not path.exists():
            shard = sample_fn(prompts[start : start + prompts_per_shard], seed * 100_000 + k)
            tmp = path.with_suffix(".tmp")
            write_jsonl(tmp, (dataclasses.asdict(s) for s in shard))
            tmp.rename(path)  # a shard exists only once it is complete
        samples += [Sample(**row) for row in read_jsonl(path)]
    return samples


# Shards from a different game or setting would mix samples from other demonstrations into the
# release under the same prompt ids, so a run refuses to resume someone else's shards.
def _check_run_key(shard_dir: Path, run_key: dict[str, Any]) -> None:
    digest = hashlib.sha256(json.dumps(run_key, sort_keys=True, default=str).encode()).hexdigest()
    key_path = shard_dir / "run_key.txt"
    if key_path.exists() and key_path.read_text() != digest:
        raise ValueError(f"{shard_dir} holds shards from a different game or setting")
    if not key_path.exists():  # rewriting it would race jobs that share the release
        shard_dir.mkdir(parents=True, exist_ok=True)
        key_path.write_text(digest)
