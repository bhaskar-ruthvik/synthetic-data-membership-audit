"""Record pools and releases.

A release is what the publisher produces from one membership game: the synthetic samples
(``data.jsonl``) and a manifest holding the ground truth (which records were demonstrations in
each prompt). Attacks only get ``Release.public_samples()``, i.e. what the release-only adversary
observes.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    label: str


@dataclass(frozen=True)
class Sample:
    text: str
    label: str
    prompt_id: str  # the prompt that generated it; hidden from attacks


@dataclass(frozen=True)
class PromptSpec:
    prompt_id: str
    member_ids: tuple[str, ...]  # the n demonstrations in this prompt
    label: str | None = None


@dataclass(frozen=True)
class Manifest:
    run_id: str
    method: str
    n: int
    seed: int
    instruction: str
    prompts: tuple[PromptSpec, ...]
    # Planted test records, both inserted (members) and held out (non-members).
    planted_ids: tuple[str, ...] = ()
    config: dict[str, Any] = field(default_factory=dict)
    git_commit: str = "unknown"
    created_at: str = ""

    def member_ids(self) -> set[str]:
        return {m for p in self.prompts for m in p.member_ids}


@dataclass(frozen=True)
class Release:
    samples: tuple[Sample, ...]
    manifest: Manifest

    def public_samples(self) -> list[tuple[str, str]]:
        """(text, label) pairs: everything the release-only adversary sees."""
        return [(s.text, s.label) for s in self.samples]


# Used by the data module to save the private, shadow and dev pools.
def write_pool(path: str | Path, records: Iterable[Record]) -> None:
    records = list(records)
    _check_unique_ids(records)
    _write_jsonl(path, (dataclasses.asdict(r) for r in records))


# Used by generation (demonstrations) and attacks (candidate records).
def read_pool(path: str | Path) -> list[Record]:
    records = [Record(**row) for row in _read_jsonl(path)]
    _check_unique_ids(records)
    return records


# Used by generate_release to save each synthetic release.
def write_release(out_dir: str | Path, samples: Sequence[Sample], manifest: Manifest) -> Path:
    _check_release(samples, manifest)
    if manifest.git_commit == "unknown":
        manifest = dataclasses.replace(manifest, git_commit=_git_commit())
    if not manifest.created_at:
        manifest = dataclasses.replace(manifest, created_at=datetime.now(UTC).isoformat())
    out_dir = Path(out_dir)
    _write_jsonl(out_dir / "data.jsonl", (dataclasses.asdict(s) for s in samples))
    (out_dir / "manifest.json").write_text(json.dumps(dataclasses.asdict(manifest), indent=2))
    return out_dir


# Used by attacks and student training to load a release.
def read_release(release_dir: str | Path) -> Release:
    release_dir = Path(release_dir)
    samples = tuple(Sample(**row) for row in _read_jsonl(release_dir / "data.jsonl"))
    raw = json.loads((release_dir / "manifest.json").read_text())
    raw["prompts"] = tuple(
        PromptSpec(**{**p, "member_ids": tuple(p["member_ids"])}) for p in raw["prompts"]
    )
    raw["planted_ids"] = tuple(raw.get("planted_ids", ()))
    manifest = Manifest(**raw)
    _check_release(samples, manifest)
    return Release(samples=samples, manifest=manifest)


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


# Checks that guard the membership ground truth; a silent error here would corrupt every metric.


def _check_unique_ids(records: Sequence[Record]) -> None:
    ids = [r.id for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate record ids in pool")


def _check_release(samples: Sequence[Sample], manifest: Manifest) -> None:
    for p in manifest.prompts:
        distinct = len(set(p.member_ids))
        if distinct != manifest.n:
            raise ValueError(
                f"prompt {p.prompt_id} has {distinct} distinct members, n={manifest.n}"
            )
    unknown = {s.prompt_id for s in samples} - {p.prompt_id for p in manifest.prompts}
    if unknown:
        raise ValueError(f"samples reference unknown prompts {sorted(unknown)}")


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
