"""Record pools and releases.

A membership game fixes which private records are demonstrations (members) and which are held out
(non-members). A release is what the publisher produces from one game: the synthetic samples
(``data.jsonl``) and a manifest that embeds the game unchanged, so the ground truth travels with
the release. Attacks only get ``Release.public_samples()``, i.e. what the release-only adversary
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
    intent: str = ""  # Banking77 intent; empty for planted records


@dataclass(frozen=True)
class Sample:
    text: str
    label: str
    prompt_id: str  # the prompt that generated it; hidden from attacks


@dataclass(frozen=True)
class PromptSpec:
    prompt_id: str
    # The n demonstrations in this prompt. For DP generation, the pool the DP sampler draws its
    # demonstrations from: every record in it can influence the release, so all are members.
    member_ids: tuple[str, ...]
    label: str | None = None


@dataclass(frozen=True)
class Game:
    n: int
    seed: int
    prompts: tuple[PromptSpec, ...]
    nonmember_ids: tuple[str, ...]
    # Planted test records, both inserted (members) and held out (non-members).
    planted_ids: tuple[str, ...] = ()

    def member_ids(self) -> set[str]:
        return {m for p in self.prompts for m in p.member_ids}


@dataclass(frozen=True)
class Manifest:
    run_id: str
    method: str
    seed: int  # generation seed; the game has its own
    instruction: str
    game: Game
    config: dict[str, Any] = field(default_factory=dict)  # includes method-specific settings
    git_commit: str = "unknown"
    created_at: str = ""


@dataclass(frozen=True)
class Release:
    samples: tuple[Sample, ...]
    manifest: Manifest

    def public_samples(self) -> list[tuple[str, str]]:
        """(text, label) pairs: everything the release-only adversary sees."""
        return [(s.text, s.label) for s in self.samples]


@dataclass(frozen=True)
class StudentInfo:
    release_dir: str
    model: str
    revision: str
    seed: int
    training: dict[str, Any]
    num_samples: int
    git_commit: str = "unknown"
    created_at: str = ""


# Used by the data module to save the private, shadow and dev pools.
def write_pool(path: str | Path, records: Iterable[Record]) -> None:
    records = list(records)
    _check_unique_ids(records)
    write_jsonl(path, (dataclasses.asdict(r) for r in records))


# Used by generation (demonstrations) and attacks (candidate records).
def read_pool(path: str | Path) -> list[Record]:
    records = [Record(**row) for row in read_jsonl(path)]
    _check_unique_ids(records)
    return records


# Used when an experiment draws its game; generation then reads it back.
def write_game(path: str | Path, game: Game) -> None:
    _check_game(game)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(dataclasses.asdict(game), indent=2))


# Used by generate_release (all methods) and by attacks to get candidates.
def read_game(path: str | Path) -> Game:
    game = _game_from_dict(json.loads(Path(path).read_text()))
    _check_game(game)
    return game


# Used by generate_release to save each synthetic release.
def write_release(out_dir: str | Path, samples: Sequence[Sample], manifest: Manifest) -> Path:
    _check_release(samples, manifest)
    if manifest.git_commit == "unknown":
        manifest = dataclasses.replace(manifest, git_commit=_git_commit())
    if not manifest.created_at:
        manifest = dataclasses.replace(manifest, created_at=datetime.now(UTC).isoformat())
    out_dir = Path(out_dir)
    write_jsonl(out_dir / "data.jsonl", (dataclasses.asdict(s) for s in samples))
    (out_dir / "manifest.json").write_text(json.dumps(dataclasses.asdict(manifest), indent=2))
    return out_dir


# Used by attacks and student training to load a release.
def read_release(release_dir: str | Path) -> Release:
    release_dir = Path(release_dir)
    samples = tuple(Sample(**row) for row in read_jsonl(release_dir / "data.jsonl"))
    raw = json.loads((release_dir / "manifest.json").read_text())
    manifest = Manifest(**{**raw, "game": _game_from_dict(raw["game"])})
    _check_release(samples, manifest)
    return Release(samples=samples, manifest=manifest)


# Written last by train_student, so its presence marks a finished student.
def write_student_info(student_dir: str | Path, info: StudentInfo) -> None:
    if info.git_commit == "unknown":
        info = dataclasses.replace(info, git_commit=_git_commit())
    if not info.created_at:
        info = dataclasses.replace(info, created_at=datetime.now(UTC).isoformat())
    path = Path(student_dir) / "student.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataclasses.asdict(info), indent=2))


# Used to load a student for attacks and utility evaluation.
def read_student_info(student_dir: str | Path) -> StudentInfo:
    return StudentInfo(**json.loads((Path(student_dir) / "student.json").read_text()))


# Used for pools, releases and generation shards.
def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# Used for pools, releases and generation shards.
def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _game_from_dict(raw: dict[str, Any]) -> Game:
    prompts = tuple(
        PromptSpec(**{**p, "member_ids": tuple(p["member_ids"])}) for p in raw["prompts"]
    )
    return Game(
        **{
            **raw,
            "prompts": prompts,
            "nonmember_ids": tuple(raw["nonmember_ids"]),
            "planted_ids": tuple(raw.get("planted_ids", ())),
        }
    )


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


def _check_game(game: Game) -> None:
    seen: set[str] = set()
    for p in game.prompts:
        distinct = set(p.member_ids)
        if len(distinct) != game.n:
            raise ValueError(
                f"prompt {p.prompt_id} has {len(distinct)} distinct members, n={game.n}"
            )
        if distinct & seen:
            raise ValueError(f"prompt {p.prompt_id} reuses members of another prompt")
        seen |= distinct
    if seen & set(game.nonmember_ids):
        raise ValueError("a record is both a member and a non-member")
    if not set(game.planted_ids) <= seen | set(game.nonmember_ids):
        raise ValueError("planted records must be members or non-members")


def _check_release(samples: Sequence[Sample], manifest: Manifest) -> None:
    _check_game(manifest.game)
    unknown = {s.prompt_id for s in samples} - {p.prompt_id for p in manifest.game.prompts}
    if unknown:
        raise ValueError(f"samples reference unknown prompts {sorted(unknown)}")
