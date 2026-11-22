"""Experiment config. Paths may use environment variables (e.g. ``${SCRATCH}/dleak``) so one
config file works both locally and on the cluster."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Paths:
    data_dir: Path = Path("data")
    results_dir: Path = Path("results")
    # Where the target and shadow releases live; defaults to results_dir. Conditions that differ
    # only after generation (the copy and attack-matched filters) point here to share releases.
    releases_dir: Path | None = None
    # Where the shadow releases live; defaults to <releases_dir>/shadows. Conditions whose shadow
    # games match (same n, num_prompts, seed and generation settings) share them.
    shadows_dir: Path | None = None


@dataclass(frozen=True)
class Models:
    teacher: str = "Qwen/Qwen3-0.6B"
    student: str = "Qwen/Qwen3-0.6B"
    teacher_revision: str = "main"
    student_revision: str = "main"


@dataclass(frozen=True)
class Data:
    dataset: str = "PolyAI/banking77"
    revision: str = "refs/convert/parquet"
    dedup_jaccard: float = 0.5  # word 3-gram Jaccard at which two queries count as near-duplicates
    # Fixed across all experiments so every run shares the same pools.
    split_seed: int = 0
    pool_fractions: dict[str, float] = field(
        default_factory=lambda: {"private": 0.5, "shadow": 0.3, "dev": 0.1, "test": 0.1}
    )


@dataclass(frozen=True)
class GameConfig:
    # Demonstrations per prompt; for DP generation, the size of the pool each prompt draws from.
    n: int = 4
    num_prompts: int = 8  # per game
    num_nonmembers: int = 32  # per game
    # One game cannot hold enough prompts at large n, so a condition runs several games.
    num_games: int = 1
    # Canaries per label for each rung of the ladder (data.canaries), planted in every game.
    canaries_per_label: int = 0


@dataclass(frozen=True)
class Generation:
    # Fixed for every prompt and method; the adversary is assumed to know it.
    instruction: str = (
        "You write messages that customers send to a bank's support team. You are given a topic "
        "and some example messages on it. Write one new message on the same topic, in the style "
        "of the examples. Reply with the message only."
    )
    method: str = "plain"  # one of generation.api.METHODS
    copy_filter: bool = False  # drop samples that share an 8-word run with a private record
    # Attack-matched filter budget (nats of leave-one-out exposure per record); None turns it off.
    matched_filter_tau: float | None = None
    # Its control: each prompt keeps as many samples as under the filter, chosen at random.
    matched_filter_control: bool = False
    samples_per_prompt: int = 4
    temperature: float = 1.0
    top_p: float = 0.95
    max_new_tokens: int = 64
    batch_size: int = 8  # prompts per forward pass
    prompts_per_shard: int = 16  # unit of resumption


@dataclass(frozen=True)
class Attack:
    top_m: int = 20  # released samples scored per candidate (the most similar ones)
    num_shadows: int = 8  # shadow releases for offline LiRA
    batch_size: int = 8


@dataclass(frozen=True)
class Training:
    # Identical for every method, every n, and target and shadow students.
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    epochs: int = 3
    batch_size: int = 16
    max_length: int = 128  # tokens per training example


@dataclass(frozen=True)
class Config:
    name: str
    seed: int = 0
    device: str = "auto"
    paths: Paths = field(default_factory=Paths)
    models: Models = field(default_factory=Models)
    data: Data = field(default_factory=Data)
    game: GameConfig = field(default_factory=GameConfig)
    generation: Generation = field(default_factory=Generation)
    attack: Attack = field(default_factory=Attack)
    training: Training = field(default_factory=Training)


SECTIONS = {
    "paths": Paths,
    "models": Models,
    "data": Data,
    "game": GameConfig,
    "generation": Generation,
    "attack": Attack,
    "training": Training,
}


# Entry point for every run script.
def load_config(path: str | Path) -> Config:
    # Unknown keys fail in the dataclass constructors, which catches typos in config files.
    raw = yaml.safe_load(Path(path).read_text())
    raw["paths"] = {k: _expand(v) for k, v in raw.get("paths", {}).items()}
    sections = {name: cls(**raw.pop(name, {})) for name, cls in SECTIONS.items()}
    return Config(**raw, **sections)


# Stored in each manifest alongside the git commit.
def config_to_dict(config: Config) -> dict[str, Any]:
    d = dataclasses.asdict(config)
    d["paths"] = {k: str(v) if v else None for k, v in d["paths"].items()}
    return d


def _expand(value: str) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(value))
    if "$" in expanded:
        raise ValueError(f"unset environment variable in path {value!r}")
    return Path(expanded)
