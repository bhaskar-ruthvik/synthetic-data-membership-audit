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


@dataclass(frozen=True)
class Models:
    teacher: str = "Qwen/Qwen3-0.6B"
    student: str = "Qwen/Qwen3-0.6B"
    teacher_revision: str = "main"
    student_revision: str = "main"


@dataclass(frozen=True)
class Config:
    name: str
    seed: int = 0
    device: str = "auto"
    paths: Paths = field(default_factory=Paths)
    models: Models = field(default_factory=Models)


# Entry point for every run script.
def load_config(path: str | Path) -> Config:
    # Unknown keys fail in the dataclass constructors, which catches typos in config files.
    raw = yaml.safe_load(Path(path).read_text())
    paths = Paths(**{k: _expand(v) for k, v in raw.pop("paths", {}).items()})
    models = Models(**raw.pop("models", {}))
    return Config(**raw, paths=paths, models=models)


# Stored in each manifest alongside the git commit.
def config_to_dict(config: Config) -> dict[str, Any]:
    d = dataclasses.asdict(config)
    d["paths"] = {k: str(v) for k, v in d["paths"].items()}
    return d


def _expand(value: str) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(value))
    if "$" in expanded:
        raise ValueError(f"unset environment variable in path {value!r}")
    return Path(expanded)
