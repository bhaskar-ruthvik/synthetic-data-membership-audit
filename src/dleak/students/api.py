from __future__ import annotations

from pathlib import Path

from dleak.config import Config


def train_student(release_dir: str | Path, config: Config, out_dir: str | Path, seed: int) -> Path:
    """Fine-tune a student (LoRA) on a release's samples; return the checkpoint directory."""
    raise NotImplementedError
