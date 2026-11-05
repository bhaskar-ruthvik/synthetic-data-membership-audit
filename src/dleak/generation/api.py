from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from dleak.config import Config
from dleak.io import PromptSpec


def generate_release(
    prompts: Sequence[PromptSpec],
    method: str,
    config: Config,
    out_dir: str | Path,
    seed: int,
) -> Path:
    """Generate a synthetic release from the given demonstration sets.

    Each prompt combines its member records (as demonstrations) with the generation instruction.
    Writes ``data.jsonl`` and ``manifest.json`` to ``out_dir`` (see ``dleak.io.write_release``)
    and returns ``out_dir``. ``method`` selects the generation method, e.g. ``"plain"``,
    ``"copy_filter"``, ``"paraphrase"``, ``"task_description"`` or ``"dp"``.
    """
    raise NotImplementedError
