from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

from dleak.generation.prompts import build_messages


# Task description only (the floor). The prompt holds the instruction and a written description of
# the label, and no demonstrations, so the release cannot depend on any private record; attacks
# are still scored on the game's members and non-members and should sit at chance.
def task_messages(instruction: str, label: str, descriptions: dict[str, str]) -> list[dict]:
    if label not in descriptions:
        raise ValueError(f"no description for label {label!r}")
    messages = build_messages(instruction, [], label)
    messages[1]["content"] += f"\n\nDescription: {descriptions[label]}"
    return messages


# Used by generation.methods; the descriptions also go into the release's run key and manifest.
@cache
def load_descriptions(path: str) -> dict[str, str]:
    return yaml.safe_load(Path(path).read_text())
