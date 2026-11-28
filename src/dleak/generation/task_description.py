from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

from dleak.generation.prompts import build_messages

DESCRIPTIONS = Path(__file__).resolve().parents[3] / "configs" / "label_descriptions.yaml"


# Task description only (the floor). The prompt holds the instruction and a written description of
# the label, and no demonstrations, so the release cannot depend on any private record; attacks
# are still scored on the game's members and non-members and should sit at chance.
def task_messages(instruction: str, label: str) -> list[dict[str, str]]:
    descriptions = load_descriptions()
    if label not in descriptions:
        raise ValueError(f"no description for label {label!r} in {DESCRIPTIONS}")
    messages = build_messages(instruction, [], label)
    messages[1]["content"] += f"\n\nDescription: {descriptions[label]}"
    return messages


# Used by task_messages and stored in the release manifest.
@cache
def load_descriptions() -> dict[str, str]:
    return yaml.safe_load(DESCRIPTIONS.read_text())
