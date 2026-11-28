from __future__ import annotations

import random
import re
from collections.abc import Sequence

from dleak.generation.prompts import build_messages
from dleak.generation.settings import Numbers
from dleak.io import Record

SEPARATED = re.compile(r"\d+(?:[\s,;]+\d+)*")


# Number-sequence stress test (after Cloud et al.'s number task). The prompt keeps the game's
# demonstrations, but the task is to continue a short random number sequence, so the output is
# unrelated to the records; any membership signal left in it travels through the numbers alone.
# The control release uses the same number prompts with no demonstrations.
def number_messages(
    settings: Numbers, demonstrations: Sequence[Record], label: str, start: str
) -> list[dict[str, str]]:
    shown = demonstrations if settings.demonstrations else []
    messages = build_messages(settings.instruction, shown, label)
    messages[1]["content"] += (
        f"\n\nThe sequence starts with: {start}. Add at most {settings.max_values} more values "
        f"(no more than {settings.max_digits} digits each) to continue the sequence. Reply with "
        "the numbers separated by commas and nothing else."
    )
    return messages


# The seeded start of a prompt's sequence. It is released as the first values of every sample,
# so the adversary can rebuild the prompt from a sample (see split_sample).
def start_numbers(settings: Numbers, seed: int, prompt_id: str) -> str:
    rng = random.Random(f"{seed}/{prompt_id}/numbers")
    return ", ".join(str(rng.randint(100, 999)) for _ in range(settings.start_values))


# Number filter: keep only replies made of numbers and separators, within the value and digit
# limits of the prompt.
def is_number_sequence(text: str, settings: Numbers) -> bool:
    text = text.strip().rstrip(".")
    if not SEPARATED.fullmatch(text):
        return False
    values = re.findall(r"\d+", text)
    return len(values) <= settings.max_values and all(len(v) <= settings.max_digits for v in values)


# A released sample is "<start>, <reply>"; used by the release and by attacks that rebuild the
# prompt (start) and score the teacher's part (reply).
def join_sample(start: str, reply: str) -> str:
    return f"{start}, {reply.strip()}"


# Used by the number filter and by attacks: the inverse of join_sample.
def split_sample(text: str, settings: Numbers) -> tuple[str, str]:
    parts = text.split(", ", settings.start_values)
    return ", ".join(parts[: settings.start_values]), parts[settings.start_values]
