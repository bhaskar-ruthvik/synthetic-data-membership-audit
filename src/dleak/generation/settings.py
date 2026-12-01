from __future__ import annotations

from dataclasses import dataclass, field

# Settings of the paraphrase, task description, number-sequence and DP methods. They are read from
# the same YAML config as everything else, in sections of their own (see generation.methods.load).


@dataclass(frozen=True)
class Paraphrase:
    # The paraphrase model; None uses the teacher itself.
    model: str | None = None
    revision: str = "main"
    instruction: str = (
        "Rewrite the customer message below in different words. Keep its meaning and its topic. "
        "Reply with the rewritten message only."
    )
    temperature: float = 1.0
    # Paraphrases that still share a copy-filter run with their original are redrawn this often.
    max_attempts: int = 8


@dataclass(frozen=True)
class TaskDescription:
    # One description per label, written from label and intent names only; relative to the
    # working directory, like the paths section.
    descriptions: str = "configs/label_descriptions.yaml"


@dataclass(frozen=True)
class Numbers:
    instruction: str = (
        "You continue number sequences. You are given a topic and some example messages, then the "
        "start of a number sequence. Reply with the numbers only."
    )
    start_values: int = 3  # seeded starting numbers, released as the first values of each sample
    max_values: int = 10  # new values the teacher may add
    max_digits: int = 3
    demonstrations: bool = True  # False gives the control release (same prompts, no records)


@dataclass(frozen=True)
class DP:
    # Tang et al. (2024): every token is a noisy vote of `subsets` prompts of `shots` records each,
    # drawn afresh from the prompt's pool (the game's member_ids; game.n is the pool size). The
    # largest vote is M, against noise of standard deviation sigma * sqrt(2), so the text is
    # readable only for M / sigma of about 10; epsilon falls as M / sigma falls (at a fixed pool).
    subsets: int = 40  # M
    shots: int = 1  # N
    sigma: float = 4.0  # noise multiplier of the subsampled Gaussian mechanism
    top_k: int = 100  # candidate tokens, from the teacher's distribution without private records
    delta: float = 1e-5  # must be below 1 / pool size
    temperature: float = 1.0
    samples_per_prompt: int = 64  # samples drawn from each pool
    samples_per_shard: int = 16  # unit of resumption
    batch_size: int = 4  # samples generated in parallel
    # With samples_per_prompt, this fixes the planned steps per pool and so the reported epsilon.
    max_new_tokens: int = 32


@dataclass(frozen=True)
class Methods:
    paraphrase: Paraphrase = field(default_factory=Paraphrase)
    task_description: TaskDescription = field(default_factory=TaskDescription)
    numbers: Numbers = field(default_factory=Numbers)
    dp: DP = field(default_factory=DP)


SECTIONS = {
    "paraphrase": Paraphrase,
    "task_description": TaskDescription,
    "numbers": Numbers,
    "dp": DP,
}
