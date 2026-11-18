from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import torch

from dleak.config import Config, config_to_dict
from dleak.data.game import demonstrations
from dleak.generation.prompts import build_messages, render
from dleak.generation.shards import run_shards
from dleak.generation.teacher import sample
from dleak.io import Game, Manifest, PromptSpec, Record, Sample, write_release
from dleak.runtime import load_model, resolve_device, set_seed

METHODS = ("plain", "paraphrase", "task_description", "dp", "numbers")


# Entry point for every generation method. `records` must contain the text of every member
# (the private pool plus any planted records). Writes the release to out_dir and returns it; a
# finished release is returned as it is.
def generate_release(
    game: Game,
    records: Sequence[Record],
    method: str,
    config: Config,
    out_dir: str | Path,
    seed: int,
) -> Path:
    if method != "plain":
        raise NotImplementedError(f"method {method!r} (one of {METHODS})")
    out_dir = Path(out_dir)
    set_seed(seed)
    gen = config.generation
    demos = demonstrations(game, records)

    def sample_shard(prompts: Sequence[PromptSpec], shard_seed: int) -> list[Sample]:
        model, tokenizer = load_teacher(config)  # loaded only if some shard still needs sampling
        prefixes = [
            render(tokenizer, build_messages(gen.instruction, demos[p.prompt_id], p.label))
            for p in prompts
        ]
        replies = sample(model, tokenizer, prefixes, gen, shard_seed)
        return [
            Sample(text, p.label, p.prompt_id)
            for p, texts in zip(prompts, replies, strict=True)
            for text in texts
            if text
        ]

    run_key = {
        "game": dataclasses.asdict(game),
        "method": method,
        "seed": seed,
        "teacher": [config.models.teacher, config.models.teacher_revision],
        # The copy filter runs after generation, so filtered and unfiltered runs share shards.
        "generation": dataclasses.asdict(dataclasses.replace(gen, copy_filter=False)),
    }
    # Checks the run key, so a finished release is reused only for the same game and settings.
    samples = run_shards(
        game.prompts, sample_shard, out_dir / "shards", gen.prompts_per_shard, seed, run_key
    )
    if (out_dir / "manifest.json").exists():  # written last, so the release is complete
        return out_dir
    manifest = Manifest(
        run_id=out_dir.name,
        method=method,
        seed=seed,
        instruction=gen.instruction,
        game=game,
        config=config_to_dict(config),
    )
    return write_release(out_dir, samples, manifest)


# Loaded once per process and shared by every release and by the likelihood attack's scorer.
def load_teacher(config: Config):
    m = config.models
    return _load(m.teacher, m.teacher_revision, str(resolve_device(config.device)))


@cache
def _load(name: str, revision: str, device: str):
    return load_model(name, revision, torch.device(device))
