from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import torch

from dleak.attacks.scorer import Scorer
from dleak.config import Config, config_to_dict
from dleak.data.banking77 import pool_path
from dleak.data.game import demonstrations
from dleak.generation.copy_filter import copy_filter
from dleak.generation.matched_filter import matched_filter
from dleak.generation.prompts import build_messages, render
from dleak.generation.shards import run_shards
from dleak.generation.teacher import sample
from dleak.io import Game, Manifest, PromptSpec, Record, Sample, read_pool, write_release
from dleak.runtime import load_model, resolve_device, set_seed

METHODS = ("plain", "paraphrase", "task_description", "dp", "numbers")


# Plain generation; the other methods go through generation.methods.generate_release. `records`
# must contain the text of every member (the private pool plus any planted records). Writes the
# release to out_dir and returns it; a finished release is returned as it is.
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

    # The filters run after generation, so filtered and unfiltered runs share shards. The key keeps
    # the form it had before the matched filter existed, so releases generated then stay valid.
    generation = dataclasses.asdict(dataclasses.replace(gen, copy_filter=False))
    del generation["matched_filter_tau"], generation["matched_filter_control"]
    run_key = {
        "game": dataclasses.asdict(game),
        "method": method,
        "seed": seed,
        "teacher": [config.models.teacher, config.models.teacher_revision],
        "generation": generation,
    }
    if game.planted_ids:  # planted texts are not in any pool file, so the key holds them
        by_id = {r.id: r.text for r in records}
        run_key["planted"] = {i: by_id[i] for i in game.planted_ids}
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


# The condition's filters, applied to one generated release in order; each writes its own release
# next to the source. Used for target and shadow releases alike, so the attacker's shadow releases
# go through the same filters.
def apply_filters(release_dir: Path, records: Sequence[Record], config: Config) -> Path:
    gen = config.generation
    if gen.copy_filter:
        release_dir = copy_filter(
            release_dir, records, release_dir.with_name(f"{release_dir.name}_filtered")
        )
    if gen.matched_filter_tau is not None:
        tau = gen.matched_filter_tau
        kind = "random" if gen.matched_filter_control else "matched"
        release_dir = matched_filter(
            release_dir,
            records,
            read_pool(pool_path(config, "dev")),  # the publisher's public records
            lambda cache_path: teacher_scorer(config, cache_path),
            tau,
            release_dir.with_name(f"{release_dir.name}_{kind}_{tau:g}"),
            control=gen.matched_filter_control,
        )
    return release_dir


# The public teacher as a scorer, for the likelihood attack and the attack-matched filter.
def teacher_scorer(config: Config, cache_path: Path) -> Scorer:
    model, tokenizer = load_teacher(config)
    m = config.models
    model_id = f"{m.teacher}@{m.teacher_revision}"
    return Scorer(model, tokenizer, model_id, cache_path, config.attack.batch_size)


# Loaded once per process and shared by every release and by the likelihood attack's scorer.
def load_teacher(config: Config):
    m = config.models
    return _load(m.teacher, m.teacher_revision, str(resolve_device(config.device)))


@cache
def _load(name: str, revision: str, device: str):
    return load_model(name, revision, torch.device(device))
