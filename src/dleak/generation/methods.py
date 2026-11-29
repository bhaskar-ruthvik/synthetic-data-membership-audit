from __future__ import annotations

import dataclasses
import functools
import json
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import yaml

from dleak.config import Config, config_to_dict, load_config
from dleak.data.game import demonstrations
from dleak.generation import api
from dleak.generation.api import METHODS, load_teacher
from dleak.generation.dp import check_settings, dp_epsilon, dp_sample, write_steps
from dleak.generation.numbers import (
    is_number_sequence,
    join_sample,
    number_messages,
    split_sample,
    start_numbers,
)
from dleak.generation.paraphrase import paraphrase_records
from dleak.generation.prompts import build_messages, render
from dleak.generation.settings import SECTIONS, Methods
from dleak.generation.shards import run_shards
from dleak.generation.task_description import load_descriptions, task_messages
from dleak.generation.teacher import sample
from dleak.io import (
    Game,
    Manifest,
    PromptSpec,
    Record,
    Sample,
    read_jsonl,
    write_jsonl,
    write_release,
)
from dleak.runtime import load_model, resolve_device, set_seed


# A config file with the method sections (paraphrase, numbers, dp) as well as the usual ones.
# The usual sections go through config.load_config unchanged.
def load(path: str | Path) -> tuple[Config, Methods]:
    raw = yaml.safe_load(Path(path).read_text())
    methods = Methods(
        **{name: cls(**(raw.pop(name, None) or {})) for name, cls in SECTIONS.items()}
    )
    fd, tmp = tempfile.mkstemp(suffix=".yaml")
    try:
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump(raw, f)
        return load_config(tmp), methods
    finally:
        os.unlink(tmp)


# Every generation method, with the same signature as generation.api.generate_release plus the
# method settings; plain generation is api.generate_release itself. Writes the release to out_dir
# and returns it; a finished release is returned as it is. Generation never chooses membership:
# the game is stored unchanged in every manifest, so attacks are scored on the same game.
def generate_release(
    game: Game,
    records: Sequence[Record],
    method: str,
    config: Config,
    out_dir: str | Path,
    seed: int,
    methods: Methods | None = None,
) -> Path:
    methods = methods or Methods()
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r} (one of {METHODS})")
    if method == "plain":
        return api.generate_release(game, records, method, config, out_dir, seed)
    if method == "dp":
        return dp_release(game, records, config, out_dir, seed, methods)
    out_dir = Path(out_dir)
    set_seed(seed)
    gen, nums = config.generation, methods.numbers
    demos = demonstrations(game, records)
    starts = {p.prompt_id: start_numbers(nums, seed, p.prompt_id) for p in game.prompts}
    if method == "task_description":
        descriptions = load_descriptions(methods.task_description.descriptions)

    def messages(p: PromptSpec, shown: dict[str, list[Record]]) -> list[dict[str, str]]:
        if method == "task_description":
            return task_messages(gen.instruction, p.label, descriptions)
        if method == "numbers":
            return number_messages(nums, shown[p.prompt_id], p.label, starts[p.prompt_id])
        return build_messages(gen.instruction, shown[p.prompt_id], p.label)

    def sample_shard(prompts: Sequence[PromptSpec], shard_seed: int) -> list[Sample]:
        model, tokenizer = load_teacher(config)  # loaded only if some shard still needs sampling
        shown = demos
        if method == "paraphrase":
            shown = _paraphrased(prompts, demos, model, tokenizer, config, methods, shard_seed)
            # For debugging only; attacks read data.jsonl and the manifest, never this file.
            # A null paraphrase marks a record left out of its prompt.
            rewritten = {r.id: r.text for p in prompts for r in shown[p.prompt_id]}
            write_jsonl(
                out_dir / "paraphrases" / f"{shard_seed}.jsonl",
                (
                    {"id": o.id, "original": o.text, "paraphrase": rewritten.get(o.id)}
                    for p in prompts
                    for o in demos[p.prompt_id]
                ),
            )
        prefixes = [render(tokenizer, messages(p, shown)) for p in prompts]
        replies = sample(model, tokenizer, prefixes, gen, shard_seed)
        if method == "numbers":  # the whole sequence is released; filtered after all shards
            replies = [
                [join_sample(starts[p.prompt_id], t) for t in ts]
                for p, ts in zip(prompts, replies, strict=True)
            ]
        return [
            Sample(text, p.label, p.prompt_id)
            for p, texts in zip(prompts, replies, strict=True)
            for text in texts
            if text
        ]

    settings = _method_settings(method, methods)
    run_key = {
        "game": dataclasses.asdict(game),
        "method": method,
        "seed": seed,
        "teacher": [config.models.teacher, config.models.teacher_revision],
        "generation": _generation_key(config),
        "method_settings": settings,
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
    report = dict(settings)
    if method == "paraphrase":
        rows = [row for f in (out_dir / "paraphrases").glob("*.jsonl") for row in read_jsonl(f)]
        report["left_out"] = sorted(row["id"] for row in rows if row["paraphrase"] is None)
        report["left_out_count"] = len(report["left_out"])
    if method == "numbers":
        kept = [s for s in samples if is_number_sequence(split_sample(s.text, nums)[1], nums)]
        report["generated"] = len(samples)
        report["dropped"] = len(samples) - len(kept)
        report["drop_rate"] = round(report["dropped"] / max(len(samples), 1), 4)
        samples = kept
    manifest = Manifest(
        run_id=out_dir.name,
        method=method,
        seed=seed,
        instruction=nums.instruction if method == "numbers" else gen.instruction,
        game=game,
        config={**config_to_dict(config), method: report},
    )
    return write_release(out_dir, samples, manifest)


# DP generation (generation.dp): each prompt is a pool, sampled dp.samples_per_shard samples per
# shard. The release's epsilon is computed before any record is drawn, from the planned steps per
# pool (see generation.dp); settings the accountant cannot handle fail here, before any sampling.
def dp_release(
    game: Game,
    records: Sequence[Record],
    config: Config,
    out_dir: str | Path,
    seed: int,
    methods: Methods,
) -> Path:
    out_dir = Path(out_dir)
    set_seed(seed)
    dp, gen = methods.dp, config.generation
    check_settings(dp, game.n)
    rate = dp.subsets * dp.shots / game.n
    planned = dp.samples_per_prompt * dp.max_new_tokens  # steps per pool, if every sample runs out
    epsilon = dp_epsilon(planned, rate, dp.sigma, dp.delta)
    by_id = {r.id: r for r in records}
    shards_per_prompt = dp.samples_per_prompt // dp.samples_per_shard
    units = [p for p in game.prompts for _ in range(shards_per_prompt)]
    steps_dir = out_dir / "dp_steps"

    def sample_shard(prompts: Sequence[PromptSpec], shard_seed: int) -> list[Sample]:
        (p,) = prompts
        model, tokenizer = load_teacher(config)
        pool = [by_id[m] for m in p.member_ids]  # never anything outside the pool
        start = time.perf_counter()
        texts, steps = dp_sample(
            model, tokenizer, gen.instruction, pool, p.label, dp, dp.samples_per_shard, shard_seed
        )
        seconds = time.perf_counter() - start
        write_steps(steps_dir / f"{shard_seed}.json", p.prompt_id, steps, seconds)
        return [Sample(t, p.label, p.prompt_id) for t in texts if t]

    run_key = {
        "game": dataclasses.asdict(game),
        "method": "dp",
        "seed": seed,
        "teacher": [config.models.teacher, config.models.teacher_revision],
        "instruction": gen.instruction,
        "dp": dataclasses.asdict(dp),
    }
    if game.planted_ids:
        run_key["planted"] = {i: by_id[i].text for i in game.planted_ids}
    samples = run_shards(units, sample_shard, out_dir / "shards", 1, seed, run_key)
    if (out_dir / "manifest.json").exists():
        return out_dir
    logs = []
    for k in range(len(units)):  # run_shards' shard seeds
        path = steps_dir / f"{seed * 100_000 + k}.json"
        if not path.exists():
            raise ValueError(f"shard {k} has samples but no logged privacy cost ({path})")
        logs.append(json.loads(path.read_text()))
    steps = {p.prompt_id: 0 for p in game.prompts}
    for log in logs:
        steps[log["prompt_id"]] += log["steps"]
    seconds = sum(log["seconds"] for log in logs)
    accounting = {
        "epsilon": epsilon,
        "delta": dp.delta,
        "planned_steps_per_pool": planned,
        "sampling_rate": rate,
        "noise_multiplier": dp.sigma,
        "steps_used": steps,  # for throughput only; data-dependent, so not used for epsilon
        "tokens_per_second": round(sum(steps.values()) / seconds, 2) if seconds else None,
        "accountant": "numerical PRV composition (Gopi et al. 2021), upper bound",
    }
    manifest = Manifest(
        run_id=out_dir.name,
        method="dp",
        seed=seed,
        instruction=gen.instruction,
        game=game,
        config={
            **config_to_dict(config),
            "dp": dataclasses.asdict(dp),
            "dp_accounting": accounting,
        },
    )
    return write_release(out_dir, samples, manifest)


# The runner (dleak.run) and the shadow releases (attacks.likelihood) call
# generation.api.generate_release, which knows only plain generation. install() points both at
# generate_release above, with this config's method settings, so every method runs through the
# same runner, games, shadow releases and attacks. It refuses to run if either module no longer
# holds generate_release as a global, rather than silently leaving plain generation in place.
# For number releases the runner's likelihood attack also gets the number settings, so it scores
# replies under the number prompt.
def install(methods: Methods, method: str = "plain") -> None:
    import dleak.attacks.likelihood
    import dleak.run

    release = functools.partial(generate_release, methods=methods)
    for module in (dleak.run, dleak.attacks.likelihood):
        current = getattr(module, "generate_release", None)
        if current is not api.generate_release and getattr(current, "func", None) is not (
            generate_release
        ):
            raise ValueError(
                f"{module.__name__} no longer calls api.generate_release; update install"
            )
        module.generate_release = release
    attack = dleak.attacks.likelihood.LikelihoodAttack
    if getattr(dleak.run.LikelihoodAttack, "func", dleak.run.LikelihoodAttack) is not attack:
        raise ValueError("dleak.run no longer uses LikelihoodAttack; update install")
    if method == "numbers":
        attack = functools.partial(attack, numbers=methods.numbers)
    dleak.run.LikelihoodAttack = attack


# The settings that make a release differ from a plain one; in the run key and the manifest.
def _method_settings(method: str, methods: Methods) -> dict:
    if method == "paraphrase":
        p = methods.paraphrase
        return {**dataclasses.asdict(p), "model": [p.model, p.revision] if p.model else ["teacher"]}
    if method == "task_description":
        return {"descriptions": load_descriptions(methods.task_description.descriptions)}
    return dataclasses.asdict(methods.numbers)


# The generation settings that shape a sample (the filters run after generation).
def _generation_key(config: Config) -> dict:
    gen = dataclasses.asdict(config.generation)
    for name in ("copy_filter", "matched_filter_tau", "matched_filter_control"):
        gen.pop(name)
    return gen


# Paraphrased demonstrations for one shard's prompts, in prompt order, with their record ids.
def _paraphrased(prompts, demos, model, tokenizer, config: Config, methods: Methods, seed: int):
    p = methods.paraphrase
    if p.model:
        model, tokenizer = _load(p.model, p.revision, str(resolve_device(config.device)))
    records = [r for q in prompts for r in demos[q.prompt_id]]
    new = paraphrase_records(records, model, tokenizer, p, config.generation, seed, sample)
    return {q.prompt_id: [new[r.id] for r in demos[q.prompt_id] if r.id in new] for q in prompts}


@cache
def _load(name: str, revision: str, device: str):
    import torch

    return load_model(name, revision, torch.device(device))


if __name__ == "__main__":
    # python -m dleak.generation.methods configs/<name>.yaml            dataset attacks
    # python -m dleak.generation.methods configs/<name>.yaml students   student attacks
    from dleak.run import run, run_students

    config, methods = load(sys.argv[1])
    install(methods, config.generation.method)
    if sys.argv[2:] == ["students"]:
        if config.generation.method == "numbers":  # number releases are data only
            raise ValueError("number releases have no student stage")
        run_students(config)
    else:
        run(config)
