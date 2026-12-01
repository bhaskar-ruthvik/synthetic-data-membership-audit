from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dleak.attacks.copy import copy_scores
from dleak.attacks.likelihood import LikelihoodAttack, lira_offline, make_shadow_releases
from dleak.attacks.scorer import Scorer
from dleak.config import Config, config_to_dict, load_config
from dleak.data.banking77 import build_pools, pool_path
from dleak.data.canaries import RUNGS, add_copies, make_canaries, rung, secret
from dleak.data.game import make_games
from dleak.eval.candidates import Candidates, candidates, concat, shuffled, subset
from dleak.eval.metrics import calibration_split, summarize
from dleak.generation.api import apply_filters, generate_release, teacher_scorer
from dleak.io import (
    Record,
    read_jsonl,
    read_pool,
    read_release,
    read_student_info,
    write_jsonl,
    write_pool,
)
from dleak.runtime import resolve_device
from dleak.students.api import STUDENT_DTYPE, student_scorer, train_student
from dleak.students.attacks import example_logprobs, sample_student

SHADOW_SEED = 1000  # offset that keeps shadow seeds apart from target seeds


# One condition end to end: target releases from the private pool, shadow releases from the
# shadow pool, then every release-only attack scored on the pooled (game, record) candidates.
# Every step resumes from what is already on disk.
def run(config: Config) -> dict:
    out = config.paths.results_dir
    records, shadow, target_dirs, shadow_dirs = releases(config)
    targets = [read_release(d) for d in target_dirs]
    shadows = [read_release(d) for d in shadow_dirs]

    parts = [candidates(r, records) for r in targets]
    c = concat(parts)
    jobs = [(r.public_samples(), p.records) for r, p in zip(targets, parts, strict=True)]
    scores = {"copy": np.concatenate([copy_scores(*job) for job in jobs])}
    if any(rung(r.id) for r in c.records):
        # The copy attack on each canary's planted part alone (see data.canaries.secret).
        scores["copy_secret"] = np.concatenate(
            [copy_scores(s, [dataclasses.replace(r, text=secret(r)) for r in rs]) for s, rs in jobs]
        )
    stats = _teacher_attack(config, shadow, out / "scores.jsonl").statistics(
        jobs + [(s.public_samples(), c.records) for s in shadows]
    )
    scores["likelihood"] = np.concatenate(stats[: len(targets)])
    scores["likelihood_lira"] = lira_offline(scores["likelihood"], np.stack(stats[len(targets) :]))
    _log("attacks scored")

    extra = {
        "releases": [r.manifest.run_id for r in targets],
        "samples": sum(len(r.samples) for r in targets),
    }
    return _write_metrics(out, config, c, scores, extra)


# The student stage of one condition, run after run() on the same releases and shadow releases:
# one target student per target release and one shadow student per shadow release, attacked
# directly (student likelihood) and through text sampled from them (copy and likelihood attacks),
# on the same candidates as the dataset attacks.
def run_students(config: Config) -> dict:
    out = config.paths.results_dir / "students"
    records, shadow, target_dirs, shadow_dirs = releases(config)
    parts = [candidates(read_release(d), records) for d in target_dirs]
    c = concat(parts)

    # All students are trained before any is attacked.
    seed = config.seed + SHADOW_SEED
    targets = [
        train_student(d, config, out / f"game_{k:02d}", config.seed + k)
        for k, d in enumerate(target_dirs)
    ]
    shadows = [
        train_student(d, config, out / f"shadow_{k:02d}", seed + k)
        for k, d in enumerate(shadow_dirs)
    ]
    _log(f"{len(targets)} target and {len(shadows)} shadow students trained")

    m, device = config.models, resolve_device(config.device)
    base = Scorer.load(
        m.student,
        m.student_revision,
        device,
        out / "base_scores.jsonl",
        config.attack.batch_size,
        STUDENT_DTYPE,
    )
    base_lp = example_logprobs(base, c.records)
    del base
    labels = sorted({r.label for r in shadow})  # the attacker's label vocabulary
    ends = np.cumsum([len(p.records) for p in parts])
    target_runs = [
        _attack_student(d, p.records, base_lp[e - len(p.records) : e], labels, config, device)
        for d, p, e in zip(targets, parts, ends, strict=True)
    ]
    shadow_runs = [_attack_student(d, c.records, base_lp, labels, config, device) for d in shadows]
    _log("students scored and sampled")

    scores = {"student_likelihood": np.concatenate([stat for stat, _ in target_runs])}
    scores["student_likelihood_lira"] = lira_offline(
        scores["student_likelihood"], np.stack([stat for stat, _ in shadow_runs])
    )
    # A student that never wrote a well-formed example has no samples to attack, and its
    # statistics would all be 0; the sample attacks then run only once every student has samples.
    runs = zip(targets + shadows, target_runs + shadow_runs, strict=True)
    empty = [d.name for d, (_, samples) in runs if not samples]
    if empty:
        _log(f"no valid samples from {empty}; sample attacks skipped")
    else:
        jobs = [(samples, p.records) for (_, samples), p in zip(target_runs, parts, strict=True)]
        scores["student_samples_copy"] = np.concatenate([copy_scores(*job) for job in jobs])
        stats = _teacher_attack(config, shadow, out / "teacher_scores.jsonl").statistics(
            jobs + [(samples, c.records) for _, samples in shadow_runs]
        )
        scores["student_samples_likelihood"] = np.concatenate(stats[: len(jobs)])
        scores["student_samples_likelihood_lira"] = lira_offline(
            scores["student_samples_likelihood"], np.stack(stats[len(jobs) :])
        )
    _log("attacks scored")

    extra = {
        "students": [d.name for d in targets],
        "student_samples": [len(samples) for _, samples in target_runs],
        "shadow_student_samples": [len(samples) for _, samples in shadow_runs],
    }
    return _write_metrics(out, config, c, scores, extra, by_game=True)


# The candidate records (the private pool and any canaries), the shadow pool, and the condition's
# target and shadow release directories, generated if missing.
def releases(config: Config) -> tuple[list[Record], list[Record], list[Path], list[Path]]:
    out, gen = config.paths.releases_dir or config.paths.results_dir, config.generation
    if not pool_path(config, "private").exists():
        build_pools(config)
    private = read_pool(pool_path(config, "private"))
    shadow = read_pool(pool_path(config, "shadow"))
    canaries = []
    if config.game.canaries_per_label:
        dev = read_pool(pool_path(config, "dev"))
        canaries = make_canaries(dev, config.game.canaries_per_label, config.seed)
        write_pool(out / "canaries.jsonl", canaries)  # the texts, for later analysis
    records = private + canaries

    targets = []
    for k, game in enumerate(make_games(private, config.game, config.seed, canaries)):
        rel = generate_release(
            game, records, gen.method, config, out / "releases" / f"game_{k:02d}", config.seed + k
        )
        if canaries:
            rel = add_copies(rel, canaries, rel.with_name(f"{rel.name}_copies"))
        targets.append(apply_filters(rel, records, config))
    shadows_dir = config.paths.shadows_dir or out / "shadows"
    shadows = make_shadow_releases(shadow, config, shadows_dir, config.seed + SHADOW_SEED)
    _log(f"{len(targets)} target and {len(shadows)} shadow releases")
    return records, shadow, targets, shadows


# One student's direct statistic on its candidates and its samples (as many as it was trained
# on), both cached in its directory.
def _attack_student(
    student_dir: Path,
    records: list[Record],
    base_lp: np.ndarray,
    labels: list[str],
    config: Config,
    device: torch.device,
) -> tuple[np.ndarray, list[tuple[str, str]]]:
    student = student_scorer(
        student_dir, device, student_dir / "scores.jsonl", config.attack.batch_size
    )
    stat = example_logprobs(student, records) - base_lp
    path = student_dir / f"samples_{str(STUDENT_DTYPE).removeprefix('torch.')}.jsonl"
    if not path.exists():
        info = read_student_info(student_dir)
        samples = sample_student(
            student,
            info.num_samples,
            labels,
            config.generation,
            config.training.max_length,
            info.seed,
        )
        write_jsonl(path, ({"text": x, "label": y} for x, y in samples))
    del student
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return stat, [(row["text"], row["label"]) for row in read_jsonl(path)]


def _teacher_attack(config: Config, shadow: list[Record], cache_path: Path) -> LikelihoodAttack:
    return LikelihoodAttack(
        teacher_scorer(config, cache_path),
        config.generation.instruction,
        shadow,
        config.game.n,
        config.attack.top_m,
        config.seed,
    )


# Real records are reported under "attacks"; each canary rung, scored against its own held-out
# canaries, under "canaries". by_game: confidence intervals resample whole games (see
# eval.metrics.bootstrap), for attacks on one student per game.
def _write_metrics(
    out: Path,
    config: Config,
    c: Candidates,
    scores: dict[str, np.ndarray],
    extra: dict,
    by_game: bool = False,
) -> dict:
    kind = np.array([rung(r.id) or "real" for r in c.records])
    metrics = {
        "config": config_to_dict(config),
        **extra,
        "attacks": _summaries(c, scores, kind == "real", config.seed, by_game),
    }
    if (kind != "real").any():
        metrics["canaries"] = {
            name: _summaries(c, scores, kind == name, config.seed, by_game) for name in RUNGS
        }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez(out / "scores.npz", member=c.member, group=c.group, kind=kind, **scores)
    _log(json.dumps({k: round(v["attack"]["auroc"], 3) for k, v in metrics["attacks"].items()}))
    return metrics


# Every attack and its shuffled-label control on the candidates in mask, with one calibration split
# shared by all of them. Canaries recur in every game (inserted in some, held out in others), so a
# rung's unit is the canary: intervals resample whole canaries, and the calibration half is half of
# the canaries, so thresholds are never set on the canaries they are tested on. This holds for the
# student stage too, where canary identity, not the per-game student, is the resampling unit.
def _summaries(
    c: Candidates, scores: dict[str, np.ndarray], mask: np.ndarray, seed: int, by_game: bool
) -> dict:
    c = subset(c, mask)
    control = shuffled(c, seed)
    if any(rung(r.id) for r in c.records):
        ids = np.array([f"canary/{r.id}" for r in c.records])
        attack_group = control_group = ids
        cal = calibration_split(ids, np.zeros(len(ids), dtype=bool), seed)
        by_game = True  # joint resampling: a canary's member and non-member draws go together
    else:
        games = np.array([g.split("/")[0] for g in c.group])  # groups are "<release>/<unit>"
        attack_group, control_group = (games, games) if by_game else (c.group, control.group)
        cal = calibration_split(c.group, c.member, seed)
    return {
        name: {
            "attack": summarize(s[mask], c.member, attack_group, cal, joint=by_game),
            "shuffled_label_control": summarize(
                s[mask], control.member, control_group, cal, joint=by_game
            ),
        }
        for name, s in scores.items()
    }


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


if __name__ == "__main__":
    # python -m dleak.run configs/<group>/<name>.yaml           dataset attacks
    # python -m dleak.run configs/<group>/<name>.yaml students  student attacks, after dataset run
    config = load_config(sys.argv[1])
    if sys.argv[2:] == ["students"]:
        run_students(config)
    else:
        run(config)
