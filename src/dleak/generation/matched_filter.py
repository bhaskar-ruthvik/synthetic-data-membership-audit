from __future__ import annotations

import dataclasses
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from dleak.attacks.scorer import Scorer
from dleak.generation.prompts import build_messages, render
from dleak.io import Record, Release, read_release, write_release


# Attack-matched filter (defense, adapted from leave-one-out context attribution as in
# ContextCite). The publisher knows which prompt produced each sample and scores how much each of
# its demonstrations raised the sample's likelihood under the teacher:
#
#     log p(y | prompt) - log p(y | prompt with that demonstration swapped for a public record)
#
# A record's exposure is the sum of its positive contributions over the released samples. Samples
# are withheld, largest contribution to the most exposed record first, until no record's exposure
# exceeds tau. Near-duplicate records were collapsed when the pools were built, so each record is
# its own group. No formal guarantee: an empirical reduction, tested against filter-aware shadow
# releases. Teacher scores are cached in the source release, so other values of tau reuse them;
# a finished filtered release is returned as it is.
#
# With control=True each prompt keeps as many samples as under the filter, chosen at random
# (random drop), so shrinking the exposed prompts is not mistaken for removing the samples that
# leak.
def matched_filter(
    release_dir: str | Path,
    records: Sequence[Record],
    public: Sequence[Record],
    scorer_for: Callable[[Path], Scorer],
    tau: float,
    out_dir: str | Path,
    control: bool = False,
) -> Path:
    release = read_release(release_dir)
    if (Path(out_dir) / "manifest.json").exists():  # finished; rewriting it races other jobs
        done = read_release(out_dir).manifest
        filt = done.config["matched_filter"]
        same = (done.game, done.seed, filt["tau"], filt.get("control", False)) == (
            release.manifest.game,
            release.manifest.seed,
            tau,
            control,
        )
        if not same:
            raise ValueError(f"{out_dir} holds another filtered release")
        return Path(out_dir)
    scorer = scorer_for(Path(release_dir) / "matched_scores.jsonl")
    contrib = contributions(release, records, public, scorer)
    kept = withhold(contrib, tau)
    if control:
        kept = _random_drop(release, kept)
    source = release.manifest
    manifest = dataclasses.replace(
        source,
        run_id=Path(out_dir).name,
        method=f"{source.method}+{'random_drop' if control else 'matched_filter'}",
        config={
            **source.config,
            "matched_filter": {
                "source_run": source.run_id,
                "tau": tau,
                "control": control,
                "removed": len(release.samples) - len(kept),
                "exposure": exposure_summary(contrib, kept),
            },
        },
        git_commit="unknown",
        created_at="",
    )
    return write_release(out_dir, [release.samples[i] for i in kept], manifest)


# Per sample, each of its prompt's demonstrations mapped to its leave-one-out contribution.
def contributions(
    release: Release, records: Sequence[Record], public: Sequence[Record], scorer: Scorer
) -> list[dict[str, float]]:
    by_id = {r.id: r for r in records}
    stand_ins = _stand_ins(public, release.manifest.seed)
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(release.samples):
        by_prompt[s.prompt_id].append(i)

    def prefix(demos: list[Record], label: str | None) -> str:
        messages = build_messages(release.manifest.instruction, demos, label)
        return render(scorer.tokenizer, messages)

    pairs, index = [], []  # index: (sample, demonstration id or None for the full prompt)
    for p in release.manifest.game.prompts:
        demos = [by_id[m] for m in p.member_ids]
        texts = [(i, release.samples[i].text) for i in by_prompt[p.prompt_id]]
        variants = [(None, demos)] + [
            (d.id, demos[:j] + [stand_ins(d)] + demos[j + 1 :]) for j, d in enumerate(demos)
        ]
        for rid, ds in variants:
            pre = prefix(ds, p.label)
            pairs += [(pre, t) for _, t in texts]
            index += [(i, rid) for i, _ in texts]
    logprobs = scorer.score(pairs)[0]
    full = {i: lp for (i, rid), lp in zip(index, logprobs, strict=True) if rid is None}
    out: list[dict[str, float]] = [{} for _ in release.samples]
    for (i, rid), lp in zip(index, logprobs, strict=True):
        if rid is not None:
            out[i][rid] = float(full[i] - lp)
    return out


# Indices of the samples kept so that no record's exposure exceeds tau.
def withhold(contrib: Sequence[dict[str, float]], tau: float) -> list[int]:
    samples_of: dict[str, set[int]] = defaultdict(set)
    for i, row in enumerate(contrib):
        for rid in row:
            samples_of[rid].add(i)

    def exposure(rid: str) -> float:
        return sum(max(contrib[i][rid], 0.0) for i in samples_of[rid])

    exposures = {rid: exposure(rid) for rid in sorted(samples_of)}
    while exposures and max(exposures.values()) > tau:
        worst = max(exposures, key=exposures.get)
        drop = max(sorted(samples_of[worst]), key=lambda i: contrib[i][worst])
        for rid in contrib[drop]:
            samples_of[rid].discard(drop)
            exposures[rid] = exposure(rid)
    kept = set().union(*samples_of.values()) if samples_of else set()
    return [i for i in range(len(contrib)) if i in kept or not contrib[i]]


# Each record's exposure over the given samples: the sum of its positive contributions, or of all
# of them with clip=False.
def exposures(
    contrib: Sequence[dict[str, float]], samples: Sequence[int] | range, clip: bool = True
) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for i in samples:
        for rid, d in contrib[i].items():
            out[rid] += max(d, 0.0) if clip else d
    return dict(out)


# Record exposures before and after filtering, and before with negative contributions kept: the
# scale tau is read against and how much of it is noise. Records with every sample withheld count
# as 0 after filtering, so both summaries cover the same records.
def exposure_summary(contrib: Sequence[dict[str, float]], kept: Sequence[int]) -> dict:
    everything = range(len(contrib))
    before = exposures(contrib, everything)
    after = {**dict.fromkeys(before, 0.0), **exposures(contrib, kept)}
    return {
        "before": _quantiles(before),
        "after": _quantiles(after),
        "before_signed": _quantiles(exposures(contrib, everything, clip=False)),
    }


def _quantiles(values: dict[str, float]) -> dict[str, float | int]:
    v = np.array(list(values.values()) or [0.0])
    q = np.quantile(v, [0.5, 0.9, 0.99, 1.0])
    out = {k: round(float(x), 3) for k, x in zip(("median", "p90", "p99", "max"), q, strict=True)}
    return {"records": len(values), **out}


# A record's exposure comes only from its own prompt's samples, so the control matches the kept
# count per prompt, not per release.
def _random_drop(release: Release, kept: Sequence[int]) -> list[int]:
    rng = random.Random(f"{release.manifest.seed}/random_drop")
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(release.samples):
        by_prompt[s.prompt_id].append(i)
    count = Counter(release.samples[i].prompt_id for i in kept)
    return sorted(i for p in sorted(by_prompt) for i in rng.sample(by_prompt[p], count[p]))


# The public record that stands in for a demonstration: a fixed draw of the same intent, or of the
# same label for a record whose intent has no public record (planted records have no intent), so
# a swap changes the content and not the topic.
def _stand_ins(public: Sequence[Record], seed: int) -> Callable[[Record], Record]:
    by_key: dict[str, list[Record]] = defaultdict(list)
    for r in sorted(public, key=lambda r: r.id):
        by_key[f"intent/{r.intent}"].append(r)
        by_key[f"label/{r.label}"].append(r)

    def stand_in(record: Record) -> Record:
        options = by_key.get(f"intent/{record.intent}") if record.intent else None
        options = options or by_key[f"label/{record.label}"]
        return random.Random(f"{seed}/{record.id}").choice(options)

    return stand_in
