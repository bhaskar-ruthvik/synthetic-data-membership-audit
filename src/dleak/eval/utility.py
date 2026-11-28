from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from dleak.attacks.scorer import Scorer
from dleak.config import Config, config_to_dict
from dleak.data.banking77 import GROUPS, build_pools, pool_path
from dleak.data.game import make_game
from dleak.generation.methods import load
from dleak.io import (
    Manifest,
    Record,
    Sample,
    read_pool,
    read_release,
    read_student_info,
    write_release,
)
from dleak.runtime import resolve_device, set_seed
from dleak.students.api import STUDENT_DTYPE, predict_labels, student_scorer, train_student

LABELS = tuple(sorted(GROUPS))

# Utility: a student's topic accuracy on real held-out Banking77 messages (the test pool, which
# no other stage reads and which is never used for tuning). It is the axis on which generation
# methods are compared: each method's n (or epsilon for DP) is chosen so that its students fall
# in one shared accuracy band. The zero-shot base model and a student trained on real private
# records bracket that band.


# Accuracy over the 8 labels, and per label, since the labels are unbalanced.
def accuracy(test: Sequence[Record], predicted: Sequence[str]) -> dict:
    if len(test) != len(predicted):
        raise ValueError("one prediction per test record")
    right = Counter(r.label for r, p in zip(test, predicted, strict=True) if r.label == p)
    total = Counter(r.label for r in test)
    return {
        "accuracy": sum(right.values()) / len(test),
        "per_label": {label: right[label] / total[label] for label in sorted(total)},
        "test_size": len(test),
    }


# One JSON per student, written to <student>/utility.json.
def evaluate_student(student_dir: str | Path, config: Config) -> dict:
    student_dir = Path(student_dir)
    set_seed(config.seed)
    info = read_student_info(student_dir)
    manifest = read_release(info.release_dir).manifest
    student = student_scorer(
        student_dir, resolve_device(config.device), None, config.attack.batch_size
    )
    row = {
        "student": str(student_dir),
        "release": info.release_dir,
        "method": manifest.method,
        "n": manifest.game.n,
        "epsilon": manifest.config.get("dp_accounting", {}).get("epsilon"),
        "seed": info.seed,
        **_evaluate(student, config),
    }
    (student_dir / "utility.json").write_text(json.dumps(row, indent=2))
    return row


# Lower reference: the base student model with no fine-tuning, asked for the label after TOPIC.
def evaluate_base(config: Config, out_path: str | Path) -> dict:
    set_seed(config.seed)
    m = config.models
    base = Scorer.load(
        m.student,
        m.student_revision,
        resolve_device(config.device),
        batch_size=config.attack.batch_size,
        dtype=STUDENT_DTYPE,
    )
    row = {"student": f"{m.student}@{m.student_revision}", "method": "zero_shot"}
    row.update({"n": None, "epsilon": None, "seed": config.seed, **_evaluate(base, config)})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(row, indent=2))
    return row


# Upper reference: a release of real private records, the same size as a generated release of
# this config (num_prompts prompts, samples_per_prompt records each), for train_student.
def real_release(private: Sequence[Record], config: Config, out_dir: str | Path) -> Path:
    if (Path(out_dir) / "manifest.json").exists():
        return Path(out_dir)
    g, gen = config.game, config.generation
    game = make_game(private, gen.samples_per_prompt, g.num_prompts, 0, config.seed)
    by_id = {r.id: r for r in private}
    samples = [
        Sample(by_id[m].text, p.label, p.prompt_id) for p in game.prompts for m in p.member_ids
    ]
    manifest = Manifest(
        run_id=Path(out_dir).name,
        method="real",
        seed=config.seed,
        instruction="",
        game=game,
        config=config_to_dict(config),
    )
    return write_release(out_dir, samples, manifest)


# Methods whose students fall in the accuracy band, with the settings that put them there.
def matched(rows: Sequence[dict], low: float, high: float) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for row in rows:
        if low <= row["accuracy"] <= high:
            out.setdefault(row["method"], []).append(row)
    return out


def _evaluate(scorer: Scorer, config: Config) -> dict:
    test = read_pool(pool_path(config, "test"))
    return accuracy(test, predict_labels(scorer, [r.text for r in test], LABELS))


if __name__ == "__main__":
    # python -m dleak.eval.utility configs/<name>.yaml         every student of the condition
    # python -m dleak.eval.utility configs/<name>.yaml base    zero-shot base model
    # python -m dleak.eval.utility configs/<name>.yaml real    student on real private records
    config, _ = load(sys.argv[1])
    out = config.paths.results_dir
    if not pool_path(config, "test").exists():
        build_pools(config)
    if sys.argv[2:] == ["base"]:
        print(json.dumps(evaluate_base(config, out / "utility_zero_shot.json"), indent=2))
    elif sys.argv[2:] == ["real"]:
        rel = real_release(read_pool(pool_path(config, "private")), config, out / "real_release")
        student = train_student(rel, config, out / "real_student", config.seed)
        print(json.dumps(evaluate_student(student, config), indent=2))
    else:
        for student in sorted((out / "students").glob("game_*")):
            row = evaluate_student(student, config)
            print(f"{student.name}: accuracy {row['accuracy']:.3f}")
