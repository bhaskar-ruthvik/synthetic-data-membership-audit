from __future__ import annotations

import json
import sys
import time

import numpy as np

from dleak.attacks.copy import copy_scores
from dleak.attacks.likelihood import LikelihoodAttack, lira_offline, make_shadow_releases
from dleak.attacks.scorer import Scorer
from dleak.config import Config, config_to_dict, load_config
from dleak.data.banking77 import build_pools, pool_path
from dleak.data.game import make_games
from dleak.eval.candidates import candidates, concat, shuffled
from dleak.eval.metrics import summarize
from dleak.generation.api import generate_release, load_teacher
from dleak.generation.copy_filter import copy_filter
from dleak.io import read_pool, read_release

SHADOW_SEED = 1000  # offset that keeps shadow seeds apart from target seeds


# One condition end to end: target releases from the private pool, shadow releases from the
# shadow pool, then every release-only attack scored on the pooled (game, record) candidates.
# Every step resumes from what is already on disk.
def run(config: Config) -> dict:
    out, gen = config.paths.results_dir, config.generation
    if not pool_path(config, "private").exists():
        build_pools(config)
    private = read_pool(pool_path(config, "private"))
    shadow = read_pool(pool_path(config, "shadow"))

    targets = []
    for k, game in enumerate(make_games(private, config.game, config.seed)):
        rel = generate_release(
            game, private, gen.method, config, out / "releases" / f"game_{k:02d}", config.seed + k
        )
        if gen.copy_filter:
            rel = copy_filter(rel, private, out / "releases" / f"game_{k:02d}_filtered")
        targets.append(read_release(rel))
        _log(f"target release {k}: {len(targets[-1].samples)} samples")
    seed = config.seed + SHADOW_SEED
    shadows = [read_release(p) for p in make_shadow_releases(shadow, config, out / "shadows", seed)]
    _log(f"{len(shadows)} shadow releases")

    parts = [candidates(r, private) for r in targets]
    c = concat(parts)
    jobs = [(r.public_samples(), p.records) for r, p in zip(targets, parts, strict=True)]
    scores = {"copy": np.concatenate([copy_scores(*job) for job in jobs])}
    model, tokenizer = load_teacher(config)
    m = config.models
    scorer = Scorer(
        model,
        tokenizer,
        f"{m.teacher}@{m.teacher_revision}",
        out / "scores.jsonl",
        config.attack.batch_size,
    )
    attack = LikelihoodAttack(
        scorer, gen.instruction, shadow, config.game.n, config.attack.top_m, config.seed
    )
    stats = attack.statistics(jobs + [(s.public_samples(), c.records) for s in shadows])
    scores["likelihood"] = np.concatenate(stats[: len(targets)])
    scores["likelihood_lira"] = lira_offline(scores["likelihood"], np.stack(stats[len(targets) :]))
    _log("attacks scored")

    control = shuffled(c, config.seed)
    metrics = {
        "config": config_to_dict(config),
        "releases": [r.manifest.run_id for r in targets],
        "samples": sum(len(r.samples) for r in targets),
        "attacks": {
            name: {
                "attack": summarize(s, c.member, c.group),
                "shuffled_label_control": summarize(s, control.member, control.group),
            }
            for name, s in scores.items()
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez(out / "scores.npz", member=c.member, group=c.group, **scores)
    _log(json.dumps({k: round(v["attack"]["auroc"], 3) for k, v in metrics["attacks"].items()}))
    return metrics


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


if __name__ == "__main__":
    # python -m dleak.run configs/<name>.yaml
    run(load_config(sys.argv[1]))
