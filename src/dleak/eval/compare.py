from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from dleak.eval.metrics import auroc, calibrated_tpr, calibration_split, paired_bootstrap

NOT_SCORES = ("member", "group", "kind")


# Paired differences, condition a minus condition b, on the real records of two results
# directories of the same stage scored on the same game (same seed and game settings, same
# candidates in the same order): AUROC and the calibrated TPR at 1% FPR the reading rule uses,
# per attack both share. Resampling units, bootstrap draws and the calibration split are those of
# each condition's own metrics.json, so the point differences are the differences of its values;
# the student stage resamples whole games.
def compare(a_dir: str | Path, b_dir: str | Path, n_boot: int = 1000) -> dict[str, dict]:
    (a, meta_a), (b, meta_b) = _load(a_dir), _load(b_dir)
    groups = [_same_game(a["group"]), _same_game(b["group"])]
    same = (
        meta_a == meta_b
        and np.array_equal(a["member"], b["member"])
        and np.array_equal(a["kind"], b["kind"])
        and np.array_equal(*groups)
    )
    if not same:
        raise ValueError(f"{a_dir} and {b_dir} are not scored on the same candidates")
    seed, game, students = meta_a
    real = a["kind"] == "real"
    member, group = a["member"].astype(bool)[real], groups[0][real]
    cal = calibration_split(group, member, seed)
    unit = np.array([g.split("/")[0] for g in group]) if students else group
    out = {}
    for name in sorted(set(a) & set(b) - set(NOT_SCORES)):
        x, y = a[name][real], b[name][real]
        out[name] = {
            "auroc": paired_bootstrap(auroc, x, y, member, unit, n_boot, joint=students),
            "tpr_at_1pct_test": paired_bootstrap(
                calibrated_tpr, x, y, member, unit, n_boot, joint=students, cal=cal
            ),
        }
    return out


# Scores, and (seed, game settings, whether this is the student stage) from metrics.json.
def _load(results_dir: str | Path) -> tuple[dict[str, np.ndarray], tuple]:
    d = Path(results_dir)
    metrics = json.loads((d / "metrics.json").read_text())
    # Results written before canaries existed have no canaries_per_label: none were planted.
    game = {"canaries_per_label": 0, **metrics["config"]["game"]}
    meta = (metrics["config"]["seed"], game, "students" in metrics)
    with np.load(d / "scores.npz", allow_pickle=True) as z:
        scores = {k: z[k] for k in z.files}
    # Results written before canaries existed have no kind: every candidate is a real record.
    scores.setdefault("kind", np.full(len(scores["member"]), "real"))
    return scores, meta


# Groups are "<release>/<unit>"; a filtered release adds a suffix to its game's name
# (game_00_matched_32), so conditions are matched on the game. The calibration split then equals
# each condition's own while games are numbered with two digits (fewer than 100 games).
def _same_game(group: np.ndarray) -> np.ndarray:
    return np.array([re.sub(r"^(game_\d+)[^/]*", r"\1", g) for g in group])


if __name__ == "__main__":
    # python -m dleak.eval.compare <results dir a> <results dir b>     (append /students to both
    # for the student stage)
    a_dir, b_dir = sys.argv[1:3]
    for name, r in compare(a_dir, b_dir).items():
        d, lo, hi = r["auroc"]
        t, tlo, thi = (100 * v for v in r["tpr_at_1pct_test"])
        print(
            f"{name:24s} AUROC a-b {d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            f"   TPR@1% a-b {t:+.1f} [{tlo:+.1f}, {thi:+.1f}] pts"
        )
