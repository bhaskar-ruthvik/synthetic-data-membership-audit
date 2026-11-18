from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from functools import partial

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

MIN_NONMEMBERS_FOR_0_1 = 3000  # TPR at 0.1% FPR is reported only with this many non-members


# Used by summarize and bootstrap.
def auroc(scores: np.ndarray, member: np.ndarray) -> float:
    return float(roc_auc_score(member, scores))


# TPR at the largest threshold whose FPR stays at or below the target (no interpolation).
def tpr_at_fpr(scores: np.ndarray, member: np.ndarray, fpr: float) -> float:
    fprs, tprs, _ = roc_curve(member, scores)
    return float(tprs[fprs <= fpr].max())


# 95% percentile interval. By default members are resampled by group (the prompt that exposed
# them) and non-members individually, each side separately, so both class sizes stay fixed. With
# joint=True whole groups holding both sides are resampled together: used when every candidate
# of a game is scored by that game's own student, which shifts members and non-members alike.
def bootstrap(
    metric: Callable[[np.ndarray, np.ndarray], float],
    scores: np.ndarray,
    member: np.ndarray,
    group: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    joint: bool = False,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sides = []
    for side in [np.ones_like(member)] if joint else [member, ~member]:
        index: dict[str, list[int]] = defaultdict(list)
        for i in np.flatnonzero(side):
            index[group[i]].append(i)
        sides.append((sorted(index), index))
    values = []
    for _ in range(n_boot):
        idx = np.concatenate(
            [index[g] for groups, index in sides for g in rng.choice(groups, len(groups))]
        )
        values.append(metric(scores[idx], member[idx]))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


# Used for every attack result: the numbers that go in the tables.
def summarize(
    scores: np.ndarray,
    member: np.ndarray,
    group: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    joint: bool = False,
) -> dict[str, object]:
    tpr1 = partial(tpr_at_fpr, fpr=0.01)
    out: dict[str, object] = {
        "members": int(member.sum()),
        "nonmembers": int((~member).sum()),
        "auroc": auroc(scores, member),
        "auroc_ci": bootstrap(auroc, scores, member, group, n_boot, seed, joint),
        "tpr_at_1pct": tpr1(scores, member),
        "tpr_at_1pct_ci": bootstrap(tpr1, scores, member, group, n_boot, seed, joint),
    }
    if (~member).sum() >= MIN_NONMEMBERS_FOR_0_1:
        out["tpr_at_0.1pct"] = tpr_at_fpr(scores, member, 0.001)
    return out
