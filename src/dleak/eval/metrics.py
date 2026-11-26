from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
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


# Calibration/test split of the evaluation units (a member's prompt stays whole, a non-member is
# its own unit): within every game, half the member units and half the non-member units (rounded
# down) set thresholds and the rest are tested.
def calibration_split(group: np.ndarray, member: np.ndarray, seed: int) -> np.ndarray:
    strata: dict[tuple[str, bool], set[str]] = defaultdict(set)
    for g, m in zip(group, member, strict=True):
        strata[(g.split("/")[0], bool(m))].add(g)  # groups are "<release>/<unit>"
    rng = np.random.default_rng(seed)
    cal = set()
    for key in sorted(strata):
        units = sorted(strata[key])
        cal.update(rng.choice(units, len(units) // 2, replace=False))
    return np.array([g in cal for g in group])


# Threshold from the calibration non-members, read on the test candidates so neither rate is
# tuned on the candidates it is read on. A test non-member exchangeable with the n calibration
# ones exceeds the (k+1)-th largest of them with probability (k+1)/(n+1), so k + 1 is the largest
# count keeping that at or below fpr; returns (TPR, FPR) on the test half.
def calibrated_rates(
    scores: np.ndarray, member: np.ndarray, cal: np.ndarray, fpr: float
) -> tuple[float, float]:
    ref = np.sort(scores[cal & ~member])[::-1]
    k = int(fpr * (len(ref) + 1)) - 1
    flagged = scores > (ref[k] if k >= 0 else np.inf)
    return float(flagged[~cal & member].mean()), float(flagged[~cal & ~member].mean())


# The calibrated TPR at 1% FPR that the reading rule uses.
def calibrated_tpr(scores: np.ndarray, member: np.ndarray, cal: np.ndarray) -> float:
    return calibrated_rates(scores, member, cal, 0.01)[0]


# 95% percentile interval. By default members are resampled by group (the prompt that exposed
# them) and non-members individually, each side separately, so both class sizes stay fixed. With
# joint=True whole groups holding both sides are resampled together: used when every candidate
# of a game is scored by that game's own student, which shifts members and non-members alike.
# With cal given, the metric also gets the calibration mask, so thresholds are refit per resample.
def bootstrap(
    metric: Callable[[np.ndarray, np.ndarray], float],
    scores: np.ndarray,
    member: np.ndarray,
    group: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    joint: bool = False,
    cal: np.ndarray | None = None,
) -> tuple[float, float]:
    values = []
    for idx in _resamples(member, group, n_boot, seed, joint):
        extra = () if cal is None else (cal[idx],)
        values.append(metric(scores[idx], member[idx], *extra))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


# Difference metric(a) - metric(b) between two conditions scored on the same candidates (a
# defense and its random control, or a defense and the plain release), with its 95% interval.
# Each resample is applied to both conditions, so the variation they share (which candidates were
# drawn) cancels, and the interval is narrower than comparing the two conditions' own intervals.
# Resampling as in bootstrap. Returns (difference, lo, hi).
def paired_bootstrap(
    metric: Callable[[np.ndarray, np.ndarray], float],
    a: np.ndarray,
    b: np.ndarray,
    member: np.ndarray,
    group: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    joint: bool = False,
    cal: np.ndarray | None = None,
) -> tuple[float, float, float]:
    def diff(idx: np.ndarray) -> float:
        extra = () if cal is None else (cal[idx],)
        return metric(a[idx], member[idx], *extra) - metric(b[idx], member[idx], *extra)

    values = [diff(idx) for idx in _resamples(member, group, n_boot, seed, joint)]
    lo, hi = np.percentile(values, [2.5, 97.5])
    return diff(np.arange(len(a))), float(lo), float(hi)


# The candidate indices of each bootstrap resample (see bootstrap).
def _resamples(
    member: np.ndarray, group: np.ndarray, n_boot: int, seed: int, joint: bool
) -> Iterator[np.ndarray]:
    rng = np.random.default_rng(seed)
    sides = []
    for side in [np.ones_like(member)] if joint else [member, ~member]:
        index: dict[str, list[int]] = defaultdict(list)
        for i in np.flatnonzero(side):
            index[group[i]].append(i)
        sides.append((sorted(index), index))
    for _ in range(n_boot):
        yield np.concatenate(
            [index[g] for groups, index in sides for g in rng.choice(groups, len(groups))]
        )


# Used for every attack result: the numbers that go in the tables. The tpr_at_1pct entries pick
# the threshold on the same candidates they are read on; the *_test entries use the calibration
# split and are the ones the reading rule uses.
def summarize(
    scores: np.ndarray,
    member: np.ndarray,
    group: np.ndarray,
    cal: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    joint: bool = False,
) -> dict[str, object]:
    tpr1 = partial(tpr_at_fpr, fpr=0.01)

    def test_fpr(s, m, c):
        return calibrated_rates(s, m, c, 0.01)[1]

    tpr_test, fpr_test = calibrated_rates(scores, member, cal, 0.01)
    out: dict[str, object] = {
        "members": int(member.sum()),
        "nonmembers": int((~member).sum()),
        "auroc": auroc(scores, member),
        "auroc_ci": bootstrap(auroc, scores, member, group, n_boot, seed, joint),
        "tpr_at_1pct": tpr1(scores, member),
        "tpr_at_1pct_ci": bootstrap(tpr1, scores, member, group, n_boot, seed, joint),
        "calibration_nonmembers": int((cal & ~member).sum()),  # below 99, nothing is flagged
        "tpr_at_1pct_test": tpr_test,
        "tpr_at_1pct_test_ci": bootstrap(
            calibrated_tpr, scores, member, group, n_boot, seed, joint, cal
        ),
        "fpr_test": fpr_test,
        "fpr_test_ci": bootstrap(test_fpr, scores, member, group, n_boot, seed, joint, cal),
    }
    if (~member).sum() >= MIN_NONMEMBERS_FOR_0_1:
        out["tpr_at_0.1pct"] = tpr_at_fpr(scores, member, 0.001)
    return out
