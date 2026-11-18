from collections import Counter

import numpy as np

from dleak.data.game import make_game
from dleak.eval.candidates import candidates, concat, shuffled
from dleak.eval.metrics import (
    auroc,
    bootstrap,
    calibrated_rates,
    calibration_split,
    summarize,
    tpr_at_fpr,
)
from dleak.generation.fake import fake_release
from dleak.io import Record, read_release

LABELS = ("cards", "cash")
POOL = [Record(f"{lab}-{i:03d}", f"{lab} {i}", lab) for lab in LABELS for i in range(200)]


def releases(tmp_path, k=2):
    out = []
    for seed in range(k):
        game = make_game(POOL, n=4, num_prompts=10, num_nonmembers=100, seed=seed)
        out.append(
            read_release(fake_release(game, POOL, POOL[:2], tmp_path / f"g{seed}", 2, 1.0, 0))
        )
    return out


def test_candidates_follow_the_game(tmp_path):
    rel = releases(tmp_path, 1)[0]
    c = candidates(rel, POOL)
    ids = [r.id for r in c.records]
    assert set(np.array(ids)[c.member]) == rel.manifest.game.member_ids()
    assert set(np.array(ids)[~c.member]) == set(rel.manifest.game.nonmember_ids)
    assert len(set(c.group[c.member])) == len(rel.manifest.game.prompts)


def test_games_pool_without_merging_prompts(tmp_path):
    c = concat([candidates(r, POOL) for r in releases(tmp_path)])
    assert len(set(c.group[c.member])) == 20  # same prompt id in two games stays two units


def test_metrics_on_known_scores():
    member = np.array([True] * 50 + [False] * 150)
    perfect = member.astype(float)
    assert auroc(perfect, member) == 1.0
    assert tpr_at_fpr(perfect, member, 0.01) == 1.0
    reversed_ = -perfect
    assert auroc(reversed_, member) == 0.0
    assert tpr_at_fpr(reversed_, member, 0.01) == 0.0


def test_interval_covers_estimate():
    rng = np.random.default_rng(0)
    member = np.array([True] * 100 + [False] * 300)
    scores = rng.normal(size=400) + member
    group = np.array([f"p{i // 4}" for i in range(100)] + [f"n{i}" for i in range(300)])
    lo, hi = bootstrap(auroc, scores, member, group, n_boot=200)
    assert lo < auroc(scores, member) < hi
    cal = calibration_split(group, member, seed=0)
    assert "tpr_at_0.1pct" not in summarize(scores, member, group, cal, n_boot=50)


def test_shuffled_control_at_chance_and_keeps_label_mix(tmp_path):
    c = concat([candidates(r, POOL) for r in releases(tmp_path)])
    leaky = c.member.astype(float)  # an attack that knows membership exactly
    s = shuffled(c, seed=0)
    assert abs(auroc(leaky, s.member) - 0.5) < 0.1

    def mix(cands):
        return Counter(r.label for r, m in zip(cands.records, cands.member, strict=True) if m)

    assert mix(s) == mix(c)


def test_joint_resampling_keeps_games_whole():
    # Every candidate of a game is scored by that game's student, so a resample must take a game's
    # members and non-members together. Here score = game index and each game has 3 of each.
    games = 30
    member = np.tile([True] * 3 + [False] * 3, games)
    game = np.repeat(np.arange(games), 6)

    def balanced(scores, member):  # 1 if every drawn game came with its own non-members
        drawn = np.unique(scores)
        counts = [(member[scores == g].sum(), (~member[scores == g]).sum()) for g in drawn]
        return float(all(m == n for m, n in counts))

    assert bootstrap(balanced, game.astype(float), member, game, n_boot=50, joint=True) == (1, 1)
    assert bootstrap(balanced, game.astype(float), member, game, n_boot=50)[0] == 0


def test_calibration_split_halves_every_game_and_side_and_keeps_prompts_whole(tmp_path):
    c = concat([candidates(r, POOL) for r in releases(tmp_path)])
    games = np.array([g.split("/")[0] for g in c.group])
    for seed in range(20):
        cal = calibration_split(c.group, c.member, seed)
        for g in set(c.group):
            assert len(set(cal[c.group == g])) == 1
        for game in set(games):
            for side in (c.member, ~c.member):
                units = set(c.group[(games == game) & side])
                assert len(set(c.group[(games == game) & side & cal])) == len(units) // 2


def test_calibrated_threshold_keeps_test_fpr_at_target():
    # Membership-blind scores with 100 calibration non-members, where a k/n threshold would give
    # about 2% FPR on fresh non-members; averaged over draws the test FPR stays near 1%.
    member = np.array([False] * 200 + [True] * 200)
    group = np.array([f"g/{i}" for i in range(400)])
    cal = calibration_split(group, member, seed=0)
    rng = np.random.default_rng(0)
    fprs = [calibrated_rates(rng.normal(size=400), member, cal, 0.01)[1] for _ in range(4000)]
    assert np.mean(fprs) < 0.012  # expected 1/101; a k/n threshold gives 2/101
    assert calibrated_rates(member.astype(float), member, cal, 0.01) == (1.0, 0.0)
    # Below 99 calibration non-members no threshold keeps 1% FPR, so nothing is flagged.
    few = calibration_split(group[150:], member[150:], seed=0)  # 25 calibration non-members
    assert calibrated_rates(member[150:].astype(float), member[150:], few, 0.01) == (0.0, 0.0)


def test_threshold_ignores_the_test_half():
    rng = np.random.default_rng(0)
    member = rng.random(2000) < 0.5
    group = np.array([f"g/{i}" for i in range(2000)])
    cal = calibration_split(group, member, seed=0)
    scores = rng.normal(size=2000)
    moved = np.where(cal, scores, scores + 100.0)  # only test scores change
    a, b = calibrated_rates(scores, member, cal, 0.01), calibrated_rates(moved, member, cal, 0.01)
    assert a[1] < 0.05 and b == (1.0, 1.0)  # the same threshold now flags every test candidate
