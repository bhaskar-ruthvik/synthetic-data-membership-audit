import json
import re
from collections import Counter

import numpy as np
import pytest

from dleak.data.game import make_game
from dleak.eval.candidates import candidates, concat, shuffled
from dleak.eval.compare import compare
from dleak.eval.metrics import (
    auroc,
    bootstrap,
    calibrated_rates,
    calibrated_tpr,
    calibration_split,
    paired_bootstrap,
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


def test_paired_difference_cancels_what_both_conditions_share():
    # Candidates differ a lot (shared noise), the two conditions differ a little: their own
    # intervals overlap, but the paired interval of the difference excludes 0.
    rng = np.random.default_rng(0)
    member = np.array([True] * 400 + [False] * 1200)
    group = np.array([f"g/p{i // 4}" for i in range(400)] + [f"g/n{i}" for i in range(1200)])
    shared = 3 * rng.normal(size=1600)
    a, b = shared + 1.0 * member, shared + 0.7 * member
    d, lo, hi = paired_bootstrap(auroc, a, b, member, group, n_boot=200)
    assert d == auroc(a, member) - auroc(b, member) and 0 < lo < d < hi
    assert (
        bootstrap(auroc, b, member, group, n_boot=200)[1]
        > bootstrap(auroc, a, member, group, n_boot=200)[0]
    )
    assert paired_bootstrap(auroc, a, a, member, group, n_boot=50) == (0, 0, 0)


GAME = {"n": 4, "num_prompts": 40, "num_nonmembers": 400, "num_games": 2}


def write_results(d, group, member, scores, seed=3, students=False, kind=None):
    d.mkdir(parents=True)
    metrics = {"config": {"seed": seed, "game": GAME}, **({"students": []} if students else {})}
    (d / "metrics.json").write_text(json.dumps(metrics))
    kinds = {} if kind is None else {"kind": kind}  # None: written before canaries existed
    np.savez(d / "scores.npz", member=member, group=group, likelihood_lira=scores, **kinds)


def test_compare_matches_a_filtered_release_to_its_game_and_agrees_with_its_metrics(tmp_path):
    rng = np.random.default_rng(0)
    units = [f"p{i // 4}" for i in range(160)] + [f"n{i}" for i in range(400)]
    member = np.array(([True] * 160 + [False] * 400) * 2 + [True, False])
    plain = np.array([f"game_{k:02d}/{u}" for k in range(2) for u in units] + ["canary/c"] * 2)
    filtered = np.array([re.sub(r"^game_(\d+)", r"game_\1_matched_32", g) for g in plain])
    kind = np.array(["real"] * 1120 + ["copied"] * 2)
    a, b = rng.normal(size=1122) + member, rng.normal(size=1122) + 0.5 * member
    a[-2:], b[-2:] = 100.0, -100.0  # canaries, left out of every number
    write_results(tmp_path / "filtered", filtered, member, a, kind=kind)
    write_results(tmp_path / "plain", plain, member, b, kind=kind)
    r = compare(tmp_path / "filtered", tmp_path / "plain", n_boot=50)["likelihood_lira"]
    # Point differences are those of each condition's own metrics.json (own groups, own split
    # with the config seed); the intervals are the paired ones on those units.
    real = kind == "real"
    m = member[real]
    own = [
        summarize(s[real], m, g[real], calibration_split(g[real], m, 3), n_boot=10)
        for s, g in ((a, filtered), (b, plain))
    ]
    assert r["auroc"][0] == pytest.approx(own[0]["auroc"] - own[1]["auroc"])
    assert r["tpr_at_1pct_test"][0] == pytest.approx(
        own[0]["tpr_at_1pct_test"] - own[1]["tpr_at_1pct_test"]
    )
    cal = calibration_split(plain[real], m, 3)
    paired = paired_bootstrap(calibrated_tpr, a[real], b[real], m, plain[real], 50, cal=cal)
    assert r["tpr_at_1pct_test"] == pytest.approx(paired)
    # Refused: other members, other non-members, another seed, or the other stage.
    write_results(tmp_path / "flipped", plain, ~member, b, kind=kind)
    others = np.where(np.char.find(plain, "/n") > 0, np.char.add(plain, "x"), plain)
    write_results(tmp_path / "others", others, member, b, kind=kind)
    write_results(tmp_path / "seed", plain, member, b, seed=4, kind=kind)
    write_results(tmp_path / "students", plain, member, b, students=True, kind=kind)
    for other in ("flipped", "others", "seed", "students"):
        with pytest.raises(ValueError):
            compare(tmp_path / "filtered", tmp_path / other)


def test_compare_resamples_whole_games_for_students(tmp_path):
    # The student stage scores a game's members and non-members with that game's own student, so
    # the paired interval must come from whole-game draws, as in its metrics.json.
    rng = np.random.default_rng(0)
    member = np.tile([True] * 8 + [False] * 8, 40)
    group = np.array([f"game_{k:02d}/{u}" for k in range(40) for u in range(16)])
    a, b = rng.normal(size=640) + member, rng.normal(size=640)
    write_results(tmp_path / "a", group, member, a, students=True)
    write_results(tmp_path / "b", group, member, b, students=True)
    games = np.array([g.split("/")[0] for g in group])
    r = compare(tmp_path / "a", tmp_path / "b", n_boot=50)["likelihood_lira"]
    assert r["auroc"] == pytest.approx(paired_bootstrap(auroc, a, b, member, games, 50, joint=True))


def test_compare_pairs_results_written_before_canaries_existed(tmp_path):
    # Older metrics.json have no canaries_per_label; none were planted, so they pair with newer
    # results of the same game, but not with results that planted canaries.
    rng = np.random.default_rng(0)
    group = np.array(
        [f"game_00/p{i // 4}" for i in range(40)] + [f"game_00/n{i}" for i in range(400)]
    )
    member = np.arange(440) < 40
    write_results(tmp_path / "old", group, member, rng.normal(size=440))
    for name, planted in (("new", 0), ("canaries", 4)):
        write_results(tmp_path / name, group, member, rng.normal(size=440))
        metrics = json.loads((tmp_path / name / "metrics.json").read_text())
        metrics["config"]["game"] = {**GAME, "canaries_per_label": planted}
        (tmp_path / name / "metrics.json").write_text(json.dumps(metrics))
    assert "likelihood_lira" in compare(tmp_path / "new", tmp_path / "old", n_boot=20)
    with pytest.raises(ValueError, match="not scored on the same candidates"):
        compare(tmp_path / "canaries", tmp_path / "old")
