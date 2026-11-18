from collections import Counter

import numpy as np

from dleak.data.game import make_game
from dleak.eval.candidates import candidates, concat, shuffled
from dleak.eval.metrics import auroc, bootstrap, summarize, tpr_at_fpr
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
    assert "tpr_at_0.1pct" not in summarize(scores, member, group, n_boot=50)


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
