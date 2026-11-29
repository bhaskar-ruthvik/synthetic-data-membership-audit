import random

import numpy as np
import pytest

from dleak.attacks import likelihood
from dleak.attacks.likelihood import LikelihoodAttack, _nearest, lira_offline, make_shadow_releases
from dleak.config import Attack, Config, GameConfig
from dleak.data.game import make_game
from dleak.eval.candidates import candidates
from dleak.eval.metrics import auroc
from dleak.generation.fake import fake_release
from dleak.io import Record, read_release
from dleak.text import words

LABELS = ("cards", "cash")
VOCAB = [f"w{i}" for i in range(500)]


def pool(prefix, per_label=40, seed=0):
    rng = random.Random(seed)
    return [
        Record(f"{prefix}-{label}-{i:02d}", " ".join(rng.choices(VOCAB, k=10)), label)
        for label in LABELS
        for i in range(per_label)
    ]


PRIVATE, SHADOW, DEV = pool("p"), pool("s", seed=1), pool("d", seed=2)


class OverlapTokenizer:
    def apply_chat_template(self, messages, **_):
        return " ".join(m["content"] for m in messages)


class OverlapScorer:
    """log p(y | prefix) = how many of y's words appear in the prefix."""

    tokenizer = OverlapTokenizer()

    def score(self, pairs):
        lp = [sum(w in set(words(p)) for w in words(y)) for p, y in pairs]
        return np.array(lp, dtype=float), np.array([len(words(y)) for _, y in pairs])


def test_copied_demonstrations_score_highest(tmp_path):
    game = make_game(PRIVATE, n=4, num_prompts=4, num_nonmembers=16, seed=0)
    rel = read_release(fake_release(game, PRIVATE, DEV, tmp_path / "rel", 8, 0.5, seed=0))
    c = candidates(rel, PRIVATE)
    attack = LikelihoodAttack(OverlapScorer(), "Write one.", SHADOW, n=4, top_m=3)
    stats = attack.statistic(rel.public_samples(), c.records)
    released = {t for t, _ in rel.public_samples()}
    copied = np.array([r.text in released for r in c.records]) & c.member
    assert copied.any()
    assert stats[copied].min() > stats[~c.member].max()


def test_one_pass_matches_separate_releases(tmp_path):
    game = make_game(PRIVATE, n=4, num_prompts=4, num_nonmembers=16, seed=0)
    a = read_release(fake_release(game, PRIVATE, DEV, tmp_path / "a", 8, 0.5, seed=0))
    b = read_release(fake_release(game, PRIVATE, DEV, tmp_path / "b", 8, 0.5, seed=1))
    c = candidates(a, PRIVATE)
    attack = LikelihoodAttack(OverlapScorer(), "Write one.", SHADOW, n=4, top_m=3)
    jobs = [(a.public_samples(), c.records), (b.public_samples(), c.records[:5])]
    together = attack.statistics(jobs)
    for job, stats in zip(jobs, together, strict=True):
        np.testing.assert_array_equal(stats, attack.statistic(*job))


def test_lira_removes_candidate_offsets():
    rng = np.random.default_rng(0)
    member = np.arange(400) < 200
    offset = rng.normal(scale=5, size=400)  # some candidates raise every sample's likelihood
    target = offset + member + rng.normal(scale=0.1, size=400)
    shadows = offset + rng.normal(scale=0.1, size=(8, 400))
    assert auroc(target, member) < 0.7
    assert auroc(lira_offline(target, shadows), member) > 0.95


def test_lira_needs_two_shadows():
    with pytest.raises(ValueError, match="at least 2"):
        lira_offline(np.zeros(3), np.zeros((1, 3)))


def test_nearest_samples_come_first():
    released = {"cards": ["w1 w2 w3", "w7 w8 w9", "w1 w2 w9"]}
    x = Record("x", "w1 w2 w3", "cards")
    assert _nearest(released, [x], 2) == [["w1 w2 w3", "w1 w2 w9"]]


def test_shadow_releases_come_from_shadow_pool_only(tmp_path, monkeypatch):
    games = []

    def fake_generate(game, records, method, config, out_dir, seed):
        games.append(game)
        return out_dir

    monkeypatch.setattr(likelihood, "generate_release", fake_generate)
    config = Config(name="t", game=GameConfig(n=4, num_prompts=4), attack=Attack(num_shadows=3))
    make_shadow_releases(SHADOW, config, tmp_path, seed=0)
    shadow_ids = {r.id for r in SHADOW}
    assert len(games) == 3
    assert all(g.member_ids() <= shadow_ids for g in games)
    assert len({frozenset(g.member_ids()) for g in games}) == 3


class RecordingScorer(OverlapScorer):
    def __init__(self):
        self.pairs = []

    def score(self, pairs):
        self.pairs += pairs
        return super().score(pairs)


def number_attack(scorer, demonstrations=True):
    from dleak.generation.settings import Numbers

    settings = Numbers(demonstrations=demonstrations)
    return LikelihoodAttack(scorer, "Write one.", SHADOW, n=4, top_m=1, numbers=settings)


def test_number_attack_scores_replies_under_the_number_prompt_of_their_start():
    scorer = RecordingScorer()
    samples = [
        ("101, 102, 103, 7, 8", "cards"),
        ("201, 202, 203, 9", "cards"),
        ("301, 302, 303, 5", "cash"),
    ]
    x = PRIVATE[0]  # a cards record
    number_attack(scorer).statistic(samples, [x])
    # Every released sample of x's label is used (not top_m), with and without x.
    assert len(scorer.pairs) == 2 * 2
    with_x, without_x = scorer.pairs[:2], scorer.pairs[2:]
    assert [y for _, y in with_x] == ["7, 8", "9"] == [y for _, y in without_x]
    for (p, _), (q, _), begin in zip(
        with_x, without_x, ["101, 102, 103", "201, 202, 203"], strict=True
    ):
        assert f"starts with: {begin}." in p and f"starts with: {begin}." in q
        assert x.text in p and x.text not in q


def test_number_attack_shows_demonstrations_on_the_control_release():
    # The control release had no demonstrations, but the attack's question is the same: does the
    # release look more likely with x in the prompt?
    scorer = RecordingScorer()
    x = PRIVATE[0]
    number_attack(scorer, demonstrations=False).statistic([("101, 102, 103, 7", "cards")], [x])
    assert x.text in scorer.pairs[0][0]


def test_number_attack_finds_a_member_whose_numbers_reach_the_replies():
    numbered = [Record(f"p-cards-n{i}", f"card {100 + i} {200 + i}", "cards") for i in range(6)]
    samples = [("111, 222, 333, 100, 200", "cards")]  # the reply repeats numbered[0]'s numbers
    stats = number_attack(OverlapScorer()).statistic(samples, numbered)
    assert stats[0] > max(stats[1:])
