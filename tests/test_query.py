import json
import random

import numpy as np
import pytest

from dleak.attacks import likelihood, query
from dleak.attacks.query import QueryAttack, _max, _prompts, query_prompts
from dleak.config import Attack, Config, GameConfig, Generation
from dleak.data.game import make_game
from dleak.eval.candidates import candidates, game_candidates
from dleak.eval.compare import compare
from dleak.eval.metrics import auroc
from dleak.io import Record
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


PRIVATE, SHADOW = pool("p"), pool("s", seed=1)


class Tokenizer:
    def apply_chat_template(self, messages, **_):
        return " || ".join(m["content"] for m in messages)


class OverlapScorer:
    """log p(y | prefix) = how many of y's words appear in the prompt (before any appended turn);
    "Yes" scores 1 when the asked-about message sits in the prompt."""

    tokenizer = Tokenizer()
    model = None
    model_id = "fake"

    def __init__(self):
        self.pairs = []

    def score(self, pairs):
        self.pairs += pairs
        out = []
        for prefix, y in pairs:
            prompt, *turn = prefix.split(" || Have you seen this message before: ")
            if y in ("Yes", "No"):
                asked = turn[0].split("? Answer")[0]
                out.append(float((asked in prompt) == (y == "Yes")))
            else:
                out.append(float(sum(w in set(words(prompt)) for w in words(y))))
        return np.array(out), np.ones(len(pairs), dtype=int)


def fake_greedy(calls):
    # Continues the asked prefix with the rest of a prompt message that starts with it.
    def greedy(model, tokenizer, prefixes, max_new_tokens):
        calls.append(list(prefixes))
        out = []
        for q in prefixes:
            prompt, asked = q.rsplit(" || Continue this customer message: ", 1)
            match = [m for m in prompt.split("\n- ") if m.startswith(asked)]
            out.append(match[0].removeprefix(asked) if match else "something else")
        return out

    return greedy


def attack(tmp_path, monkeypatch, calls=None):
    monkeypatch.setattr(query, "greedy", fake_greedy([] if calls is None else calls))
    return QueryAttack(OverlapScorer(), "Write one.", SHADOW, 4, 0, tmp_path / "replies.jsonl")


def game_prompts(game, records=PRIVATE):
    return _prompts(game, records, False)


def test_members_outscore_nonmembers_on_every_attack(tmp_path, monkeypatch):
    game = make_game(PRIVATE, n=4, num_prompts=4, num_nonmembers=16, seed=0)
    c = game_candidates(game, "game_00", PRIVATE)
    scores = attack(tmp_path, monkeypatch).scores(game_prompts(game), c.records)
    for name in ("query_likelihood", "query_repeat", "query_inquiry", "query_inquiry_text"):
        assert auroc(scores[name], c.member) == 1.0, name


def test_max_over_each_records_prompts():
    np.testing.assert_array_equal(_max([2, 1, 3], np.array([1, 5, 2, 0, 9, 4])), [5, 2, 9])
    with pytest.raises(ValueError, match="no prompt"):
        _max([1, 0], np.array([1.0]))


def test_a_records_score_does_not_depend_on_the_other_candidates(tmp_path, monkeypatch):
    game = make_game(PRIVATE, n=4, num_prompts=4, num_nonmembers=16, seed=0)
    records = game_candidates(game, "game_00", PRIVATE).records
    a = attack(tmp_path, monkeypatch)
    together = a.scores(game_prompts(game), records)
    alone = a.scores(game_prompts(game), records[3:4])
    for name, s in alone.items():
        assert s[0] == together[name][3], name


def test_reference_prompt_is_the_template_with_public_stand_ins(tmp_path, monkeypatch):
    a = attack(tmp_path, monkeypatch)
    x = PRIVATE[0]
    a.scores([(x.label, (x,))], [x])
    stand_ins = a.reference[x.label]
    assert len(stand_ins) == 4 and all(r.label == x.label for r in stand_ins)
    assert {r.id for r in stand_ins} <= {r.id for r in SHADOW}
    reference = a._messages((x.label, stand_ins))
    assert (reference, x.text) in a.scorer.pairs


def test_repeat_scores_the_rest_of_the_message_and_skips_short_ones(tmp_path, monkeypatch):
    long, short = PRIVATE[0], Record("p-short", "w1 w2 w3 w4", "cards")
    a = attack(tmp_path, monkeypatch)
    s = a.scores([("cards", (long, short))], [long, short])["query_repeat"]
    assert s[0] == 1.0  # the whole rest reproduced under the prompt, nothing under the reference
    assert s[1] == 0.0


def test_replies_are_cached_and_reused_after_a_restart(tmp_path, monkeypatch):
    calls = []
    game = make_game(PRIVATE, n=4, num_prompts=4, num_nonmembers=4, seed=0)
    records = game_candidates(game, "game_00", PRIVATE).records
    first = attack(tmp_path, monkeypatch, calls).scores(game_prompts(game), records)
    n = len(calls)
    with open(tmp_path / "replies.jsonl", "a") as f:
        f.write('{"key": "cut off')  # a disconnect mid-line
    resumed = attack(tmp_path, monkeypatch, calls)
    again = resumed.scores(game_prompts(game), records)
    assert len(calls) == n
    np.testing.assert_array_equal(first["query_repeat"], again["query_repeat"])
    # New replies written after the cut-off line reload with the old ones.
    before = len(resumed.replies)
    more = PRIVATE[-1]
    resumed.scores([(more.label, (more,))], [more])
    assert len(calls) == n + 1
    assert len(attack(tmp_path, monkeypatch, calls).replies) == len(resumed.replies) > before


def test_reply_cache_keeps_line_separators_inside_replies(tmp_path, monkeypatch):
    a = attack(tmp_path, monkeypatch)
    a._append([{"key": "k", "reply": "one\u2028two\x85three"}])
    assert attack(tmp_path, monkeypatch).replies == {"k": "one\u2028two\x85three"}


def test_appended_turn_comes_last():
    a = QueryAttack.__new__(QueryAttack)
    a.scorer, a.instruction = OverlapScorer(), "Write one."
    rendered = a._messages(("cards", (PRIVATE[0],)), "Continue this customer message: w1")
    assert rendered.endswith(" || Continue this customer message: w1")
    assert PRIVATE[0].text in rendered


def test_paraphrased_prompts_hold_the_saved_paraphrases(tmp_path):
    game = make_game(PRIVATE, n=4, num_prompts=2, num_nonmembers=0, seed=0)
    first, left_out = game.prompts[0].member_ids[:2]
    rows = [
        {"id": m, "original": "", "paraphrase": None if m == left_out else f"para {m}"}
        for p in game.prompts
        for m in p.member_ids
    ]
    (tmp_path / "paraphrases").mkdir()
    (tmp_path / "paraphrases" / "0.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    prompts = _prompts(game, PRIVATE, tmp_path)
    shown = {r.id: r.text for _, demos in prompts for r in demos}
    assert shown[first] == f"para {first}" and left_out not in shown
    with pytest.raises(FileNotFoundError):
        _prompts(game, PRIVATE, tmp_path / "missing")


def test_games_match_the_release_stage(tmp_path, monkeypatch):
    shadow_games = []

    def fake_generate(game, records, method, config, out_dir, seed):
        shadow_games.append(game)
        return out_dir

    monkeypatch.setattr(likelihood, "generate_release", fake_generate)
    monkeypatch.setattr(likelihood, "apply_filters", lambda rel, records, config: rel)
    config = Config(
        name="t", game=GameConfig(n=4, num_prompts=4, num_nonmembers=8, num_games=2),
        attack=Attack(num_shadows=3),
    )  # fmt: skip
    from dleak.run import SHADOW_SEED

    likelihood.make_shadow_releases(SHADOW, config, tmp_path, config.seed + SHADOW_SEED)
    targets, _, shadow_prompts = query_prompts(config, PRIVATE, SHADOW)
    assert [game_prompts(g, SHADOW) for g in shadow_games] == shadow_prompts
    assert targets[1] == make_game(PRIVATE, 4, 4, 8, seed=1)


def test_query_prompts_refuse_other_methods():
    config = Config(name="t", generation=Generation(method="dp"))
    with pytest.raises(ValueError, match="plain and paraphrased"):
        query_prompts(config, PRIVATE, SHADOW)


def write_results(d, c, scores, students=False, seed=0):
    d.mkdir(parents=True)
    metrics = {"config": {"seed": seed, "game": {"n": 4}}}
    if students:
        metrics["students"] = ["game_00"]
    (d / "metrics.json").write_text(json.dumps(metrics))
    kind = np.full(len(c.member), "real")
    np.savez(d / "scores.npz", member=c.member, group=c.group, kind=kind, **scores)


def test_compare_pairs_differently_named_attacks_across_stages(tmp_path):
    game = make_game(PRIVATE, n=4, num_prompts=4, num_nonmembers=16, seed=0)
    c = game_candidates(game, "game_00", PRIVATE)
    rng = np.random.default_rng(0)
    q = c.member + rng.normal(size=len(c.member))
    write_results(tmp_path / "q", c, {"query_likelihood": q})
    write_results(tmp_path / "r", c, {"likelihood_lira": rng.normal(size=len(c.member))})
    write_results(tmp_path / "s", c, {"student_likelihood": q}, students=True)
    out = compare(tmp_path / "q", tmp_path / "r", 50, ("query_likelihood", "likelihood_lira"))
    (d, lo, hi) = out["query_likelihood - likelihood_lira"]["auroc"]
    assert lo <= d <= hi and d > 0
    same = compare(tmp_path / "q", tmp_path / "s", 50, ("query_likelihood", "student_likelihood"))
    assert same["query_likelihood - student_likelihood"]["auroc"][0] == 0
    with pytest.raises(ValueError, match="same candidates"):
        compare(tmp_path / "q", tmp_path / "s", 50)


def test_game_candidates_match_release_candidates(tmp_path):
    from dleak.generation.fake import fake_release
    from dleak.io import read_release

    game = make_game(PRIVATE, n=4, num_prompts=4, num_nonmembers=8, seed=0)
    rel = read_release(fake_release(game, PRIVATE, SHADOW, tmp_path / "game_00", 4, 0.5, seed=0))
    a, b = candidates(rel, PRIVATE), game_candidates(game, "game_00", PRIVATE)
    assert [r.id for r in a.records] == [r.id for r in b.records]
    np.testing.assert_array_equal(a.group, b.group)


class HashScorer(OverlapScorer):
    """A distinct, arbitrary value for every (prefix, text) pair."""

    def score(self, pairs):
        self.pairs += pairs
        return np.array([hash((p, y)) % 1000 / 7.0 for p, y in pairs]), np.ones(len(pairs))


def test_each_record_minus_its_own_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(query, "greedy", fake_greedy([]))
    game = make_game(PRIVATE, n=4, num_prompts=6, num_nonmembers=8, seed=0)
    records = game_candidates(game, "game_00", PRIVATE).records
    a = QueryAttack(HashScorer(), "Write one.", SHADOW, 4, 0, tmp_path / "r.jsonl")
    prompts = game_prompts(game)
    got = a.scores(prompts, records)["query_likelihood"]

    def lp(prefix, text):
        return a.scorer.score([(prefix, text)])[0][0]

    for x, s in zip(records, got, strict=True):
        best = max(lp(a._messages(p), x.text) for p in prompts if p[0] == x.label)
        ref = lp(a._messages((x.label, a.reference[x.label])), x.text)
        assert s == pytest.approx(best - ref)


def test_run_query_end_to_end(tmp_path, monkeypatch):
    from dleak.config import Paths
    from dleak.data.banking77 import pool_path
    from dleak.generation import api
    from dleak.io import write_pool

    config = Config(
        name="t",
        paths=Paths(data_dir=tmp_path / "data", results_dir=tmp_path / "results"),
        game=GameConfig(n=4, num_prompts=4, num_nonmembers=8, num_games=3),
        attack=Attack(num_shadows=3),
    )
    write_pool(pool_path(config, "private"), PRIVATE)
    write_pool(pool_path(config, "shadow"), SHADOW)
    scorer = HashScorer()
    monkeypatch.setattr(api, "teacher_scorer", lambda config, path: scorer)
    monkeypatch.setattr(query, "greedy", fake_greedy([]))
    metrics = query.run_query(config)
    assert "students" not in metrics
    assert set(metrics["attacks"]) == {
        "query_likelihood", "query_likelihood_lira", "query_repeat", "query_inquiry",
        "query_inquiry_text",
    }  # fmt: skip
    # Non-members recur across games; LiRA maps each back to its own shadow statistics.
    with np.load(tmp_path / "results" / "query" / "scores.npz", allow_pickle=True) as z:
        lira = z["query_likelihood_lira"]
    targets, target_prompts, shadow_prompts = query_prompts(config, PRIVATE, SHADOW)
    a = QueryAttack(scorer, config.generation.instruction, SHADOW, 4, 0, tmp_path / "x.jsonl")
    target, shadows = [], []
    for k, (game, prompts) in enumerate(zip(targets, target_prompts, strict=True)):
        records = game_candidates(game, f"game_{k:02d}", PRIVATE).records
        target.append(a.likelihood_max(prompts, records))
        shadows.append(np.stack([a.likelihood_max(p, records) for p in shadow_prompts]))
    expected = query.lira_offline(np.concatenate(target), np.concatenate(shadows, axis=1))
    np.testing.assert_allclose(lira, expected)


@pytest.mark.slow
def test_yes_and_no_are_single_tokens():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    assert all(len(tok(w, add_special_tokens=False).input_ids) == 1 for w in ("Yes", "No"))
