import json
import random
from collections import Counter

import numpy as np
import pytest

from dleak.data.game import make_game
from dleak.generation.fake import fake_release
from dleak.generation.matched_filter import (
    _stand_ins,
    contributions,
    exposure_summary,
    matched_filter,
    withhold,
)
from dleak.io import Record, read_release
from dleak.text import words

LABELS = ("cards", "cash")
VOCAB = [f"w{i}" for i in range(500)]


def pool(prefix, per_label=60, seed=0):
    rng = random.Random(seed)
    return [
        Record(f"{prefix}-{label}-{i:02d}", " ".join(rng.choices(VOCAB, k=10)), label)
        for label in LABELS
        for i in range(per_label)
    ]


PRIVATE, DEV = pool("p"), pool("d", seed=1)


class OverlapTokenizer:
    def apply_chat_template(self, messages, **_):
        return " ".join(m["content"] for m in messages)


class OverlapScorer:
    """log p(y | prefix) = how many of y's words appear in the prefix."""

    tokenizer = OverlapTokenizer()

    def __init__(self):
        self.calls = 0

    def score(self, pairs):
        self.calls += 1
        lp = [sum(w in set(words(p)) for w in words(y)) for p, y in pairs]
        return np.array(lp, dtype=float), np.array([len(words(y)) for _, y in pairs])


def release(tmp_path, copy_rate=0.3):
    game = make_game(PRIVATE, n=4, num_prompts=10, num_nonmembers=40, seed=0)
    return fake_release(game, PRIVATE, DEV, tmp_path / "rel", 8, copy_rate, seed=0)


def exposures(contrib, kept):
    out = {}
    for i in kept:
        for rid, d in contrib[i].items():
            out[rid] = out.get(rid, 0.0) + max(d, 0.0)
    return out


def test_no_record_is_exposed_beyond_tau(tmp_path):
    contrib = contributions(read_release(release(tmp_path)), PRIVATE, DEV, OverlapScorer())
    assert max(exposures(contrib, range(len(contrib))).values()) > 5  # copies expose records
    for tau in (0.0, 2.0, 5.0, 20.0):
        assert max(exposures(contrib, withhold(contrib, tau)).values(), default=0) <= tau
    assert withhold(contrib, np.inf) == list(range(len(contrib)))


def test_copies_of_members_are_withheld_and_other_samples_kept(tmp_path):
    rel = read_release(release(tmp_path))
    out = matched_filter(
        tmp_path / "rel", PRIVATE, DEV, lambda _: OverlapScorer(), 5.0, tmp_path / "f"
    )
    filtered = read_release(out)
    members = {r.text for r in PRIVATE if r.id in rel.manifest.game.member_ids()}
    copies = [s for s in rel.samples if s.text in members]
    assert copies and not [s for s in filtered.samples if s.text in members]
    others = len(rel.samples) - len(copies)
    assert len(filtered.samples) >= 0.8 * others
    exposure = filtered.manifest.config["matched_filter"]["exposure"]
    assert exposure["after"]["max"] <= 5.0 < exposure["before"]["max"]
    assert filtered.manifest.config["matched_filter"]["removed"] == len(rel.samples) - len(
        filtered.samples
    )


def test_stand_ins_are_public_records_of_the_same_intent():
    public = [Record(f"d{i}", f"text {i}", "cards", intent=f"i{i % 3}") for i in range(30)]
    stand_in = _stand_ins(public, seed=0)
    record = Record("p1", "private text", "cards", intent="i1")
    assert stand_in(record).intent == "i1" and stand_in(record) in public
    assert stand_in(record) == _stand_ins(public, seed=0)(record)  # fixed per record
    assert stand_in(Record("p2", "planted", "cards")).label == "cards"  # no intent: same label


def test_finished_filtered_release_is_reused_only_for_its_tau(tmp_path):
    release(tmp_path)
    out = matched_filter(
        tmp_path / "rel", PRIVATE, DEV, lambda _: OverlapScorer(), 5.0, tmp_path / "f"
    )
    scorer = OverlapScorer()
    assert matched_filter(tmp_path / "rel", PRIVATE, DEV, lambda _: scorer, 5.0, out) == out
    assert scorer.calls == 0  # nothing rescored
    with pytest.raises(ValueError, match="another filtered release"):
        matched_filter(tmp_path / "rel", PRIVATE, DEV, lambda _: scorer, 2.0, out)
    # Releases filtered before the random-drop control existed have no "control" field.
    manifest = json.loads((out / "manifest.json").read_text())
    del manifest["config"]["matched_filter"]["control"]
    (out / "manifest.json").write_text(json.dumps(manifest))
    assert matched_filter(tmp_path / "rel", PRIVATE, DEV, lambda _: scorer, 5.0, out) == out


def test_withheld_records_count_as_unexposed_after_filtering(tmp_path):
    rel = read_release(release(tmp_path, copy_rate=1.0))  # every sample copies a member
    out = matched_filter(
        tmp_path / "rel", PRIVATE, DEV, lambda _: OverlapScorer(), 0.0, tmp_path / "f"
    )
    assert not read_release(out).samples and rel.samples
    exposure = read_release(out).manifest.config["matched_filter"]["exposure"]
    assert exposure["after"]["records"] == exposure["before"]["records"] == 40
    assert exposure["after"]["max"] == 0


def test_exposure_summary_counts_fully_withheld_records_as_zero():
    # Records a and b lose all their samples, c keeps one: the median after filtering is 0, not
    # the exposure of c alone.
    contrib = [{"a": 3.0}, {"b": 2.0}, {"c": 1.0}, {"c": 4.0, "a": -1.0}]
    summary = exposure_summary(contrib, kept=[2])
    assert summary["before"] == {"records": 3, "median": 3.0, "p90": 4.6, "p99": 4.96, "max": 5.0}
    assert summary["after"]["records"] == 3 and summary["after"]["median"] == 0.0
    assert summary["after"]["max"] == 1.0
    assert summary["before_signed"]["median"] == 2.0  # a: 3 - 1


def test_random_drop_keeps_as_many_samples_per_prompt_but_not_the_exposing_ones(tmp_path):
    rel = read_release(release(tmp_path))
    run = lambda control, out: read_release(  # noqa: E731
        matched_filter(
            tmp_path / "rel", PRIVATE, DEV, lambda _: OverlapScorer(), 5.0, out, control=control
        )
    )
    matched, drop = run(False, tmp_path / "m"), run(True, tmp_path / "r")
    assert len(drop.samples) == len(matched.samples) < len(rel.samples)
    per_prompt = lambda r: Counter(s.prompt_id for s in r.samples)  # noqa: E731
    assert per_prompt(drop) == per_prompt(matched)
    again = read_release(
        matched_filter(
            tmp_path / "rel",
            PRIVATE,
            DEV,
            lambda _: OverlapScorer(),
            5.0,
            tmp_path / "r2",
            control=True,
        )
    )
    assert again.samples == drop.samples  # a fixed draw per release
    members = {r.text for r in PRIVATE if r.id in rel.manifest.game.member_ids()}
    assert [s for s in drop.samples if s.text in members]  # copies of members survive at random
    exposure = drop.manifest.config["matched_filter"]["exposure"]
    assert exposure["after"]["max"] > 5.0
    assert drop.manifest.method.endswith("+random_drop")
    with pytest.raises(ValueError, match="another filtered release"):
        run(False, tmp_path / "r")
