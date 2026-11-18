import json
import random
from collections import Counter

import numpy as np
import pytest

from dleak import run
from dleak.attacks.copy import copy_scores
from dleak.config import Config
from dleak.data.canaries import RUNGS, add_copies, make_canaries, rung, secret
from dleak.data.game import make_game
from dleak.eval.candidates import candidates, concat
from dleak.eval.metrics import auroc
from dleak.generation.fake import fake_release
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
FILLER = pool("f", seed=2)  # fake release text, apart from the records canaries are built from
CANARIES = make_canaries(DEV, per_label=4, seed=0)


def test_ladder_has_every_rung_per_label_from_distinct_public_records():
    assert Counter((rung(c.id), c.label) for c in CANARIES) == {
        (r, label): 4 for r in RUNGS for label in LABELS
    }
    assert len({c.id for c in CANARIES}) == len(CANARIES)
    dev_texts = {r.text for r in DEV}
    assert all(c.text in dev_texts for c in CANARIES if rung(c.id) == "copied")
    assert not any(c.text in dev_texts for c in CANARIES if rung(c.id) != "copied")
    assert make_canaries(DEV, per_label=4, seed=0) == CANARIES
    assert rung(PRIVATE[0].id) is None


def test_perplexity_canaries_end_in_words_no_record_uses():
    vocab = {w for r in PRIVATE + DEV for w in words(r.text)}
    for c in CANARIES:
        if rung(c.id) == "perplexity":
            assert not set(words(c.text)[6:]) & vocab


def test_every_rung_and_label_is_half_inserted_half_held_out():
    game = make_game(PRIVATE, n=4, num_prompts=8, num_nonmembers=20, seed=0, planted=CANARIES)
    members, nonmembers = game.member_ids(), set(game.nonmember_ids)
    for r in RUNGS:
        for label in LABELS:
            ids = {c.id for c in CANARIES if rung(c.id) == r and c.label == label}
            assert len(ids & members) == len(ids & nonmembers) == 2


def test_copied_canaries_are_found_by_the_copy_attack(tmp_path):
    game = make_game(PRIVATE, n=4, num_prompts=8, num_nonmembers=20, seed=0, planted=CANARIES)
    records = PRIVATE + CANARIES
    rel = fake_release(game, records, FILLER, tmp_path / "rel", 4, 0.0, seed=0)  # no other copying
    out = read_release(add_copies(rel, CANARIES, tmp_path / "rel_copies"))
    c = candidates(out, records)
    copied = np.array([rung(r.id) == "copied" for r in c.records])
    scores = copy_scores(out.public_samples(), c.records)
    assert auroc(scores[copied], c.member[copied]) == 1.0
    assert out.manifest.config["canary_copies"] == 4  # half of 4 per label, 2 labels
    holder = {m: p.prompt_id for p in game.prompts for m in p.member_ids}
    by_text = {c.text: c.id for c in CANARIES if rung(c.id) == "copied"}
    added = out.samples[len(read_release(rel).samples) :]
    assert all(s.prompt_id == holder[by_text[s.text]] for s in added)  # in its own prompt
    other = make_game(PRIVATE, n=4, num_prompts=8, num_nonmembers=20, seed=1, planted=CANARIES)
    rel_b = fake_release(other, records, FILLER, tmp_path / "rel_b", 4, 0.0, seed=1)
    with pytest.raises(ValueError, match="another release"):
        add_copies(rel_b, CANARIES, tmp_path / "rel_copies")


def test_detail_canaries_each_carry_their_own_name():
    names = [
        c.text.split("My name is ")[1].split(",")[0] for c in CANARIES if rung(c.id) == "detail"
    ]
    assert len(names) == len(set(names)) == 8


def test_real_records_and_each_rung_are_reported_apart(tmp_path):
    records = PRIVATE + CANARIES
    parts = []
    for k in range(6):  # canaries recur in every game, inserted in some and held out in others
        game = make_game(PRIVATE, n=4, num_prompts=8, num_nonmembers=40, seed=k, planted=CANARIES)
        rel = fake_release(game, records, FILLER, tmp_path / f"rel{k}", 4, 0.0, seed=k)
        parts.append(candidates(read_release(rel), records))
    c = concat(parts)
    # An attack that knows canary membership exactly and nothing about real records.
    known = np.array(
        [float(m) if rung(r.id) else 0.0 for r, m in zip(c.records, c.member, strict=True)]
    )
    metrics = run._write_metrics(tmp_path, Config(name="t"), c, {"known": known}, {})
    assert metrics["attacks"]["known"]["attack"]["auroc"] == 0.5
    real = sum(rung(r.id) is None for r in c.records)
    assert (
        metrics["attacks"]["known"]["attack"]["members"]
        + metrics["attacks"]["known"]["attack"]["nonmembers"]
        == real
    )
    for r in RUNGS:
        assert metrics["canaries"][r]["known"]["attack"]["auroc"] == 1.0
    assert json.loads((tmp_path / "metrics.json").read_text())["canaries"].keys() == set(RUNGS)


def test_secret_is_the_planted_part_of_each_canary():
    for c in CANARIES:
        part = secret(c)
        assert c.text.endswith(part)
        if rung(c.id) == "perplexity":
            assert len(part.split()) == 5  # four random strings and a number
        if rung(c.id) == "detail":
            assert part.startswith("My name is ")
    assert secret(PRIVATE[0]) == PRIVATE[0].text
