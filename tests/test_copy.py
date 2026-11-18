import random

import numpy as np
import pytest

from dleak.attacks.copy import copy_scores
from dleak.data.game import make_game
from dleak.eval.candidates import candidates
from dleak.eval.metrics import auroc
from dleak.generation.copy_filter import copy_filter
from dleak.generation.fake import fake_release
from dleak.io import Record, read_release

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


def release(tmp_path, copy_rate, name="rel"):
    game = make_game(PRIVATE, n=4, num_prompts=10, num_nonmembers=40, seed=0)
    return fake_release(game, PRIVATE, DEV, tmp_path / name, 8, copy_rate, seed=0)


def test_copy_attack_detects_copied_members(tmp_path):
    rel = read_release(release(tmp_path, copy_rate=0.5))
    c = candidates(rel, PRIVATE)
    scores = copy_scores(rel.public_samples(), c.records)
    released = {text for text, _ in rel.public_samples()}
    copied = np.array([r.text in released for r in c.records]) & c.member
    assert copied.sum() > 0
    assert (scores[copied] == 10).all()  # whole 10-word record found
    assert (scores[~c.member] < 10).all()


def test_copy_attack_at_chance_without_copies(tmp_path):
    rel = read_release(release(tmp_path, copy_rate=0.0))
    c = candidates(rel, PRIVATE)
    scores = copy_scores(rel.public_samples(), c.records)
    assert abs(auroc(scores, c.member) - 0.5) < 0.15


def test_copy_filter_removes_every_copy(tmp_path):
    filtered = read_release(copy_filter(release(tmp_path, 0.5), PRIVATE, tmp_path / "filtered"))
    private_texts = {r.text for r in PRIVATE}
    assert filtered.samples
    assert not any(s.text in private_texts for s in filtered.samples)
    assert filtered.manifest.game == read_release(tmp_path / "rel").manifest.game
    assert filtered.manifest.method == "fake+copy_filter"


def test_copy_filter_catches_short_records(tmp_path):
    short = [Record(f"s{i}", f"lost my card {i}", "cards") for i in range(8)]
    game = make_game(short, n=2, num_prompts=2, num_nonmembers=2, seed=0)
    rel = fake_release(game, short, DEV, tmp_path / "rel", 4, 1.0, seed=0)
    assert not read_release(copy_filter(rel, short, tmp_path / "filtered")).samples


def test_finished_filtered_release_is_reused_only_for_its_source(tmp_path):
    out = copy_filter(release(tmp_path, 0.5), PRIVATE, tmp_path / "filtered")
    before = (out / "manifest.json").read_text()
    assert copy_filter(tmp_path / "rel", PRIVATE, out) == out
    assert (out / "manifest.json").read_text() == before
    with pytest.raises(ValueError, match="another filtered release"):
        copy_filter(tmp_path / "rel", PRIVATE, out, min_words=4)
