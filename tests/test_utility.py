import json
from pathlib import Path

import pytest

from dleak.config import Config, GameConfig, Generation, Paths
from dleak.data.game import make_game
from dleak.eval import utility
from dleak.generation.methods import load
from dleak.io import (
    Manifest,
    Record,
    Sample,
    StudentInfo,
    read_release,
    write_pool,
    write_release,
    write_student_info,
)

REPO = Path(__file__).resolve().parents[1]
LABELS = ("cash_atm", "transfers")


def records(prefix, per_label):
    return [
        Record(f"{prefix}-{label}-{i:02d}", f"{prefix} {label} {i}", label)
        for label in LABELS
        for i in range(per_label)
    ]


def test_accuracy_reports_each_label_since_labels_are_unbalanced():
    test = [Record(f"a{i}", "x", "cash_atm") for i in range(8)] + [Record("t", "y", "transfers")]
    predicted = ["cash_atm"] * 8 + ["cash_atm"]
    row = utility.accuracy(test, predicted)
    assert row["accuracy"] == pytest.approx(8 / 9)
    assert row["per_label"] == {"cash_atm": 1.0, "transfers": 0.0}
    assert row["test_size"] == 9


def test_real_release_matches_a_generated_release_in_size(tmp_path):
    private = records("p", 30)
    config = Config(
        name="t", game=GameConfig(num_prompts=4), generation=Generation(samples_per_prompt=5)
    )
    rel = read_release(utility.real_release(private, config, tmp_path / "real"))
    assert len(rel.samples) == 4 * 5
    assert rel.manifest.method == "real"
    texts = {r.text: r.label for r in private}
    assert all(texts[s.text] == s.label for s in rel.samples)  # only real private records


def test_student_utility_is_measured_on_the_test_pool(tmp_path, monkeypatch):
    data = tmp_path / "data"
    write_pool(data / "pools" / "test.jsonl", records("test", 3))
    write_pool(data / "pools" / "dev.jsonl", records("dev", 3))
    game_records = records("p", 4)
    game = make_game(game_records, n=2, num_prompts=2, num_nonmembers=2, seed=0)
    manifest = Manifest("game_00", "dp", 0, "", game, {"dp_accounting": {"epsilon": 3.5}})
    rel = write_release(tmp_path / "rel", [Sample("x", "cash_atm", "p0000")], manifest)
    student = tmp_path / "student"
    write_student_info(student, StudentInfo(str(rel), "m", "main", 7, {}, 1))

    scored = []
    monkeypatch.setattr(utility, "student_scorer", lambda *args: "scorer")

    def predict(scorer, texts, labels):
        scored.extend(texts)
        return ["cash_atm"] * len(texts)

    monkeypatch.setattr(utility, "predict_labels", predict)
    config = Config(name="t", device="cpu", paths=Paths(data_dir=data))
    row = utility.evaluate_student(student, config)
    assert set(scored) == {r.text for r in records("test", 3)}  # the test pool and nothing else
    assert row["accuracy"] == 0.5
    assert (row["method"], row["n"], row["epsilon"], row["seed"]) == ("dp", 2, 3.5, 7)
    assert json.loads((student / "utility.json").read_text()) == row


def test_matched_keeps_the_settings_inside_the_band():
    rows = [
        {"method": "plain", "n": 4, "accuracy": 0.70},
        {"method": "plain", "n": 16, "accuracy": 0.82},
        {"method": "dp", "n": 192, "accuracy": 0.79},
    ]
    assert utility.matched(rows, 0.78, 0.85) == {"plain": [rows[1]], "dp": [rows[2]]}


def test_every_config_loads(monkeypatch):
    monkeypatch.setenv("DLEAK_ROOT", "/tmp/dleak")
    paths = sorted((REPO / "configs").glob("*.yaml"))
    for path in paths:
        if path.name != "label_descriptions.yaml":
            assert load(path)[0].name == path.stem
