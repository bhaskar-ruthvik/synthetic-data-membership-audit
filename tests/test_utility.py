import json
from pathlib import Path

import pytest

from dleak.config import Config, GameConfig, Generation, Paths
from dleak.data.game import make_game
from dleak.eval import utility
from dleak.generation.methods import load
from dleak.generation.settings import DP, Methods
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
    rel = read_release(utility.real_release(private, config, Methods(), tmp_path / "real"))
    assert len(rel.samples) == 4 * 5
    assert rel.manifest.method == "real"
    texts = {r.text: r.label for r in private}
    assert all(texts[s.text] == s.label for s in rel.samples)  # only real private records
    # Under a DP condition it matches the DP release's size, and a different size is refused.
    dp_config = Config(name="t", game=GameConfig(num_prompts=2), generation=Generation(method="dp"))
    dp_methods = Methods(dp=DP(samples_per_prompt=12))
    dp_rel = utility.real_release(private, dp_config, dp_methods, tmp_path / "real_dp")
    assert len(read_release(dp_rel).samples) == 2 * 12
    with pytest.raises(ValueError, match="another size"):
        utility.real_release(private, dp_config, Methods(dp=DP(samples_per_prompt=8)), dp_rel)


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
    write_student_info(tmp_path / "shadow_00", StudentInfo(str(rel), "m", "main", 9, {}, 1))
    (row,) = utility.evaluate_students(tmp_path, config)  # target students only, from any folder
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
