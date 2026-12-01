from pathlib import Path

import pytest

from dleak.config import Config, load_config

REPO = Path(__file__).resolve().parents[1]


def write(tmp_path, text):
    path = tmp_path / "c.yaml"
    path.write_text(text)
    return path


def test_dev_small_loads():
    config = load_config(REPO / "configs" / "dev" / "dev_small.yaml")
    assert config.name == "dev_small"
    assert config.paths.results_dir == Path("results/dev_small")


def test_defaults(tmp_path):
    assert load_config(write(tmp_path, "name: x\n")) == Config(name="x")


def test_typo_rejected(tmp_path):
    with pytest.raises(TypeError):
        load_config(write(tmp_path, "name: x\nmodels:\n  techer: foo\n"))


def test_env_vars(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRATCH", "/scratch/me")
    config = load_config(write(tmp_path, "name: x\npaths:\n  results_dir: ${SCRATCH}/dleak\n"))
    assert config.paths.results_dir == Path("/scratch/me/dleak")

    monkeypatch.delenv("SCRATCH")
    with pytest.raises(ValueError, match="unset environment variable"):
        load_config(write(tmp_path, "name: x\npaths:\n  data_dir: ${SCRATCH}/d\n"))
