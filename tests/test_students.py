import dataclasses

import pytest

from dleak.config import Config, Training
from dleak.io import StudentInfo, write_student_info
from dleak.students import api
from dleak.students.attacks import parse_example


def test_finished_student_is_reused_only_for_its_own_setting(tmp_path, monkeypatch):
    config = Config(name="t")
    m = config.models
    info = StudentInfo("rel", m.student, m.student_revision, 0, dataclasses.asdict(Training()), 4)
    out = tmp_path / "student"
    write_student_info(out, info)

    def fail(*_):
        raise AssertionError("retrained a finished student")

    monkeypatch.setattr(api, "load_model", fail)
    assert api.train_student("rel", config, out, seed=0) == out
    with pytest.raises(ValueError, match="another release or setting"):
        api.train_student("other_rel", config, out, seed=0)
    with pytest.raises(ValueError, match="another release or setting"):
        api.train_student("rel", config, out, seed=1)
    longer = Config(name="t", training=Training(epochs=5))
    with pytest.raises(ValueError, match="another release or setting"):
        api.train_student("rel", longer, out, seed=0)


def test_parsed_samples_invert_the_training_format():
    text, label = "Where is my card?", "cards"
    continuation = api.example(text, label).removeprefix(api.MESSAGE) + "\nMessage: more"
    assert parse_example(continuation) == (text, label)
    assert parse_example(" no topic line") is None
    assert parse_example(f"{api.TOPIC} cards") is None
