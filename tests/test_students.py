from dleak.config import Config
from dleak.io import StudentInfo, write_student_info
from dleak.students import api
from dleak.students.attacks import parse_example


def test_finished_student_is_not_retrained(tmp_path, monkeypatch):
    info = StudentInfo("rel", "m", "main", 0, {}, 4)
    write_student_info(tmp_path / "student", info)

    def fail(*_):
        raise AssertionError("retrained a finished student")

    monkeypatch.setattr(api, "load_model", fail)
    out = tmp_path / "student"
    assert api.train_student("rel", Config(name="t"), out, seed=0) == out


def test_parsed_samples_invert_the_training_format():
    text, label = "Where is my card?", "cards"
    continuation = api.example(text, label).removeprefix(api.MESSAGE) + "\nMessage: more"
    assert parse_example(continuation) == (text, label)
    assert parse_example(" no topic line") is None
    assert parse_example(f"{api.TOPIC} cards") is None
