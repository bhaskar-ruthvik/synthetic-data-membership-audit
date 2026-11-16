from dleak.config import Config
from dleak.io import StudentInfo, write_student_info
from dleak.students import api


def test_finished_student_is_not_retrained(tmp_path, monkeypatch):
    info = StudentInfo("rel", "m", "main", 0, {}, 4)
    write_student_info(tmp_path / "student", info)

    def fail(*_):
        raise AssertionError("retrained a finished student")

    monkeypatch.setattr(api, "load_model", fail)
    out = tmp_path / "student"
    assert api.train_student("rel", Config(name="t"), out, seed=0) == out
