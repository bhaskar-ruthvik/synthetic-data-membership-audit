import importlib

import dleak

SUBPACKAGES = ["data", "generation", "students", "attacks", "eval"]


def test_version():
    assert dleak.__version__ == "0.1.0"


def test_subpackages_import():
    for name in SUBPACKAGES:
        importlib.import_module(f"dleak.{name}")
