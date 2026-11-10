import pytest

from dleak.io import (
    Game,
    Manifest,
    PromptSpec,
    Record,
    Sample,
    read_game,
    read_pool,
    read_release,
    write_game,
    write_pool,
    write_release,
)


def game(**overrides):
    fields = dict(
        n=2,
        seed=0,
        prompts=(PromptSpec("p0", ("a", "b"), "cards"), PromptSpec("p1", ("c", "d"), "transfers")),
        nonmember_ids=("e", "x"),
        planted_ids=("b", "x"),  # b inserted, x held out
    )
    return Game(**{**fields, **overrides})


def manifest(**game_overrides):
    return Manifest(
        run_id="r0",
        method="plain",
        seed=0,
        instruction="Write a new customer message.",
        game=game(**game_overrides),
    )


SAMPLES = [
    Sample("my card hasn't arrived", "cards", "p0"),
    Sample("where is it", "transfers", "p1"),
]


def test_pool_roundtrip(tmp_path):
    records = [Record("a", "hello", "cards", "card_arrival"), Record("b", "héllo 💳", "cards")]
    write_pool(tmp_path / "pool.jsonl", records)
    assert read_pool(tmp_path / "pool.jsonl") == records


def test_pool_duplicate_ids_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        write_pool(tmp_path / "p.jsonl", [Record("a", "x", "l"), Record("a", "y", "l")])


def test_game_roundtrip(tmp_path):
    write_game(tmp_path / "game.json", game())
    assert read_game(tmp_path / "game.json") == game()


def test_release_carries_game_unchanged(tmp_path):
    release = read_release(write_release(tmp_path / "rel", SAMPLES, manifest()))
    assert list(release.samples) == SAMPLES
    assert release.manifest.game == game()
    planted = set(release.manifest.game.planted_ids)
    assert planted & release.manifest.game.member_ids() == {"b"}


def test_adversary_view_has_no_prompt_ids(tmp_path):
    release = read_release(write_release(tmp_path / "rel", SAMPLES, manifest()))
    assert release.public_samples() == [(s.text, s.label) for s in SAMPLES]


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"n": 3}, "n=3"),
        ({"prompts": (PromptSpec("p0", ("a", "a")), PromptSpec("p1", ("c", "d")))}, "distinct"),
        ({"prompts": (PromptSpec("p0", ("a", "b")), PromptSpec("p1", ("b", "d")))}, "reuses"),
        ({"nonmember_ids": ("a", "x")}, "both a member and a non-member"),
        ({"planted_ids": ("z",)}, "planted"),
    ],
)
def test_corrupt_ground_truth_rejected(tmp_path, overrides, error):
    with pytest.raises(ValueError, match=error):
        write_game(tmp_path / "game.json", game(**overrides))
    with pytest.raises(ValueError, match=error):
        write_release(tmp_path / "rel", SAMPLES, manifest(**overrides))


def test_unknown_prompt_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown prompts"):
        write_release(tmp_path / "rel", [Sample("x", "l", "p9")], manifest())


def test_manifest_records_commit_and_time(tmp_path):
    m = read_release(write_release(tmp_path / "rel", SAMPLES, manifest())).manifest
    assert m.git_commit != "unknown"
    assert m.created_at
