import pytest

from dleak.io import (
    Manifest,
    PromptSpec,
    Record,
    Sample,
    read_pool,
    read_release,
    write_pool,
    write_release,
)


def manifest(**overrides):
    fields = dict(
        run_id="r0",
        method="plain",
        n=2,
        seed=0,
        instruction="Write a new customer message.",
        prompts=(PromptSpec("p0", ("a", "b"), "cards"), PromptSpec("p1", ("c", "d"), "transfers")),
        planted_ids=("b", "x"),  # b inserted, x held out
    )
    return Manifest(**{**fields, **overrides})


SAMPLES = [
    Sample("my card hasn't arrived", "cards", "p0"),
    Sample("where is it", "transfers", "p1"),
]


def test_pool_roundtrip(tmp_path):
    records = [Record("a", "hello", "cards"), Record("b", "héllo 💳", "cards")]
    write_pool(tmp_path / "pool.jsonl", records)
    assert read_pool(tmp_path / "pool.jsonl") == records


def test_pool_duplicate_ids_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        write_pool(tmp_path / "p.jsonl", [Record("a", "x", "l"), Record("a", "y", "l")])


def test_release_roundtrip_keeps_ground_truth(tmp_path):
    release = read_release(write_release(tmp_path / "rel", SAMPLES, manifest()))
    assert list(release.samples) == SAMPLES
    assert release.manifest.prompts == manifest().prompts
    assert release.manifest.member_ids() == {"a", "b", "c", "d"}
    planted = set(release.manifest.planted_ids)
    assert planted & release.manifest.member_ids() == {"b"}  # held-out planted record stays out


def test_adversary_view_has_no_prompt_ids(tmp_path):
    release = read_release(write_release(tmp_path / "rel", SAMPLES, manifest()))
    assert release.public_samples() == [(s.text, s.label) for s in SAMPLES]


def test_wrong_member_count_rejected(tmp_path):
    with pytest.raises(ValueError, match="n=3"):
        write_release(tmp_path / "rel", SAMPLES, manifest(n=3))


def test_unknown_prompt_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown prompts"):
        write_release(tmp_path / "rel", [Sample("x", "l", "p9")], manifest())


def test_repeated_demonstration_rejected(tmp_path):
    prompts = (PromptSpec("p0", ("a", "a"), "cards"), PromptSpec("p1", ("c", "d"), "transfers"))
    with pytest.raises(ValueError, match="distinct members"):
        write_release(tmp_path / "rel", SAMPLES, manifest(prompts=prompts))


def test_manifest_records_commit_and_time(tmp_path):
    m = read_release(write_release(tmp_path / "rel", SAMPLES, manifest())).manifest
    assert m.git_commit != "unknown"
    assert m.created_at
