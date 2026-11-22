import pytest

from dleak.attacks.scorer import ScoreCache
from dleak.config import Config, Generation
from dleak.data.game import demonstrations, make_game
from dleak.generation import api
from dleak.generation.fake import fake_release
from dleak.generation.prompts import build_messages
from dleak.generation.shards import run_shards
from dleak.io import Record, Sample, read_release

LABELS = ("cards", "cash")


def pool(prefix="r", per_label=20):
    return [
        Record(f"{prefix}-{label}-{i:02d}", f"{prefix} {label} message {i}", label)
        for label in LABELS
        for i in range(per_label)
    ]


def small_game(seed=0):
    return make_game(pool(), n=3, num_prompts=4, num_nonmembers=6, seed=seed)


def test_prompt_holds_its_demonstrations_only():
    g = small_game()
    demos = demonstrations(g, pool())
    p, other = g.prompts[0], g.prompts[1]
    user = build_messages("Write one.", demos[p.prompt_id], p.label)[1]["content"]
    assert all(r.text in user for r in demos[p.prompt_id])
    assert not any(r.text in user for r in demos[other.prompt_id])
    assert "Example" not in build_messages("Write one.", [], p.label)[1]["content"]


def fake_sampler(calls):
    def sample_fn(prompts, seed):
        calls.append(seed)
        return [Sample(f"{p.prompt_id} seed {seed}", p.label, p.prompt_id) for p in prompts]

    return sample_fn


def test_resumed_run_matches_uninterrupted(tmp_path):
    g, key = small_game(), {"game": "g0"}
    calls = []
    full = run_shards(g.prompts, fake_sampler(calls), tmp_path, 1, seed=0, run_key=key)
    assert len(calls) == 4
    (tmp_path / "00002.jsonl").unlink()  # disconnect lost one shard
    calls.clear()
    resumed = run_shards(g.prompts, fake_sampler(calls), tmp_path, 1, seed=0, run_key=key)
    assert len(calls) == 1
    assert resumed == full


def test_shards_from_another_game_rejected(tmp_path):
    g = small_game()
    run_shards(g.prompts, fake_sampler([]), tmp_path, 2, seed=0, run_key={"game": "g0"})
    with pytest.raises(ValueError, match="different game"):
        run_shards(g.prompts, fake_sampler([]), tmp_path, 2, seed=0, run_key={"game": "g1"})


def test_fake_release_copies_only_own_demonstrations(tmp_path):
    g = small_game()
    demos = demonstrations(g, pool())
    filler = pool(prefix="dev")
    release = read_release(fake_release(g, pool(), filler, tmp_path / "rel", 10, 0.5, seed=0))
    filler_texts = {r.text for r in filler}
    copies = 0
    for s in release.samples:
        own = {r.text for r in demos[s.prompt_id]}
        assert s.text in own or s.text in filler_texts
        copies += s.text in own
    assert 0 < copies < len(release.samples)

    none = read_release(fake_release(g, pool(), filler, tmp_path / "rel0", 10, 0.0, seed=0))
    member_texts = {r.text for r in pool() if r.id in g.member_ids()}
    assert not {s.text for s in none.samples} & member_texts


def test_score_cache_survives_restart(tmp_path):
    cache = ScoreCache(tmp_path / "scores.jsonl")
    key = ScoreCache.key("m@main", "prefix", "text")
    cache.put({key: (-3.5, 2)})
    with open(tmp_path / "scores.jsonl", "a") as f:
        f.write('{"key": "cut off')  # partial line from a disconnect
    assert ScoreCache(tmp_path / "scores.jsonl")[key] == (-3.5, 2)


def fake_teacher(monkeypatch, calls):
    monkeypatch.setattr(api, "load_teacher", lambda config: (None, None))
    monkeypatch.setattr(api, "render", lambda tokenizer, messages: str(messages))

    def sample(model, tokenizer, prefixes, gen, seed):
        calls.append(len(prefixes))
        return [[f"reply {seed} {i}" for i in range(gen.samples_per_prompt)] for _ in prefixes]

    monkeypatch.setattr(api, "sample", sample)


def test_filtered_condition_reuses_the_finished_release(tmp_path, monkeypatch):
    calls = []
    fake_teacher(monkeypatch, calls)
    rel = api.generate_release(small_game(), pool(), "plain", Config(name="plain"), tmp_path, 0)
    before, sampled = (rel / "manifest.json").read_text(), len(calls)
    filtered = Config(name="filtered", generation=Generation(copy_filter=True))
    assert api.generate_release(small_game(), pool(), "plain", filtered, tmp_path, 0) == rel
    assert len(calls) == sampled  # nothing resampled
    assert (rel / "manifest.json").read_text() == before


def test_finished_release_of_another_game_or_setting_is_rejected(tmp_path, monkeypatch):
    fake_teacher(monkeypatch, [])
    api.generate_release(small_game(), pool(), "plain", Config(name="t"), tmp_path, 0)
    with pytest.raises(ValueError, match="different game or setting"):
        api.generate_release(small_game(seed=1), pool(), "plain", Config(name="t"), tmp_path, 0)
    hotter = Config(name="t", generation=Generation(temperature=0.5))
    with pytest.raises(ValueError, match="different game or setting"):
        api.generate_release(small_game(), pool(), "plain", hotter, tmp_path, 0)


def test_run_key_is_unchanged_for_releases_made_before_the_filters(tmp_path, monkeypatch):
    # Digest written by the code that generated the existing releases; a new Generation field
    # must not change it, or every finished release would be rejected.
    fake_teacher(monkeypatch, [])
    records = [Record(f"r-{lab}-{i}", f"{lab} text {i}", lab) for lab in LABELS for i in range(20)]
    game = make_game(records, n=2, num_prompts=4, num_nonmembers=4, seed=0)
    gen = Generation(matched_filter_tau=4.0, matched_filter_control=True)
    api.generate_release(game, records, "plain", Config(name="t", generation=gen), tmp_path, 0)
    assert (tmp_path / "shards" / "run_key.txt").read_text().startswith("bae32bba3bd3481d")


def test_filters_write_next_to_the_source_release(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(api, "copy_filter", lambda rel, records, out: calls.append(out) or out)
    monkeypatch.setattr(
        api,
        "matched_filter",
        lambda rel, records, public, s, tau, out, control: calls.append((out, control)) or out,
    )
    monkeypatch.setattr(api, "read_pool", lambda path: calls.append(path.name) or [])
    gen = Generation(copy_filter=True, matched_filter_tau=4.0)
    out = api.apply_filters(tmp_path / "game_00", pool(), Config(name="t", generation=gen))
    assert calls == [tmp_path / "game_00_filtered", "dev.jsonl", (out, False)]
    assert out == tmp_path / "game_00_filtered_matched_4"  # stand-ins come from the dev pool
    gen = Generation(matched_filter_tau=4.0, matched_filter_control=True)
    out = api.apply_filters(tmp_path / "game_00", pool(), Config(name="t", generation=gen))
    assert out == tmp_path / "game_00_random_4" and calls[-1] == (out, True)


def test_append_after_a_cut_off_line_starts_a_new_line(tmp_path):
    path = tmp_path / "scores.jsonl"
    path.write_text('{"key": "a", "logprob": -1.0, "tokens": 1}\n{"key": "cut')
    ScoreCache(path).put({"b": (-2.0, 3)})
    assert ScoreCache(path)["b"] == (-2.0, 3)
