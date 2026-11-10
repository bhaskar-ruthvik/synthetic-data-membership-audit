from collections import Counter

import pytest

from dleak.config import GameConfig
from dleak.data.banking77 import GROUPS, POOLS, collapse_near_duplicates, split_pools
from dleak.data.game import demonstrations, make_game, make_games
from dleak.io import Record

LABELS = ("cards", "cash", "transfers")


def pool(per_label=40):
    return [
        Record(f"{label}-{i:03d}", f"{label} query number {i}", label)
        for label in LABELS
        for i in range(per_label)
    ]


def planted(k):
    return [Record(f"planted-{i}", f"zq{i} xv{i} kw{i}", LABELS[i % 3]) for i in range(k)]


def test_groups_cover_77_intents_once():
    intents = [i for group in GROUPS.values() for i in group]
    assert len(GROUPS) == 8
    assert len(intents) == len(set(intents)) == 77


def test_near_duplicates_collapse_within_label_only():
    records = [
        Record("a", "my card has not arrived yet", "cards"),
        Record("b", "my card has not arrived yet please", "cards"),  # near-duplicate of a
        Record("c", "how do I top up by bank transfer", "cards"),
        Record("d", "my card has not arrived yet", "cash"),  # same text, other label
    ]
    assert [r.id for r in collapse_near_duplicates(records, 0.5)] == ["a", "c", "d"]


def test_pools_disjoint_and_keep_every_label():
    pools = split_pools(pool(), {"private": 0.5, "shadow": 0.3, "dev": 0.1, "test": 0.1}, seed=0)
    ids = [r.id for name in POOLS for r in pools[name]]
    assert len(ids) == len(set(ids)) == len(pool())
    for name in POOLS:
        assert {r.label for r in pools[name]} == set(LABELS)


def test_game_membership_is_unambiguous():
    g = make_game(pool(), n=4, num_prompts=6, num_nonmembers=30, seed=0)
    members = [m for p in g.prompts for m in p.member_ids]
    assert len(members) == len(set(members)) == 24
    assert not set(members) & set(g.nonmember_ids)
    labels = {r.id: r.label for r in pool()}
    for p in g.prompts:
        assert {labels[m] for m in p.member_ids} == {p.label}


def test_members_and_nonmembers_share_label_mix():
    g = make_game(pool(), n=4, num_prompts=6, num_nonmembers=30, seed=0)
    labels = {r.id: r.label for r in pool()}
    member_mix = Counter(labels[m] for m in g.member_ids())
    nonmember_mix = Counter(labels[m] for m in g.nonmember_ids)
    assert set(member_mix.values()) == {8}
    assert set(nonmember_mix.values()) == {10}


def test_planted_records_on_both_sides():
    extra = planted(6)
    g = make_game(pool(), n=4, num_prompts=6, num_nonmembers=30, seed=0, planted=extra)
    inserted = set(g.planted_ids) & g.member_ids()
    held_out = set(g.planted_ids) & set(g.nonmember_ids)
    assert len(inserted) == len(held_out) == 3
    prompts = demonstrations(g, pool() + extra)
    for p in g.prompts:
        assert {r.label for r in prompts[p.prompt_id]} == {p.label}


def test_game_is_reproducible_from_seed():
    def draw(seed):
        return make_game(pool(), n=4, num_prompts=6, num_nonmembers=30, seed=seed)

    assert draw(0) == draw(0)
    assert draw(0) != draw(1)


def test_pool_too_small_rejected():
    with pytest.raises(ValueError, match="too few"):
        make_game(pool(per_label=10), n=4, num_prompts=6, num_nonmembers=30, seed=0)


def test_condition_spans_independent_games():
    config = GameConfig(n=4, num_prompts=6, num_nonmembers=30, num_games=3)
    games = make_games(pool(), config, seed=0)
    assert len({g.seed for g in games}) == 3
    assert len({frozenset(g.member_ids()) for g in games}) == 3
