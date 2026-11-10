import dataclasses

import numpy as np
import pytest
import torch

from dleak.attacks.scorer import Scorer
from dleak.config import Config, Generation, Models
from dleak.data.game import make_game
from dleak.generation.api import generate_release
from dleak.generation.prompts import build_messages, render
from dleak.io import Record, read_release

pytestmark = pytest.mark.slow
MODEL = "Qwen/Qwen3-0.6B"
INSTRUCTION = Generation().instruction

RECORDS = [
    Record("a", "My card still hasn't arrived after two weeks, what should I do?", "cards"),
    Record("b", "Can I get a virtual card for online shopping?", "cards"),
    Record("c", "How long does it take for a new card to be delivered?", "cards"),
    Record("d", "I want to order a replacement for my expired card.", "cards"),
    Record("e", "The ATM gave me less cash than I asked for.", "cash"),
    Record("f", "Why was I charged a fee for withdrawing cash?", "cash"),
    Record("g", "My cash withdrawal is still showing as pending.", "cash"),
    Record("h", "Which ATMs can I use without paying a fee?", "cash"),
]


@pytest.fixture(scope="module")
def scorer():
    return Scorer(MODEL, "main", torch.device("cpu"), batch_size=4)


def prefix(scorer, demos, label="cards"):
    return render(scorer.tokenizer, build_messages(INSTRUCTION, demos, label))


def test_batching_does_not_change_scores(scorer):
    pairs = [(prefix(scorer, RECORDS[:2]), r.text) for r in RECORDS[2:6]]
    batched = scorer._score_batch(pairs)
    alone = [scorer._score_batch([p])[0] for p in pairs]
    np.testing.assert_allclose([b[0] for b in batched], [a[0] for a in alone], atol=1e-3)
    assert [b[1] for b in batched] == [a[1] for a in alone]


def test_demonstration_raises_its_own_likelihood(scorer):
    # The signal every likelihood attack relies on: a record is more likely under a prompt that
    # holds it as a demonstration than under the same prompt with it swapped out.
    target = RECORDS[0]
    with_it = prefix(scorer, [RECORDS[1], target, RECORDS[2]])
    without = prefix(scorer, [RECORDS[1], RECORDS[3], RECORDS[2]])
    logprobs, _ = scorer.score([(with_it, target.text), (without, target.text)])
    assert logprobs[0] > logprobs[1]


def test_plain_release_end_to_end(tmp_path):
    config = Config(
        name="test",
        device="cpu",
        models=Models(teacher=MODEL),
        generation=dataclasses.replace(
            Generation(), samples_per_prompt=2, max_new_tokens=40, prompts_per_shard=1
        ),
    )
    game = make_game(RECORDS, n=2, num_prompts=2, num_nonmembers=2, seed=0)
    out = generate_release(game, RECORDS, "plain", config, tmp_path / "rel", seed=0)
    release = read_release(out)
    assert release.manifest.game == game
    assert release.samples
    labels = {p.prompt_id: p.label for p in game.prompts}
    assert all(s.label == labels[s.prompt_id] for s in release.samples)
    # Resuming a finished run reuses its shards and gives the same release.
    again = read_release(generate_release(game, RECORDS, "plain", config, tmp_path / "rel", 0))
    assert again.samples == release.samples
