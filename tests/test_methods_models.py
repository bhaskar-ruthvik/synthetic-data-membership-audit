import dataclasses
import time

import pytest
import torch

from dleak.config import Config, Generation, Models
from dleak.data.game import make_game
from dleak.generation.api import load_teacher
from dleak.generation.dp import dp_sample
from dleak.generation.methods import generate_release
from dleak.generation.numbers import is_number_sequence, split_sample
from dleak.generation.paraphrase import copies
from dleak.generation.settings import DP, Methods, Numbers
from dleak.io import Record, read_jsonl, read_release

pytestmark = pytest.mark.slow
MODEL = "Qwen/Qwen3-0.6B"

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


def config(device="cpu"):
    gen = dataclasses.replace(
        Generation(), samples_per_prompt=2, max_new_tokens=40, prompts_per_shard=1
    )
    return Config(name="test", device=device, models=Models(teacher=MODEL), generation=gen)


def game():
    return make_game(RECORDS, n=2, num_prompts=2, num_nonmembers=2, seed=0)


def test_paraphrase_release_on_the_small_teacher(tmp_path):
    rel = read_release(generate_release(game(), RECORDS, "paraphrase", config(), tmp_path, 0))
    assert rel.samples and rel.manifest.game == game()
    rows = [row for f in (tmp_path / "paraphrases").glob("*.jsonl") for row in read_jsonl(f)]
    assert {row["id"] for row in rows} == game().member_ids()
    shown = [row for row in rows if row["paraphrase"] is not None]
    assert not any(copies(row["paraphrase"], row["original"]) for row in shown)
    print(*(f"{row['original']}  ->  {row['paraphrase']}" for row in rows), sep="\n")


def test_number_release_on_the_small_teacher(tmp_path):
    rel = read_release(generate_release(game(), RECORDS, "numbers", config(), tmp_path, 0))
    report = rel.manifest.config["numbers"]
    assert report["generated"] == 2 * 2
    settings = Numbers()
    assert all(is_number_sequence(split_sample(s.text, settings)[1], settings) for s in rel.samples)
    print(report, [s.text for s in rel.samples])


def test_dp_sampling_on_the_small_teacher():
    dp = DP(subsets=2, shots=1, sigma=0.5, max_new_tokens=16, batch_size=2)
    model, tokenizer = load_teacher(config())
    pool = [r for r in RECORDS if r.label == "cards"]
    texts, steps = dp_sample(
        model, tokenizer, Generation().instruction, pool, "cards", dp, 2, seed=0
    )
    assert len(texts) == 2 and 0 < steps <= 2 * 16
    print(texts, steps)


def test_dp_release_on_the_small_teacher(tmp_path):
    dp = DP(
        subsets=2,
        shots=1,
        sigma=1.0,
        delta=1e-3,
        samples_per_prompt=2,
        samples_per_shard=2,
        max_new_tokens=16,
    )
    rel = read_release(
        generate_release(game(), RECORDS, "dp", config(), tmp_path, 0, Methods(dp=dp))
    )
    acc = rel.manifest.config["dp_accounting"]
    assert acc["epsilon"] > 0 and acc["tokens_per_second"] > 0
    print(acc, [s.text for s in rel.samples])


def test_dp_throughput_on_this_machine():
    # Decides how large the DP release can be: generated tokens per second with the dp_sigma*
    # settings (M = 10 one-shot prompts, 4 samples in parallel).
    model, tokenizer = load_teacher(config(device="cuda" if torch.cuda.is_available() else "cpu"))
    dp = DP(max_new_tokens=8)
    pool = RECORDS * 5  # at least M * N records
    start = time.perf_counter()
    _, steps = dp_sample(model, tokenizer, Generation().instruction, pool, "cards", dp, 4, 0)
    print(f"{steps / (time.perf_counter() - start):.2f} DP tokens per second")
