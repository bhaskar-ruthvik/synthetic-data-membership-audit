import dataclasses

import numpy as np
import pytest
import torch

from dleak.attacks.likelihood import LikelihoodAttack
from dleak.attacks.scorer import Scorer
from dleak.config import Config, Generation, Models, Training
from dleak.data.game import make_game
from dleak.eval.candidates import candidates
from dleak.generation.api import generate_release
from dleak.generation.fake import fake_release
from dleak.generation.prompts import build_messages, render
from dleak.io import Record, read_release
from dleak.students.api import (
    MESSAGE,
    TOPIC,
    example,
    predict_labels,
    student_scorer,
    train_student,
)
from dleak.students.attacks import example_logprobs, sample_student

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

SHADOW = [
    Record("s1", "I need a new card, mine is damaged.", "cards"),
    Record("s2", "Can I use my card abroad?", "cards"),
    Record("s3", "How much does it cost to take out cash?", "cash"),
    Record("s4", "The cash machine kept my card.", "cash"),
]


@pytest.fixture(scope="module")
def scorer():
    return Scorer.load(MODEL, "main", torch.device("cpu"), batch_size=4)


def prefix(scorer, demos, label="cards"):
    return render(scorer.tokenizer, build_messages(INSTRUCTION, demos, label))


def full_forward(scorer, prefix, text):
    tok = scorer.tokenizer
    p = tok(prefix, add_special_tokens=False).input_ids
    t = tok(text, add_special_tokens=False).input_ids
    with torch.no_grad():
        logits = scorer.model(input_ids=torch.tensor([p + t])).logits[0]
    step = logits[len(p) - 1 : len(p) + len(t) - 1].log_softmax(-1)
    return step.gather(1, torch.tensor(t)[:, None]).sum().item()


def test_cached_prompt_matches_full_forward(scorer):
    # Texts of different lengths under two prompts, more texts than one batch holds.
    pairs = [(prefix(scorer, RECORDS[:2]), r.text) for r in RECORDS[2:]]
    pairs += [(prefix(scorer, RECORDS[4:6], "cash"), r.text) for r in RECORDS[:3]]
    logprobs, _ = scorer.score(pairs)
    np.testing.assert_allclose(logprobs, [full_forward(scorer, p, t) for p, t in pairs], atol=1e-3)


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


def test_likelihood_attack_finds_copied_demonstrations(scorer, tmp_path):
    game = make_game(RECORDS, n=2, num_prompts=2, num_nonmembers=4, seed=0)
    filler = [Record("z", "How do I close my account?", "cards")]
    filler.append(Record("y", "Is there a limit on ATM withdrawals?", "cash"))
    rel = read_release(fake_release(game, RECORDS, filler, tmp_path / "rel", 4, 1.0, seed=0))
    c = candidates(rel, RECORDS)
    attack = LikelihoodAttack(scorer, INSTRUCTION, SHADOW, n=2, top_m=2)
    stats = attack.statistic(rel.public_samples(), c.records)
    assert stats[c.member].mean() > stats[~c.member].mean()


def test_scored_tokens_are_the_trained_tokens(scorer):
    # The student attacks and label prediction split each training example into prefix and text;
    # the split must not change how the example is tokenized.
    tok = scorer.tokenizer
    text, label = RECORDS[0].text, RECORDS[0].label

    def ids(s):
        return tok(s, add_special_tokens=False).input_ids

    assert ids(MESSAGE) + ids(f" {text}{TOPIC}") + ids(f" {label}") == ids(example(text, label))
    assert ids(f"{MESSAGE} {text}{TOPIC}") + ids(f" {label}") == ids(example(text, label))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("student")
    game = make_game(RECORDS, n=2, num_prompts=2, num_nonmembers=4, seed=0)
    rel = read_release(fake_release(game, RECORDS, SHADOW, tmp / "rel", 4, 1.0, seed=0))
    config = Config(
        name="test",
        device="cpu",
        models=Models(student=MODEL),
        training=Training(epochs=5, learning_rate=1e-3, batch_size=4),
    )
    student_dir = train_student(tmp / "rel", config, tmp / "student", seed=0)
    released = {text for text, _ in rel.public_samples()}
    trained = [r for r in RECORDS if r.text in released]
    unseen = [r for r in RECORDS if r.text not in released]
    return student_scorer(student_dir, torch.device("cpu")), trained, unseen


def test_student_learns_its_training_texts(scorer, trained):
    student, trained, unseen = trained
    pairs = [(MESSAGE, f" {r.text}") for r in trained + unseen]
    gain = student.score(pairs)[0] - scorer.score(pairs)[0]  # student over base model
    assert gain[: len(trained)].min() > gain[len(trained) :].max()
    labels = sorted({r.label for r in RECORDS})
    assert predict_labels(student, [r.text for r in trained], labels) == [r.label for r in trained]


def test_student_likelihood_attack_separates_training_examples(scorer, trained):
    student, trained, unseen = trained
    stat = example_logprobs(student, trained + unseen) - example_logprobs(scorer, trained + unseen)
    assert stat[: len(trained)].min() > stat[len(trained) :].max()


def test_student_samples_are_examples_with_known_labels(trained):
    student, _, _ = trained
    labels = sorted({r.label for r in RECORDS})
    samples = sample_student(student, 16, labels, Generation(), 64, seed=0)
    assert len(samples) > 8  # an overfit student mostly writes well-formed examples
    assert all(x and y in labels for x, y in samples)
