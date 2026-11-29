import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dleak.config import Config, Generation
from dleak.data.banking77 import GROUPS
from dleak.data.game import make_game
from dleak.generation import api, dp, methods
from dleak.generation.numbers import is_number_sequence, join_sample, split_sample
from dleak.generation.paraphrase import copies, paraphrase_records
from dleak.generation.settings import DP, Methods, Numbers, Paraphrase, TaskDescription
from dleak.generation.task_description import load_descriptions
from dleak.io import Record, read_release

REPO = Path(__file__).resolve().parents[1]
DESCRIPTIONS = str(REPO / "configs" / "label_descriptions.yaml")
LABELS = ("cash_atm", "transfers")  # real labels, so the task descriptions cover them


def pool(prefix="r", per_label=50):
    return [
        Record(f"{prefix}-{label}-{i:02d}", f"{prefix} {label} query number {i} here", label)
        for label in LABELS
        for i in range(per_label)
    ]


def small_game(n=3, num_prompts=4, num_nonmembers=6, seed=0):
    return make_game(pool(), n=n, num_prompts=num_prompts, num_nonmembers=num_nonmembers, seed=seed)


def fake_teacher(monkeypatch, prefixes, reply=lambda seed, i: f"reply {seed} {i}"):
    monkeypatch.setattr(methods, "load_teacher", lambda config: (None, None))
    monkeypatch.setattr(api, "load_teacher", lambda config: (None, None))
    monkeypatch.setattr(methods, "render", lambda tokenizer, messages: str(messages))
    monkeypatch.setattr(api, "render", lambda tokenizer, messages: str(messages))
    monkeypatch.setattr("dleak.generation.paraphrase.render", lambda t, m: str(m))

    def sample(model, tokenizer, batch, gen, seed):
        prefixes.extend(batch)
        return [
            [reply(seed, i) for i in range(gen.samples_per_prompt)]
            if "Topic:" in prefix
            else [f"rewritten {seed} {k}"]  # a paraphrase request
            for k, prefix in enumerate(batch)
        ]

    monkeypatch.setattr(methods, "sample", sample)
    monkeypatch.setattr(api, "sample", sample)


def topic_prompts(prefixes):  # generation prompts, not paraphrase prompts
    return [p for p in prefixes if "Topic:" in p]


# Paraphrased demonstrations


def test_copy_rule_matches_the_copy_filter():
    original = "my card was charged twice for the same coffee this morning"
    assert copies("so it seems my card was charged twice for the same coffee today", original)
    assert not copies("I see two identical charges for one coffee on my card", original)
    assert copies("well, where is my card", "where is my card")  # short records match whole
    assert not copies("where is the card I ordered", "where is my card")


def test_paraphrases_that_copy_are_redrawn(monkeypatch):
    monkeypatch.setattr("dleak.generation.paraphrase.render", lambda t, m: m[1]["content"])
    records = pool()[:4]
    attempts = []

    def sample(model, tokenizer, prefixes, gen, seed):
        attempts.append(len(prefixes))
        if seed % 100 == 0:  # the first attempt copies every record
            return [[p] for p in prefixes]
        return [[f"rewritten {seed} {i}"] for i in range(len(prefixes))]

    out = paraphrase_records(records, None, None, Paraphrase(), Generation(), 7, sample)
    assert attempts == [4, 4]
    assert set(out) == {r.id for r in records}
    assert not any(copies(out[r.id].text, r.text) for r in records)
    assert all(out[r.id].label == r.label for r in records)


def test_record_without_a_clean_paraphrase_is_left_out(tmp_path, monkeypatch):
    prefixes = []
    fake_teacher(monkeypatch, prefixes)
    game = small_game()
    echoed = game.prompts[0].member_ids[0]  # the model can only echo this record

    def sample(model, tokenizer, batch, gen, seed):
        prefixes.extend(batch)
        if any("Topic:" in p for p in batch):
            return [[f"reply {seed} {i}" for i in range(gen.samples_per_prompt)] for _ in batch]
        texts = {r.id: r.text for r in pool()}
        return [[texts[echoed]] if texts[echoed] in p else [f"new {seed} {k}"] for k, p in
                enumerate(batch)]  # fmt: skip

    monkeypatch.setattr(methods, "sample", sample)
    out = methods.generate_release(game, pool(), "paraphrase", Config(name="t"), tmp_path, 0)
    rel = read_release(out)
    assert rel.manifest.game == game  # still a member
    assert rel.manifest.config["paraphrase"]["left_out"] == [echoed]
    text = {r.id: r.text for r in pool()}[echoed]
    assert not any(text in p for p in topic_prompts(prefixes))  # never shown, in any form


def test_paraphrase_release_shows_paraphrases_and_keeps_original_members(tmp_path, monkeypatch):
    prefixes = []
    fake_teacher(monkeypatch, prefixes)
    game = small_game()
    rel = read_release(
        methods.generate_release(game, pool(), "paraphrase", Config(name="t"), tmp_path / "rel", 0)
    )
    assert rel.manifest.method == "paraphrase"
    assert rel.manifest.game == game  # membership is about the private records
    member_texts = {r.text for r in pool() if r.id in game.member_ids()}
    prompts = topic_prompts(prefixes)
    assert len(prompts) == len(game.prompts)
    assert not any(t in p for p in prompts for t in member_texts)
    saved = [json.loads(x) for f in (tmp_path / "rel" / "paraphrases").glob("*.jsonl")
             for x in f.read_text().splitlines()]  # fmt: skip
    assert {row["id"] for row in saved} == game.member_ids()
    assert rel.manifest.config["paraphrase"]["left_out_count"] == 0
    # The release is the teacher's replies to the paraphrased prompts and nothing else: one per
    # prompt and sample, none of them a saved paraphrase.
    per_prompt = Config(name="t").generation.samples_per_prompt
    assert len(rel.samples) == len(game.prompts) * per_prompt
    assert all(s.text.startswith("reply ") for s in rel.samples)
    assert len({row["paraphrase"] for row in saved}) > 1


def test_paraphrase_and_plain_releases_never_share_shards(tmp_path, monkeypatch):
    fake_teacher(monkeypatch, [])
    api.generate_release(small_game(), pool(), "plain", Config(name="t"), tmp_path, 0)
    with pytest.raises(ValueError, match="different game or setting"):
        methods.generate_release(small_game(), pool(), "paraphrase", Config(name="t"), tmp_path, 0)


# Task description only


def test_descriptions_cover_every_label_and_intent_name():
    descriptions = load_descriptions(DESCRIPTIONS)
    assert set(descriptions) == set(GROUPS)
    # Each intent's name (up to word endings) shows up in its label's description.
    for label, intents in GROUPS.items():
        text = descriptions[label].lower()
        for intent in intents:
            stems = [w[:5] for w in intent.lower().strip("?").split("_") if len(w) > 3]
            assert any(stem in text for stem in stems), intent


def test_task_description_prompts_hold_no_member_text(tmp_path, monkeypatch):
    prefixes = []
    fake_teacher(monkeypatch, prefixes)
    game = small_game()
    settings = Methods(task_description=TaskDescription(descriptions=DESCRIPTIONS))
    config = Config(name="t")
    out = methods.generate_release(game, pool(), "task_description", config, tmp_path, 0, settings)
    rel = read_release(out)
    assert rel.manifest.game == game  # attacks are scored on the same members and non-members
    texts = {r.text for r in pool()}
    assert prefixes and not any(t in p for p in prefixes for t in texts)
    assert all("Description:" in p for p in prefixes)
    expected = load_descriptions(DESCRIPTIONS)
    assert rel.manifest.config["task_description"]["descriptions"] == expected


# Number sequences


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("4, 5, 6", True),
        ("12 34 56.", True),
        ("1;2;3", True),
        ("1, 2, three", False),
        ("1234, 5", False),  # too many digits
        (", ".join(["1"] * 11), False),  # too many values
        ("", False),
        ("Sure: 1, 2", False),
    ],
)
def test_number_filter(text, ok):
    assert is_number_sequence(text, Numbers()) is ok


def test_number_sample_splits_into_start_and_reply():
    start, reply = "182, 818, 725", "1, 2, 3"
    assert split_sample(join_sample(start, reply), Numbers()) == (start, reply)


def test_every_released_number_sample_passes_the_filter(tmp_path, monkeypatch):
    prefixes = []
    fake_teacher(monkeypatch, prefixes, reply=lambda seed, i: "4, 5, 6" if i % 2 else "hello")
    game = small_game()
    rel = read_release(
        methods.generate_release(game, pool(), "numbers", Config(name="t"), tmp_path, 0)
    )
    assert rel.samples
    assert all(
        is_number_sequence(split_sample(s.text, Numbers())[1], Numbers()) for s in rel.samples
    )
    report = rel.manifest.config["numbers"]
    assert report["dropped"] == report["generated"] - len(rel.samples) > 0
    assert rel.manifest.instruction == Numbers().instruction
    member_texts = {r.text for r in pool() if r.id in game.member_ids()}
    assert any(t in p for p in prefixes for t in member_texts)  # demonstrations stay in the prompt


def test_control_number_prompts_have_no_demonstrations(tmp_path, monkeypatch):
    prefixes = []
    fake_teacher(monkeypatch, prefixes, reply=lambda seed, i: "4, 5, 6")
    settings = Methods(numbers=Numbers(demonstrations=False))
    game = small_game()
    rel = read_release(
        methods.generate_release(game, pool(), "numbers", Config(name="t"), tmp_path, 0, settings)
    )
    assert rel.manifest.game == game
    texts = {r.text for r in pool()}
    assert not any(t in p for p in prefixes for t in texts)
    assert all("The sequence starts with" in p for p in prefixes)


# DP generation

V = 130  # ASCII, then end-of-message (128) and padding (129)


class AsciiTokenizer:
    eos_token_id, pad_token_id = 128, 129

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(m["content"] for m in messages) + "\n>"

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) % 128 for c in text])

    def convert_tokens_to_ids(self, token):
        return None

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i < 128)


class FavouriteTokenModel:
    # Writes "~" (in no prompt) four times, then ends the message.
    device = torch.device("cpu")

    def __call__(self, input_ids, attention_mask, position_ids, logits_to_keep):
        logits = torch.zeros(len(input_ids), 1, V)
        logits[:, 0, ord("~")] = 10.0
        written = (input_ids == ord("~")).sum(-1)
        logits[written >= 4, 0, 128] = 20.0
        return SimpleNamespace(logits=logits)


def dp_methods(**overrides):
    settings = dict(
        subsets=30,  # a vote of 30 outweighs the noise, so the fake model's tokens come through
        shots=1,
        sigma=2.0,
        top_k=5,
        delta=1e-3,
        samples_per_prompt=4,
        samples_per_shard=2,
        batch_size=2,
        max_new_tokens=8,
    )
    return Methods(dp=DP(**{**settings, **overrides}))


def dp_release(out_dir, **overrides):
    m = dp_methods(**overrides)
    return methods.generate_release(dp_game(), pool(), "dp", Config(name="t"), out_dir, 0, m)


def dp_game():
    return small_game(n=40, num_prompts=2, num_nonmembers=4)


@pytest.fixture
def drawn(monkeypatch):
    teacher = (FavouriteTokenModel(), AsciiTokenizer())
    monkeypatch.setattr(methods, "load_teacher", lambda config: teacher)
    calls = []
    original = dp.build_messages

    def build(instruction, demonstrations, label):
        calls.append((label, [r.id for r in demonstrations]))
        return original(instruction, demonstrations, label)

    monkeypatch.setattr(dp, "build_messages", build)
    return calls


def test_noisy_vote_is_the_summed_restricted_distribution_without_noise():
    public = torch.tensor([[0.5, 0.3, 0.2, 0.0]])
    # Token 3 wins every private vote, but the public distribution puts no candidate there.
    private = torch.tensor([[[0.1, 0.0, 0.2, 0.7], [0.0, 0.1, 0.1, 0.8]]])
    g = torch.Generator().manual_seed(0)
    assert dp.noisy_argmax(private, public, 3, 0.0, [], g) == [2]
    assert dp.noisy_argmax(private, public, 3, 0.0, [3], g) == [3]  # stop tokens always allowed


def test_noisy_vote_never_leaves_the_candidates():
    g = torch.Generator().manual_seed(0)
    public = torch.softmax(torch.randn(64, 50), -1)
    private = torch.softmax(torch.randn(64, 3, 50) * 5, -1)
    tokens = dp.noisy_argmax(private, public, 4, 100.0, [49], g)
    allowed = [set(public[b].topk(4).indices.tolist()) | {49} for b in range(64)]
    assert all(t in a for t, a in zip(tokens, allowed, strict=True))
    assert len(set(tokens)) > 4  # heavy noise spreads the choice over the candidates


def test_noise_standard_deviation_is_sigma_times_sqrt_2():
    # One voter puts all its mass on token 0, so token 0 leads token 1 by a vote of 1. Noise of
    # standard deviation sigma * sqrt(2) on each makes their difference N(0, 4 sigma^2), so token
    # 1 wins with probability Phi(-1 / (2 sigma)): 0.309 at sigma = 1 (0.240 without the sqrt 2).
    rows = 40_000
    public = torch.tensor([[0.6, 0.4]]).expand(rows, 2)
    private = torch.tensor([[[1.0, 0.0]]]).expand(rows, 1, 2)
    g = torch.Generator().manual_seed(0)
    tokens = torch.tensor(dp.noisy_argmax(private, public, 2, 1.0, [], g))
    assert (tokens == 1).float().mean().item() == pytest.approx(0.3085, abs=0.012)


@pytest.mark.parametrize(
    ("steps", "rate", "sigma", "delta", "reference"),
    [  # upper bounds from Microsoft's prv-accountant 0.2.0 (eps_error 0.1, delta_error delta/1000)
        (750, 20 / 600, 1.0, 1e-5, 6.024),
        (1600, 10 / 192, 2.0, 1e-5, 5.151),
        (2560, 10 / 192, 4.0, 1e-5, 2.889),
        (20, 0.75, 2.0, 1e-3, 6.435),
        (1, 1.0, 1.0, 1e-5, 4.478),
    ],
)
def test_accountant_matches_the_reference_implementation(steps, rate, sigma, delta, reference):
    assert dp.dp_epsilon(steps, rate, sigma, delta) == pytest.approx(reference, abs=0.01)


def test_more_tokens_cost_more_privacy_at_fixed_noise():
    eps = [dp.dp_epsilon(steps, 0.05, 2.0, 1e-5) for steps in (0, 100, 1000, 5000)]
    assert eps[0] == 0.0
    assert eps[1] < eps[2] < eps[3]


def test_dp_settings_are_checked_before_sampling(tmp_path, drawn):
    with pytest.raises(ValueError, match="delta"):
        dp_release(tmp_path / "a", delta=0.5)
    with pytest.raises(ValueError, match="exceeds the pool"):
        dp_release(tmp_path / "b", subsets=41)
    assert not drawn


def test_dp_draws_only_from_the_member_pool(tmp_path, drawn):
    game = dp_game()
    rel = read_release(dp_release(tmp_path))
    assert rel.samples and rel.manifest.game == game
    pools = {p.label: set(p.member_ids) for p in game.prompts}
    private = [ids for label, ids in drawn if ids]
    assert private  # every token drew records
    assert all(set(ids) <= pools[label] and len(ids) == 1 for label, ids in drawn if ids)
    assert not {i for _, ids in drawn for i in ids} & set(game.nonmember_ids)


def test_manifest_epsilon_is_the_planned_accountant_value(tmp_path, drawn):
    settings = dp_methods().dp
    rel = read_release(dp_release(tmp_path))
    acc = rel.manifest.config["dp_accounting"]
    rate = settings.subsets * settings.shots / dp_game().n
    planned = settings.samples_per_prompt * settings.max_new_tokens
    assert (acc["sampling_rate"], acc["planned_steps_per_pool"]) == (rate, planned)
    # Epsilon is fixed by the plan, not by where the samples happened to stop.
    assert acc["epsilon"] == dp.dp_epsilon(planned, rate, settings.sigma, settings.delta)
    logged = [json.loads(f.read_text()) for f in (tmp_path / "dp_steps").glob("*.json")]
    steps = {p.prompt_id: 0 for p in dp_game().prompts}
    for log in logged:
        steps[log["prompt_id"]] += log["steps"]
    # Every sample stops after 4 tokens plus its stop token: 4 samples x 5 steps per pool.
    assert acc["steps_used"] == steps and set(steps.values()) == {20}
    assert acc["epsilon"] > dp.dp_epsilon(20, rate, settings.sigma, settings.delta)


def test_resumed_dp_release_matches_and_keeps_its_privacy_cost(tmp_path, drawn):
    first = read_release(dp_release(tmp_path / "a"))
    (tmp_path / "a" / "manifest.json").unlink()
    (tmp_path / "a" / "shards" / "00001.jsonl").unlink()  # disconnect lost one shard
    again = read_release(dp_release(tmp_path / "a"))
    assert again.samples == first.samples
    assert again.manifest.config["dp_accounting"]["epsilon"] == pytest.approx(
        first.manifest.config["dp_accounting"]["epsilon"]
    )
    (tmp_path / "a" / "manifest.json").unlink()
    next((tmp_path / "a" / "dp_steps").glob("*.json")).unlink()
    with pytest.raises(ValueError, match="no logged privacy cost"):
        dp_release(tmp_path / "a")


# Running through Bhaskar's code without changing it


def test_unknown_method_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown method"):
        methods.generate_release(small_game(), pool(), "magic", Config(name="t"), tmp_path, 0)


def test_plain_is_generation_api_unchanged(tmp_path, monkeypatch):
    fake_teacher(monkeypatch, [])
    ours = methods.generate_release(small_game(), pool(), "plain", Config(name="t"), tmp_path, 0)
    theirs = api.generate_release(small_game(), pool(), "plain", Config(name="t"), tmp_path, 0)
    assert ours == theirs and read_release(ours).manifest.method == "plain"


def test_method_sections_load_beside_the_usual_config(tmp_path, monkeypatch):
    import dleak.config

    path = tmp_path / "c.yaml"
    path.write_text(
        "name: x\ngame:\n  n: 8\ndp:\n  sigma: 3.0\nnumbers:\n  demonstrations: false\n"
    )
    config, m = methods.load(path)
    assert config == Config(name="x", game=dleak.config.GameConfig(n=8))
    assert m.dp.sigma == 3.0 and not m.numbers.demonstrations and m.paraphrase == Paraphrase()
    for existing in sorted((REPO / "configs").glob("plain_*.yaml")):  # his configs load as before
        monkeypatch.setenv("DLEAK_ROOT", "/tmp/dleak")
        assert methods.load(existing) == (dleak.config.load_config(existing), Methods())


def test_install_points_the_runner_at_every_method(monkeypatch):
    import dleak.attacks.likelihood
    import dleak.run

    monkeypatch.setattr(dleak.run, "generate_release", dleak.run.generate_release)
    monkeypatch.setattr(
        dleak.attacks.likelihood, "generate_release", dleak.attacks.likelihood.generate_release
    )
    settings = Methods(dp=DP(sigma=4.0))
    methods.install(settings)
    for release in (dleak.run.generate_release, dleak.attacks.likelihood.generate_release):
        assert release.func is methods.generate_release
        assert release.keywords == {"methods": settings}


def test_install_gives_the_runner_attack_the_number_settings(monkeypatch):
    import dleak.attacks.likelihood
    import dleak.run

    monkeypatch.setattr(dleak.run, "generate_release", dleak.run.generate_release)
    monkeypatch.setattr(
        dleak.attacks.likelihood, "generate_release", dleak.attacks.likelihood.generate_release
    )
    monkeypatch.setattr(dleak.run, "LikelihoodAttack", dleak.run.LikelihoodAttack)
    settings = Methods(numbers=Numbers(max_values=5))
    methods.install(settings, "paraphrase")
    assert dleak.run.LikelihoodAttack is dleak.attacks.likelihood.LikelihoodAttack
    methods.install(settings, "numbers")
    assert dleak.run.LikelihoodAttack.keywords == {"numbers": settings.numbers}
    methods.install(settings, "numbers")  # installing again is harmless
    methods.install(settings, "plain")
    assert dleak.run.LikelihoodAttack is dleak.attacks.likelihood.LikelihoodAttack


def test_install_refuses_a_runner_that_no_longer_calls_generate_release(monkeypatch):
    import dleak.run

    monkeypatch.setattr(dleak.run, "generate_release", lambda *args: None)
    with pytest.raises(ValueError, match="no longer calls"):
        methods.install(Methods())


def test_runner_builds_target_and_shadow_releases_for_dp(tmp_path, monkeypatch, drawn):
    import dleak.attacks.likelihood
    import dleak.run
    from dleak.config import Attack, GameConfig, Paths
    from dleak.data.banking77 import pool_path
    from dleak.io import write_pool

    monkeypatch.setattr(dleak.run, "generate_release", dleak.run.generate_release)
    monkeypatch.setattr(
        dleak.attacks.likelihood, "generate_release", dleak.attacks.likelihood.generate_release
    )
    config = Config(
        name="t",
        paths=Paths(data_dir=tmp_path / "data", results_dir=tmp_path / "results"),
        game=GameConfig(n=40, num_prompts=2, num_nonmembers=4),
        generation=Generation(method="dp"),
        attack=Attack(num_shadows=2),
    )
    for name, prefix in (("private", "r"), ("shadow", "s"), ("dev", "d")):
        write_pool(pool_path(config, name), pool(prefix))
    methods.install(dp_methods())
    _, _, targets, shadows = dleak.run.releases(config)
    assert len(targets) == 1 and len(shadows) == 2
    for rel in map(read_release, targets + shadows):
        assert rel.manifest.method == "dp" and rel.manifest.config["dp_accounting"]["epsilon"] > 0
    shadow_ids = {i for s in shadows for i in read_release(s).manifest.game.member_ids()}
    assert all(i.startswith("s-") for i in shadow_ids)  # shadow pools come from the shadow pool


@pytest.mark.parametrize("method", ["paraphrase", "task_description"])
def test_runner_builds_target_and_shadow_releases(method, tmp_path, monkeypatch):
    import dleak.attacks.likelihood
    import dleak.run
    from dleak.config import Attack, GameConfig, Paths
    from dleak.data.banking77 import pool_path
    from dleak.io import write_pool

    monkeypatch.setattr(dleak.run, "generate_release", dleak.run.generate_release)
    monkeypatch.setattr(
        dleak.attacks.likelihood, "generate_release", dleak.attacks.likelihood.generate_release
    )
    prefixes = []
    fake_teacher(monkeypatch, prefixes)
    config = Config(
        name="t",
        paths=Paths(data_dir=tmp_path / "data", results_dir=tmp_path / "results"),
        game=GameConfig(n=3, num_prompts=4, num_nonmembers=4),
        generation=Generation(method=method),
        attack=Attack(num_shadows=2),
    )
    for name, prefix in (("private", "r"), ("shadow", "s"), ("dev", "d")):
        write_pool(pool_path(config, name), pool(prefix))
    methods.install(Methods(task_description=TaskDescription(descriptions=DESCRIPTIONS)))
    _, _, targets, shadows = dleak.run.releases(config)
    assert len(targets) == 1 and len(shadows) == 2
    for rel in map(read_release, targets + shadows):  # shadows go through the method too
        assert rel.manifest.method == method and rel.samples
    texts = {r.text for prefix in "rs" for r in pool(prefix)}
    shown = [p for p in topic_prompts(prefixes)]
    assert shown and not any(t in p for p in shown for t in texts)  # no record shown verbatim
