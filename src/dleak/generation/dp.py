from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence

import torch

from dleak.generation.accountant import epsilon
from dleak.generation.prompts import build_messages, render
from dleak.generation.settings import DP
from dleak.generation.teacher import _clean
from dleak.io import Record

# DP few-shot generation (Tang et al., 2024), run over a whole release instead of a handful of
# demonstrations. Each prompt of the game is a DP pool: its member_ids are every record the
# sampler may draw, so all of them are members, and records outside the pools (the non-members)
# are never drawn. For every generated token:
#
#   1. draw M x N records of the pool afresh and split them into M disjoint N-shot prompts;
#   2. get the teacher's next-token distribution under each prompt;
#   3. keep the top_k tokens of the teacher's distribution with no records in the prompt (a public
#      choice, "reduce vocabulary publicly"), renormalize each private distribution over them,
#      sum the M distributions, add Gaussian noise and take the argmax.
#
# One record changes one of the M distributions, so the sum moves by at most sqrt(2) in L2; noise
# of standard deviation sigma * sqrt(2) makes each token a Gaussian mechanism with noise
# multiplier sigma, applied to a subsample of rate M * N / pool size. The privacy cost of every
# token of every sample from one pool composes, and is accounted numerically (Gopi et al., 2021)
# as a Poisson-subsampled Gaussian; the draws are without replacement, as in Tang et al., who
# treat the two as equivalent. The release's epsilon is fixed before any record is drawn, from
# the planned steps per pool (samples_per_prompt x max_new_tokens): the steps actually spent
# depend on where samples stop, which depends on the private records. Each record is in one
# pool, so this is the epsilon of every member.


# Used by dp_release, before generation, so impossible settings fail before any compute is spent.
def check_settings(dp: DP, pool_size: int) -> None:
    if dp.subsets * dp.shots > pool_size:
        raise ValueError(f"M * N = {dp.subsets * dp.shots} exceeds the pool size {pool_size}")
    if dp.delta >= 1 / pool_size:
        raise ValueError(f"delta {dp.delta} must be below 1 / pool size = {1 / pool_size:.2e}")
    if dp.samples_per_prompt % dp.samples_per_shard:
        raise ValueError("dp.samples_per_prompt must be a multiple of dp.samples_per_shard")


# Epsilon after `steps` tokens drawn from one pool (generation.accountant, an upper bound).
def dp_epsilon(steps: int, sampling_rate: float, sigma: float, delta: float) -> float:
    return epsilon(steps, sampling_rate, sigma, delta)


# Step 3 for a batch of samples: private has shape (B, M, V), public (B, V). The candidate set
# (public top_k plus the stop tokens) does not depend on the records. Returns B token ids.
def noisy_argmax(
    private: torch.Tensor,
    public: torch.Tensor,
    top_k: int,
    sigma: float,
    stop_ids: Sequence[int],
    generator: torch.Generator,
) -> list[int]:
    allowed = torch.zeros_like(public, dtype=torch.bool)
    allowed.scatter_(1, public.topk(top_k, dim=-1).indices, True)
    allowed[:, list(stop_ids)] = True
    restricted = private * allowed[:, None, :]
    restricted = restricted / restricted.sum(-1, keepdim=True).clamp_min(1e-12)
    votes = restricted.sum(1)
    noise = torch.randn(votes.shape, generator=generator, dtype=torch.float32)
    scores = votes + noise.to(votes.device) * sigma * math.sqrt(2)
    return scores.masked_fill(~allowed, -math.inf).argmax(-1).tolist()


# Next-token distributions of the teacher for token-id sequences of different lengths.
@torch.no_grad()
def next_token_probs(model, sequences: Sequence[list[int]], pad_id: int, temperature: float):
    length = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), length), dtype=torch.long)
    for i, s in enumerate(sequences):  # left padding, so every last position is a real token
        ids[i, length - len(s) :] = torch.tensor(s)
        mask[i, length - len(s) :] = 1
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    logits = model(
        input_ids=ids.to(model.device),
        attention_mask=mask.to(model.device),
        position_ids=positions.to(model.device),
        logits_to_keep=1,
    ).logits[:, -1]
    return (logits.float() / temperature).softmax(-1)


# Draws `count` samples from one pool. Returns the cleaned texts and the number of DP steps spent
# (every generated token, stop tokens included), which the accountant composes.
def dp_sample(
    model,
    tokenizer,
    instruction: str,
    pool: Sequence[Record],
    label: str,
    dp: DP,
    count: int,
    seed: int,
) -> tuple[list[str], int]:
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    pool = sorted(pool, key=lambda r: r.id)
    stop_ids = sorted(
        {
            i
            for i in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"))
            if isinstance(i, int) and i >= 0
        }
    )

    def encode(demos: Sequence[Record]) -> list[int]:
        prefix = render(tokenizer, build_messages(instruction, demos, label))
        return tokenizer(prefix, add_special_tokens=False).input_ids

    public = encode([])
    texts, steps = [], 0
    for start in range(0, count, dp.batch_size):
        generated: list[list[int]] = [[] for _ in range(min(dp.batch_size, count - start))]
        active = list(range(len(generated)))
        for _ in range(dp.max_new_tokens):
            if not active:
                break
            sequences = []
            for b in active:
                drawn = rng.sample(pool, dp.subsets * dp.shots)
                for j in range(dp.subsets):
                    subset = drawn[j * dp.shots : (j + 1) * dp.shots]
                    sequences.append(encode(subset) + generated[b])
                sequences.append(public + generated[b])
            probs = next_token_probs(model, sequences, tokenizer.pad_token_id, dp.temperature)
            probs = probs.view(len(active), dp.subsets + 1, -1)
            tokens = noisy_argmax(
                probs[:, :-1], probs[:, -1], dp.top_k, dp.sigma, stop_ids, generator
            )
            steps += len(active)
            still = []
            for b, token in zip(active, tokens, strict=True):
                if token in stop_ids:
                    continue
                generated[b].append(token)
                # Messages are one line, so a finished first line ends the sample early.
                text = tokenizer.decode(generated[b], skip_special_tokens=True)
                if "\n" not in text.lstrip():
                    still.append(b)
            active = still
        texts += [_clean(tokenizer.decode(g, skip_special_tokens=True)) for g in generated]
    return texts, steps


# Used by dp_release: the steps of each shard are written before its samples, so a finished shard
# always has its privacy cost on disk.
def write_steps(path, prompt_id: str, steps: int, seconds: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"prompt_id": prompt_id, "steps": steps, "seconds": seconds}))
