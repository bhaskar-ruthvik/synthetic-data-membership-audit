from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from dleak.attacks.scorer import Scorer
from dleak.config import Generation
from dleak.io import Record
from dleak.students.api import MESSAGE, TOPIC

SAMPLE_BATCH = 64  # student samples per generate call


# Student likelihood attack (student access): log p_student of the candidate's whole training
# example (message, topic and EOS), minus the same under the base model the student was tuned
# from, so candidates that every model finds likely do not look like members. The offline LiRA
# version compares this with the candidate's value under shadow students.
def example_logprobs(scorer: Scorer, candidates: Sequence[Record]) -> np.ndarray:
    eos = scorer.tokenizer.eos_token
    return scorer.score([(MESSAGE, f" {r.text}{TOPIC} {r.label}{eos}") for r in candidates])[0]


# Student samples for the dataset attacks: the student writes whole examples from MESSAGE, with
# the release's sampling settings. Examples whose topic is not a known label are dropped, so
# fewer than num_samples may come back.
@torch.no_grad()
def sample_student(
    student: Scorer,
    num_samples: int,
    labels: Sequence[str],
    gen: Generation,
    max_tokens: int,
    seed: int,
) -> list[tuple[str, str]]:
    torch.manual_seed(seed)
    model, tok = student.model, student.tokenizer
    prompt = tok(MESSAGE, add_special_tokens=False, return_tensors="pt").to(model.device)
    samples = []
    for start in range(0, num_samples, SAMPLE_BATCH):
        out = model.generate(
            **prompt,
            do_sample=True,
            temperature=gen.temperature,
            top_p=gen.top_p,
            top_k=0,
            max_new_tokens=max_tokens,
            num_return_sequences=min(SAMPLE_BATCH, num_samples - start),
            pad_token_id=tok.pad_token_id,
        )
        texts = tok.batch_decode(out[:, prompt.input_ids.shape[1] :], skip_special_tokens=True)
        samples += [s for s in map(parse_example, texts) if s and s[1] in labels]
    return samples


# Inverse of api.example for a generated continuation of MESSAGE.
def parse_example(continuation: str) -> tuple[str, str] | None:
    text, sep, rest = continuation.partition(TOPIC)
    lines = rest.strip().splitlines()
    if not sep or not text.strip() or not lines:
        return None
    return text.strip(), lines[0].strip()
