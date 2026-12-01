from __future__ import annotations

from collections.abc import Sequence

import torch

from dleak.config import Generation


# Used by plain generation and the other prompt-based methods. Returns samples_per_prompt
# messages for each prefix (rendered prompt); empty replies come back as "".
@torch.no_grad()
def sample(
    model, tokenizer, prefixes: Sequence[str], gen: Generation, seed: int
) -> list[list[str]]:
    torch.manual_seed(seed)
    tokenizer.padding_side = "left"  # so every reply starts right after its prompt
    k = gen.samples_per_prompt
    replies: list[list[str]] = []
    for start in range(0, len(prefixes), gen.batch_size):
        batch = tokenizer(
            list(prefixes[start : start + gen.batch_size]),
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)
        out = model.generate(
            **batch,
            do_sample=True,
            temperature=gen.temperature,
            top_p=gen.top_p,
            top_k=0,  # sampling is set by our config alone, not the model's defaults
            max_new_tokens=gen.max_new_tokens,
            num_return_sequences=k,
            pad_token_id=tokenizer.pad_token_id,
        )
        texts = tokenizer.batch_decode(out[:, batch.input_ids.shape[1] :], skip_special_tokens=True)
        replies += [[_clean(t) for t in texts[i : i + k]] for i in range(0, len(texts), k)]
    return replies


# Used by the query-access attacks: one greedy reply per prefix, stripped but otherwise whole.
@torch.no_grad()
def greedy(model, tokenizer, prefixes: Sequence[str], max_new_tokens: int) -> list[str]:
    tokenizer.padding_side = "left"
    batch = tokenizer(
        list(prefixes), return_tensors="pt", padding=True, add_special_tokens=False
    ).to(model.device)
    out = model.generate(
        **batch, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id
    )
    texts = tokenizer.batch_decode(out[:, batch.input_ids.shape[1] :], skip_special_tokens=True)
    return [t.strip() for t in texts]


# The instruction asks for the message only; keep its first line and drop quotes or a list dash
# the model sometimes adds.
def _clean(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[0].strip().removeprefix("- ").strip('"').strip() if lines else ""
