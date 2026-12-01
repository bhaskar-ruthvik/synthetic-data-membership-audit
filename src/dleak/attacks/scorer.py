from __future__ import annotations

import copy
import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from dleak.runtime import load_model


class Scorer:
    """Log-probability of a text given a prefix under a fixed model (the public teacher or a
    student): the quantity every likelihood attack is built on. Scores are cached on disk, so an
    attack resumed after a disconnect does not recompute them."""

    def __init__(
        self,
        model,
        tokenizer,
        model_id: str,
        cache_path: str | Path | None = None,
        batch_size: int = 8,
    ):
        self.model, self.tokenizer, self.model_id = model, tokenizer, model_id
        self.batch_size = batch_size
        self.cache = ScoreCache(cache_path)

    # A model loaded from the hub as a scorer (the base student, for student attacks and accuracy).
    @classmethod
    def load(
        cls,
        name: str,
        revision: str,
        device: torch.device,
        cache_path: str | Path | None = None,
        batch_size: int = 8,
        dtype: torch.dtype | None = None,
    ) -> Scorer:
        model, tokenizer = load_model(name, revision, device, dtype)
        model_id = f"{name}@{revision}" + (f":{dtype}" if dtype else "")  # scores differ by dtype
        return cls(model, tokenizer, model_id, cache_path, batch_size)

    # Returns the summed log-probability of each text's tokens and the token counts.
    def score(self, pairs: Sequence[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
        keys = [self.cache.key(self.model_id, prefix, text) for prefix, text in pairs]
        first = {k: i for i, k in reversed(list(enumerate(keys)))}  # score each pair once
        by_prefix: dict[str, list[int]] = defaultdict(list)
        for i in sorted(i for k, i in first.items() if k not in self.cache):
            by_prefix[pairs[i][0]].append(i)
        for prefix, idx in by_prefix.items():
            results = self._score_texts(prefix, [pairs[i][1] for i in idx])
            self.cache.put({keys[i]: r for i, r in zip(idx, results, strict=True)})
        logprobs, counts = zip(*(self.cache[k] for k in keys), strict=True) if keys else ((), ())
        return np.array(logprobs, dtype=float), np.array(counts, dtype=int)

    @torch.no_grad()
    def _score_texts(self, prefix: str, texts: Sequence[str]) -> list[tuple[float, int]]:
        # The prompt is run once and its keys and values reused for every text: the same
        # log-probabilities as running prompt + text together, without recomputing the prompt.
        # Prefix and text are tokenized separately, so the scored tokens are exactly the text's.
        tok, device = self.tokenizer, self.model.device
        p = tok(prefix, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        out = self.model(input_ids=p, use_cache=True, logits_to_keep=1)
        prompt_cache, last = out.past_key_values, out.logits
        results = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            rows = [tok(t, add_special_tokens=False).input_ids for t in chunk]
            length = max(len(t) for t in rows)
            ids = torch.full((len(rows), length), tok.pad_token_id)
            mask = torch.ones((len(rows), p.shape[1] + length), dtype=torch.long)
            for b, t in enumerate(rows):
                ids[b, : len(t)] = torch.tensor(t)
                mask[b, p.shape[1] + len(t) :] = 0
            cache = copy.deepcopy(prompt_cache)
            cache.batch_repeat_interleave(len(rows))
            logits = self.model(
                input_ids=ids.to(device), attention_mask=mask.to(device), past_key_values=cache
            ).logits
            # The prompt's last position predicts the first text token; text position i predicts
            # token i + 1.
            logits = torch.cat([last.expand(len(rows), -1, -1), logits[:, :-1]], dim=1)
            logprobs = logits.float().log_softmax(-1)
            for b, t in enumerate(rows):
                target = torch.tensor(t, device=device)[:, None]
                results.append((logprobs[b, : len(t)].gather(1, target).sum().item(), len(t)))
        return results


class ScoreCache:
    """Append-only JSONL of scores keyed by (model, prefix, text); in memory only if no path."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.scores: dict[str, tuple[float, int]] = {}
        self.cut_off = False  # the file ends mid-line; the next append starts a new line
        if self.path and self.path.exists():
            text = self.path.read_text()
            self.cut_off = bool(text) and not text.endswith("\n")
            for line in text.splitlines():
                if not line.endswith("}"):  # last line cut off by a disconnect
                    continue
                row = json.loads(line)
                self.scores[row["key"]] = (row["logprob"], row["tokens"])

    @staticmethod
    def key(model_id: str, prefix: str, text: str) -> str:
        return hashlib.sha256(f"{model_id}\0{prefix}\0{text}".encode()).hexdigest()

    def __contains__(self, key: str) -> bool:
        return key in self.scores

    def __getitem__(self, key: str) -> tuple[float, int]:
        return self.scores[key]

    def put(self, scores: dict[str, tuple[float, int]]) -> None:
        self.scores.update(scores)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                if self.cut_off:
                    f.write("\n")
                    self.cut_off = False
                for key, (logprob, tokens) in scores.items():
                    f.write(json.dumps({"key": key, "logprob": logprob, "tokens": tokens}) + "\n")
