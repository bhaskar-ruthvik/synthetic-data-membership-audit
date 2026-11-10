from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from dleak.runtime import load_model


class Scorer:
    """Log-probability of a text given a prefix (a rendered prompt) under a fixed open model: the
    quantity every likelihood attack is built on. Scores are cached on disk, so an attack resumed
    after a disconnect does not recompute them."""

    def __init__(
        self,
        name: str,
        revision: str,
        device: torch.device,
        cache_path: str | Path | None = None,
        batch_size: int = 8,
    ):
        self.model, self.tokenizer = load_model(name, revision, device)
        self.model_id = f"{name}@{revision}"
        self.batch_size = batch_size
        self.cache = ScoreCache(cache_path)

    # Returns the summed log-probability of each text's tokens and the token counts.
    def score(self, pairs: Sequence[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
        keys = [self.cache.key(self.model_id, prefix, text) for prefix, text in pairs]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start : start + self.batch_size]
            results = self._score_batch([pairs[i] for i in batch])
            self.cache.put({keys[i]: r for i, r in zip(batch, results, strict=True)})
        logprobs, counts = zip(*(self.cache[k] for k in keys), strict=True) if keys else ((), ())
        return np.array(logprobs, dtype=float), np.array(counts, dtype=int)

    @torch.no_grad()
    def _score_batch(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[float, int]]:
        # Prefix and text are tokenized separately, so the scored tokens are exactly the text's.
        tok = self.tokenizer
        rows = [
            (tok(p, add_special_tokens=False).input_ids, tok(t, add_special_tokens=False).input_ids)
            for p, t in pairs
        ]
        length = max(len(p) + len(t) for p, t in rows)
        input_ids = torch.full((len(rows), length), tok.pad_token_id)
        mask = torch.zeros((len(rows), length), dtype=torch.long)
        for b, (p, t) in enumerate(rows):
            input_ids[b, : len(p) + len(t)] = torch.tensor(p + t)
            mask[b, : len(p) + len(t)] = 1
        device = self.model.device
        logits = self.model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
        results = []
        for b, (p, t) in enumerate(rows):
            # The logits at position i predict token i + 1.
            step = logits[b, len(p) - 1 : len(p) + len(t) - 1].float().log_softmax(-1)
            target = torch.tensor(t, device=device)
            results.append((step.gather(1, target[:, None]).sum().item(), len(t)))
        return results


class ScoreCache:
    """Append-only JSONL of scores keyed by (model, prefix, text); in memory only if no path."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.scores: dict[str, tuple[float, int]] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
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
                for key, (logprob, tokens) in scores.items():
                    f.write(json.dumps({"key": key, "logprob": logprob, "tokens": tokens}) + "\n")
