from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from dleak.attacks.scorer import Scorer
from dleak.config import Config
from dleak.data.game import make_game
from dleak.generation.api import generate_release
from dleak.generation.copy_filter import copy_filter
from dleak.generation.prompts import build_messages, render
from dleak.io import Record


class LikelihoodAttack:
    """Release-only likelihood attack. Does the public teacher explain the release better when the
    candidate x is one of the demonstrations? For x with label L, the statistic is the mean, over
    the top_m released samples of label L most similar to x, of

        log p(y | prompt with x) - log p(y | same prompt with a public record in x's place).

    The other n - 1 demonstrations are fixed public records from the shadow pool, so the two
    prompts differ only in x."""

    def __init__(
        self,
        scorer: Scorer,
        instruction: str,
        shadow_pool: Sequence[Record],
        n: int,
        top_m: int,
        seed: int = 0,
    ):
        self.scorer, self.instruction, self.top_m = scorer, instruction, top_m
        rng = random.Random(seed)
        by_label: dict[str, list[Record]] = defaultdict(list)
        for r in sorted(shadow_pool, key=lambda r: r.id):
            by_label[r.label].append(r)
        # The last record of each context is the stand-in that x replaces.
        self.context = {label: rng.sample(rs, n) for label, rs in by_label.items()}

    def statistic(
        self, public_samples: Sequence[tuple[str, str]], candidates: Sequence[Record]
    ) -> np.ndarray:
        return self.statistics([(public_samples, candidates)])[0]

    # Scores several (release, candidates) jobs in one pass, so each candidate's prompt is encoded
    # once for the target release and every shadow release.
    def statistics(
        self, jobs: Sequence[tuple[Sequence[tuple[str, str]], Sequence[Record]]]
    ) -> list[np.ndarray]:
        stand_in = {label: self._prefix(label, None) for label in self.context}
        with_x, without_x, owner = [], [], []
        start = 0
        for public_samples, candidates in jobs:
            released: dict[str, list[str]] = defaultdict(list)
            for text, label in public_samples:
                released[label].append(text)
            nearest = _nearest(released, candidates, self.top_m)
            for i, (x, ys) in enumerate(zip(candidates, nearest, strict=True)):
                prefix = self._prefix(x.label, x)
                with_x += [(prefix, y) for y in ys]
                without_x += [(stand_in[x.label], y) for y in ys]
                owner += [start + i] * len(ys)
            start += len(candidates)
        logprobs = self.scorer.score(with_x + without_x)[0]
        delta = logprobs[: len(with_x)] - logprobs[len(with_x) :]
        sums = np.bincount(owner, weights=delta, minlength=start)
        counts = np.bincount(owner, minlength=start)
        mean = np.divide(sums, counts, out=np.zeros(start), where=counts > 0)
        return np.split(mean, np.cumsum([len(c) for _, c in jobs])[:-1])

    def _prefix(self, label: str, x: Record | None) -> str:
        context = self.context[label]
        demos = context[:-1] + [x or context[-1]]
        return render(self.scorer.tokenizer, build_messages(self.instruction, demos, label))


# Offline LiRA with pooled variance: each candidate's statistic on the target release is compared
# with its statistics on shadow releases that cannot contain it (generated from the shadow pool),
# which removes candidate-specific offsets (e.g. generic queries that raise every sample's
# likelihood). shadows has shape (num_shadows, num_candidates).
def lira_offline(target: np.ndarray, shadows: np.ndarray) -> np.ndarray:
    if len(shadows) < 2:
        raise ValueError("offline LiRA needs at least 2 shadow releases")
    sigma = np.sqrt(shadows.var(axis=0, ddof=1).mean())
    return (target - shadows.mean(axis=0)) / sigma


# The attacker's shadow releases: the target's generation method (and copy filter, if used) run by
# the public teacher on games drawn from the shadow pool, with the same game size and settings.
# Reused by every target release of one condition.
def make_shadow_releases(
    shadow_pool: Sequence[Record], config: Config, out_root: str | Path, seed: int
) -> list[Path]:
    g, gen = config.game, config.generation
    out = []
    for k in range(config.attack.num_shadows):
        game = make_game(shadow_pool, g.n, g.num_prompts, 0, seed=seed + k)
        rel = Path(out_root) / f"shadow_{k:02d}"
        rel = generate_release(game, shadow_pool, gen.method, config, rel, seed + k)
        if gen.copy_filter:
            rel = copy_filter(rel, shadow_pool, Path(out_root) / f"shadow_{k:02d}_filtered")
        out.append(rel)
    return out


# Each candidate is compared only with the released samples most like it (TF-IDF cosine within its
# label), since a demonstration mostly shapes the few samples its own prompt produced.
def _nearest(
    released: dict[str, list[str]], candidates: Sequence[Record], top_m: int
) -> list[list[str]]:
    nearest: list[list[str]] = [[] for _ in candidates]
    by_label: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(candidates):
        by_label[r.label].append(i)
    for label, idx in by_label.items():
        texts = released.get(label, [])
        if not texts:
            continue
        vectorizer = TfidfVectorizer().fit(texts)
        sims = (
            vectorizer.transform([candidates[i].text for i in idx]) @ vectorizer.transform(texts).T
        )
        for row, i in enumerate(idx):
            order = np.argsort(-sims[row].toarray().ravel(), kind="stable")[:top_m]
            nearest[i] = [texts[j] for j in order]
    return nearest
