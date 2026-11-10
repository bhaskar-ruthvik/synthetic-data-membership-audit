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
        released: dict[str, list[str]] = defaultdict(list)
        for text, label in public_samples:
            released[label].append(text)
        nearest = _nearest(released, candidates, self.top_m)
        with_x, without_x, owner = [], [], []
        for i, (x, ys) in enumerate(zip(candidates, nearest, strict=True)):
            for y in ys:
                with_x.append((self._prefix(x.label, x), y))
                without_x.append((self._prefix(x.label, None), y))
                owner.append(i)
        delta = self.scorer.score(with_x)[0] - self.scorer.score(without_x)[0]
        sums = np.bincount(owner, weights=delta, minlength=len(candidates))
        counts = np.bincount(owner, minlength=len(candidates))
        return np.divide(sums, counts, out=np.zeros(len(candidates)), where=counts > 0)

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


# The attacker's shadow releases: plain generation by the public teacher from games drawn on the
# shadow pool, with the same game size and generation settings as the target. Reused by every
# target release of one condition.
def make_shadow_releases(
    shadow_pool: Sequence[Record], config: Config, out_root: str | Path, seed: int
) -> list[Path]:
    g = config.game
    out = []
    for k in range(config.attack.num_shadows):
        game = make_game(shadow_pool, g.n, g.num_prompts, 0, seed=seed + k)
        out.append(
            generate_release(
                game, shadow_pool, "plain", config, Path(out_root) / f"shadow_{k:02d}", seed + k
            )
        )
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
