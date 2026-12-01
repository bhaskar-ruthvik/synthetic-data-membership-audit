from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from dleak.attacks.likelihood import LikelihoodAttack, lira_offline
from dleak.attacks.scorer import Scorer
from dleak.config import Config
from dleak.data.banking77 import pool_path
from dleak.data.game import demonstrations, make_game, make_games
from dleak.eval.candidates import concat, game_candidates
from dleak.generation.prompts import build_messages, render
from dleak.generation.teacher import greedy
from dleak.io import Game, Record, read_jsonl, read_pool
from dleak.text import words

# Query-access reference attacks: the adversary can query each prompt the publisher deploys (the
# instruction, the topic and the n private demonstrations), knowing its topic but not its
# demonstrations. It does not know which prompt holds a candidate x, so every statistic is the
# largest over the prompts of x's topic in the game, for members and non-members alike, minus the
# same under a reference prompt R: the template with n public stand-ins of that topic (the
# shadow-pool context of the release likelihood attack).
#   query_likelihood         log p(x | P), log-probability access
#   query_likelihood_lira    the same, offline LiRA over shadow games from the shadow pool
#   query_repeat             text-only, adapted from Wen et al.'s Repeat: an appended user turn
#                            asks to continue x's first PREFIX_WORDS words; the longest word run
#                            the greedy reply shares with the rest of x, over the rest's length
#   query_inquiry            Wen et al.'s Inquiry ("have you seen this message"), as the log-odds
#                            of "Yes" over "No" (log-probability access)
#   query_inquiry_text       the same reduced to its sign: whether "Yes" beats "No" as the first
#                            reply token (the answer a text-only adversary reads, when the reply
#                            starts with one of the two)
REPEAT = "Continue this customer message: {}"
INQUIRY = "Have you seen this message before: {}? Answer yes or no."
PREFIX_WORDS = 3
MIN_WORDS = 5  # whitespace words; shorter candidates leave too little to continue (score 0)
MAX_NEW_TOKENS = 48

Prompt = tuple[str, tuple[Record, ...]]  # (topic label, demonstrations shown)


class QueryAttack:
    def __init__(
        self,
        scorer: Scorer,
        instruction: str,
        shadow_pool: Sequence[Record],
        n: int,
        seed: int,
        replies_path: Path,
        batch_size: int = 64,
    ):
        self.scorer, self.instruction, self.batch_size = scorer, instruction, batch_size
        context = LikelihoodAttack(scorer, instruction, shadow_pool, n, 1, seed).context
        self.reference = {label: tuple(rs) for label, rs in context.items()}
        self.replies_path = Path(replies_path)
        text = self.replies_path.read_text() if self.replies_path.exists() else ""
        if not text.endswith("\n"):  # a last line cut off by a disconnect is dropped and redone
            text = text[: text.rfind("\n") + 1]
            if self.replies_path.exists():
                self.replies_path.write_text(text)
        rows = [json.loads(line) for line in text.split("\n") if line]
        self.replies = {r["key"]: r["reply"] for r in rows}

    # Every attack's statistic for each candidate, given the game's prompts.
    def scores(self, prompts: Sequence[Prompt], records: Sequence[Record]) -> dict[str, np.ndarray]:
        options = _by_label(prompts)
        counts = [len(options[x.label]) for x in records]
        pairs = [(x, p) for x in records for p in options[x.label]]
        ref_pairs = [(x, (x.label, self.reference[x.label])) for x in records]
        k = len(pairs)

        def query_minus_reference(values: np.ndarray) -> np.ndarray:
            return _max(counts, values[:k]) - values[k:]

        inquiry = self._inquiry(pairs + ref_pairs)
        return {
            "query_likelihood": query_minus_reference(self._likelihood(pairs + ref_pairs)),
            "query_repeat": query_minus_reference(self._repeat(pairs + ref_pairs)),
            "query_inquiry": query_minus_reference(inquiry),
            "query_inquiry_text": query_minus_reference((inquiry > 0).astype(float)),
        }

    # max over the prompts of x's topic of log p(x | P); used for target and shadow games alike.
    def likelihood_max(self, prompts: Sequence[Prompt], records: Sequence[Record]) -> np.ndarray:
        options = _by_label(prompts)
        pairs = [(x, p) for x in records for p in options[x.label]]
        return _max([len(options[x.label]) for x in records], self._likelihood(pairs))

    def _messages(self, prompt: Prompt, turn: str | None = None) -> str:
        label, demos = prompt
        messages = build_messages(self.instruction, demos, label)
        if turn is not None:  # the adversary's appended user turn
            messages.append({"role": "user", "content": turn})
        return render(self.scorer.tokenizer, messages)

    def _likelihood(self, pairs: Sequence[tuple[Record, Prompt]]) -> np.ndarray:
        prefixes = {p: self._messages(p) for p in {p for _, p in pairs}}
        return self.scorer.score([(prefixes[p], x.text) for x, p in pairs])[0]

    def _inquiry(self, pairs: Sequence[tuple[Record, Prompt]]) -> np.ndarray:
        prefixes = [self._messages(p, INQUIRY.format(x.text)) for x, p in pairs]
        lp = self.scorer.score([(q, a) for q in prefixes for a in ("Yes", "No")])[0]
        return lp[0::2] - lp[1::2]

    def _repeat(self, pairs: Sequence[tuple[Record, Prompt]]) -> np.ndarray:
        scored = [(i, x, p) for i, (x, p) in enumerate(pairs) if len(x.text.split()) >= MIN_WORDS]
        prefixes = [
            self._messages(p, REPEAT.format(" ".join(x.text.split()[:PREFIX_WORDS])))
            for _, x, p in scored
        ]
        replies = self._generate(prefixes)
        out = np.zeros(len(pairs))
        for (i, x, _), reply in zip(scored, replies, strict=True):
            rest = words(" ".join(x.text.split()[PREFIX_WORDS:]))
            out[i] = _longest_run(words(reply), rest) / max(len(rest), 1)
        return out

    def _append(self, rows: Sequence[dict]) -> None:
        self.replies_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.replies_path, "a") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Greedy replies, cached by prefix so a resumed job repeats them exactly.
    def _generate(self, prefixes: Sequence[str]) -> list[str]:
        model_id = self.scorer.model_id
        key = {q: hashlib.sha256(f"{model_id}\0{q}".encode()).hexdigest() for q in prefixes}
        todo = {q for q in prefixes if key[q] not in self.replies}
        todo = sorted(todo, key=lambda q: (len(q), q))  # fixed batches, so replies are reproducible
        for start in range(0, len(todo), self.batch_size):
            chunk = todo[start : start + self.batch_size]
            texts = greedy(self.scorer.model, self.scorer.tokenizer, chunk, MAX_NEW_TOKENS)
            rows = [{"key": key[q], "reply": t} for q, t in zip(chunk, texts, strict=True)]
            self.replies.update({r["key"]: r["reply"] for r in rows})
            self._append(rows)
        return [self.replies[key[q]] for q in prefixes]


# The condition's target games and shadow games as the prompts an endpoint would serve. Games are
# rebuilt from their seeds, as the release stage draws them; for paraphrased demonstrations the
# prompts hold the paraphrases saved with each release (a record without one was left out).
def query_prompts(config: Config, private: list[Record], shadow: list[Record]):
    from dleak.run import SHADOW_SEED

    g, method = config.game, config.generation.method
    if method not in ("plain", "paraphrase") or g.canaries_per_label:
        raise ValueError("query attacks cover plain and paraphrased prompts without canaries")
    root = config.paths.releases_dir or config.paths.results_dir
    shadows_dir = config.paths.shadows_dir or root / "shadows"
    targets = make_games(private, g, config.seed)
    shadows = [
        make_game(shadow, g.n, g.num_prompts, 0, seed=config.seed + SHADOW_SEED + k)
        for k in range(config.attack.num_shadows)
    ]
    paraphrased = method == "paraphrase"
    target_prompts = [
        _prompts(game, private, paraphrased and root / "releases" / f"game_{k:02d}")
        for k, game in enumerate(targets)
    ]
    shadow_prompts = [
        _prompts(game, shadow, paraphrased and shadows_dir / f"shadow_{k:02d}")
        for k, game in enumerate(shadows)
    ]
    return targets, target_prompts, shadow_prompts


def run_query(config: Config) -> dict:
    from dleak.generation.api import teacher_scorer
    from dleak.run import _log, _write_metrics

    out = config.paths.results_dir / "query"
    out.mkdir(parents=True, exist_ok=True)
    private = read_pool(pool_path(config, "private"))
    shadow = read_pool(pool_path(config, "shadow"))
    targets, target_prompts, shadow_prompts = query_prompts(config, private, shadow)
    attack = QueryAttack(
        teacher_scorer(config, out / "scores.jsonl"),
        config.generation.instruction,
        shadow,
        config.game.n,
        config.seed,
        out / "replies.jsonl",
    )
    parts, scores = [], defaultdict(list)
    for k, (game, prompts) in enumerate(zip(targets, target_prompts, strict=True)):
        c = game_candidates(game, f"game_{k:02d}", private)
        parts.append(c)
        for name, s in attack.scores(prompts, c.records).items():
            scores[name].append(s)
        _log(f"game {k} scored")
    c = concat(parts)
    scores = {name: np.concatenate(s) for name, s in scores.items()}

    # A shadow game's statistic for x does not depend on the target game: score unique records.
    unique = list({r.id: r for r in c.records}.values())
    index = {r.id: i for i, r in enumerate(unique)}
    rows = [index[r.id] for r in c.records]
    shadows = np.stack([attack.likelihood_max(p, unique)[rows] for p in shadow_prompts])
    target = np.concatenate(
        [
            attack.likelihood_max(p, part.records)
            for p, part in zip(target_prompts, parts, strict=True)
        ]
    )
    scores["query_likelihood_lira"] = lira_offline(target, shadows)
    _log("shadow games scored")

    short = int(sum(len(r.text.split()) < MIN_WORDS for r in c.records))
    extra = {"query": {"repeat_short_candidates": short, "prefix_words": PREFIX_WORDS}}
    return _write_metrics(out, config, c, scores, extra)


def _prompts(game: Game, records: Sequence[Record], paraphrases: Path | bool) -> list[Prompt]:
    demos = demonstrations(game, records)
    if paraphrases:
        files = sorted(Path(paraphrases, "paraphrases").glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"no paraphrases saved in {paraphrases}")
        text = {row["id"]: row["paraphrase"] for f in files for row in read_jsonl(f)}
        demos = {
            pid: [dataclasses.replace(r, text=text[r.id]) for r in rs if text[r.id] is not None]
            for pid, rs in demos.items()
        }
    return [(p.label, tuple(demos[p.prompt_id])) for p in game.prompts]


def _by_label(prompts: Sequence[Prompt]) -> dict[str, list[Prompt]]:
    out: dict[str, list[Prompt]] = defaultdict(list)
    for p in prompts:
        out[p[0]].append(p)
    return out


# The largest value over each record's pairs; pairs are grouped by record, in record order, with
# counts[i] pairs for record i.
def _max(counts: Sequence[int], values: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts)
    if (counts == 0).any():
        raise ValueError("a candidate's topic has no prompt in the game")
    return np.maximum.reduceat(np.asarray(values, dtype=float), np.cumsum(counts) - counts)


def _longest_run(a: list[str], b: list[str]) -> int:
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


if __name__ == "__main__":
    # python -m dleak.attacks.query configs/<group>/<name>.yaml
    from dleak.generation.methods import load

    run_query(load(sys.argv[1])[0])
