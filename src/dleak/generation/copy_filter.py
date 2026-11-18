from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

from dleak.io import Record, read_release, write_release
from dleak.text import ngrams, words

MIN_WORDS = 8


# Copy filter (defense, and the basis of the beyond-copying analysis). The publisher drops every
# sample that shares a run of MIN_WORDS words with any private record. Records shorter than that
# are matched whole, since otherwise a verbatim copy of a short query would pass the filter. A
# finished filtered release is returned as it is.
def copy_filter(
    release_dir: str | Path,
    private: Sequence[Record],
    out_dir: str | Path,
    min_words: int = MIN_WORDS,
) -> Path:
    release = read_release(release_dir)
    if (Path(out_dir) / "manifest.json").exists():  # finished; rewriting it races other jobs
        done = read_release(out_dir).manifest
        same = (done.game, done.seed, done.config["copy_filter"]["min_words"]) == (
            release.manifest.game,
            release.manifest.seed,
            min_words,
        )
        if not same:
            raise ValueError(f"{out_dir} holds another filtered release")
        return Path(out_dir)
    protected: dict[int, set[tuple[str, ...]]] = {}
    for r in private:
        tokens = words(r.text)
        n = min(len(tokens), min_words)
        if n:
            protected.setdefault(n, set()).update(ngrams(tokens, n))
    kept = [
        s
        for s in release.samples
        if not any(ngrams(words(s.text), n) & grams for n, grams in protected.items())
    ]
    source = release.manifest
    manifest = dataclasses.replace(
        source,
        run_id=Path(out_dir).name,
        method=f"{source.method}+copy_filter",
        config={
            **source.config,
            "copy_filter": {
                "source_run": source.run_id,
                "min_words": min_words,
                "removed": len(release.samples) - len(kept),
            },
        },
        git_commit="unknown",
        created_at="",
    )
    return write_release(out_dir, kept, manifest)
