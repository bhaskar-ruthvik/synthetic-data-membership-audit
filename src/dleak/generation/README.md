# generation

Turns a game into a release: the samples the publisher would publish, with a manifest recording
the game and settings. Finished shards and releases are reused when a run is resumed.

| File | Contents |
|---|---|
| `api.py` | Plain generation, the teacher loader, the teacher as a scorer, and `apply_filters` (copy and attack-matched filters on a release). |
| `methods.py` | Paraphrase, task description, number sequences and DP; `load` reads their config sections and `install` points the runner at them. Entry point: `python -m dleak.generation.methods <config> [students]`. |
| `settings.py` | Settings of those methods. |
| `teacher.py`, `prompts.py`, `shards.py` | Sampling (and greedy replies, for the query attacks) from the teacher, prompt construction (shared with the likelihood attack) and sharded, resumable generation. |
| `copy_filter.py` | Copy filter: drops samples sharing an 8-word run with a private record. |
| `matched_filter.py` | Attack-matched filter: leave-one-out exposure of each demonstration on each sample, withheld until every record's exposure is at most tau; also the random-drop control. |
| `paraphrase.py` | Paraphrased demonstrations. |
| `task_description.py` | Prompts with a written description of the topic and no demonstrations. |
| `numbers.py` | Number-sequence stress test and its control. |
| `dp.py`, `accountant.py` | DP few-shot generation (Tang et al., 2024) and its numerical privacy accountant (Gopi et al., 2021). |
| `fake.py` | Synthetic releases with known copying, for testing attacks. |
