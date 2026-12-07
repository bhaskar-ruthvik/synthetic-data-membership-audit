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

## Method

**Plain generation.** A publisher utilizes private records as in-context demonstrations combined with general instructions to generate a synthetic dataset based on those demonstrations. Each prompt holds n private records of one topic, and the teacher writes 16 samples per prompt.

There are a few alternatives to plain prompting. We measure the leakage under each of these methods:

1. **Copy filter.** Generate the dataset as usual and drop any samples that share long-match phrases with a private record.
2. **Attack-matched filter.** Measure the likelihood drop for each sample when a private record is included v/s replaced with a public record of the same intent, and withhold the samples that depend the most on a record (Cohen-Wang et al., 2024; Ma et al., 2026). No formal guarantee. A record's exposure is the sum of the positive likelihood drops it causes across the samples of its prompt, and the filter withholds samples until no record's exposure is above a threshold tau.
3. **Paraphrased demonstrations.** Rewrite the private records by paraphrasing before using them as demonstrations for the generation task.
4. **Task description only.** Zero-shot generation of the dataset without including any private examples. Serves as a baseline.
5. **DP few-shot generation.** Generating with a formal differential-privacy guarantee (Tang et al., 2024). Requires a large pool of private records and can come with a cost in utility.

**Attack-matched filter in detail.** For each sample and each record of its prompt, the record's contribution is how much the record, as a demonstration, raised the sample's teacher likelihood, c_r(s) = log p(s | P) - log p(s | P with r swapped for a public record of the same intent). Contributions are computed once. A record's exposure is the sum of its positive contributions. The filter withholds the sample that contributes most to the most exposed record, recomputes the exposures and repeats until no record's exposure is above tau. Exposure is built from the teacher, so it is a proxy for what the attack sees rather than the attack's own statistic. The random-drop control removes the same number of samples from each prompt.

**DP generation in detail.** For each of the 8 topics, we draw a pool of 192 records from the private pool, giving 8 prompts per game. For each new token, we draw 40 records from the pool at random, afresh for every token, and place each in its own one-shot prompt followed by the message generated so far. The shortlist is the top 100 tokens under a public prompt that holds no records, plus stop tokens; it depends only on public information and on tokens already released, so it costs no privacy. Each of the 40 prompts spreads one vote over the shortlist according to the teacher's next-token distribution. We sum the votes, add Gaussian noise with standard deviation sigma times sqrt(2) to each token's total and append the top token. Replacing one record changes one of the 40 vote vectors, which moves the total by at most sqrt(2) in l2 norm, so sigma is the noise multiplier relative to this sensitivity. Each token is a subsampled Gaussian mechanism with sampling rate 40/192 and noise multiplier sigma. We compose the planned 2,048 steps per pool (64 samples of 32 tokens) with the numerical accountant of Gopi et al. (2021) at delta = 1e-5, which gives epsilon = 12.65, 7.65 and 5.44 for sigma = 4, 6 and 8. These values are planned upper bounds.

**Number-sequence stress test.** The teacher generates number sequences instead of the data but contains private records in its prompt. We run the same attacks on these sequences. We also run a control that has no demonstrations to see if task-unrelated data in the prompt is safe.
