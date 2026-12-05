# Do Few-Shot Demonstrations Leak through Distillation? Auditing Synthetic Data and Student Models
> CSCE 689: Special Topics in AI Security and Privacy - Course Project

Organizations generate synthetic training data by prompting a large language model with private
records as few-shot demonstrations, then release the dataset or a student model distilled from it.
This repository audits such releases with membership inference under a release-only threat model:
the adversary sees only the released dataset (or student), the generation instruction and public
resources, and asks whether a candidate record was one of the demonstrations. It also measures
five generation methods meant to reduce the leak (a copy filter, an attack-matched filter,
paraphrased demonstrations, a task description only, and differentially private generation),
each against an adversary who knows the method, with the accuracy of the students they produce.

![Setting](docs/figures/setup.png)

## Results

AUROC with 95% bootstrap intervals; chance is 0.5. Banking77, Qwen3-8B teacher, Qwen3-0.6B student.

![Attacks at n = 16](docs/figures/attacks.png)

Release LiRA AUROC falls with the number of demonstrations: 0.598 at n = 4, 0.560 at n = 16
(50 games each) and 0.535 at n = 64 (13 games). Defenses at n = 16, 5 games each:

| Condition | Release LiRA AUROC | Student accuracy |
|---|---|---|
| No defense | 0.567 | 0.642 |
| Copy filter | 0.562 | 0.628 |
| Attack-matched filter at tau = 32 (36% kept) / random drop | 0.552 / 0.555 | 0.524 / 0.542 |
| Same at plain's release size (64 samples per prompt, tau = 64) / random drop | 0.571 / 0.566 | 0.631 / 0.643 |
| Paraphrased demonstrations | 0.563 | 0.626 |
| Task description only | 0.512 | 0.586 |
| DP, ε ≈ 12.7 / 7.7 / 5.4 (192-record pool per topic) | 0.502 / 0.506 / 0.506 | 0.686 / 0.717 / 0.696 |
| Plain generation from the same 192-record pool | 0.510 | 0.615 |
| References: real records (n = 16 size / DP size), zero-shot base | | 0.771 / 0.840, 0.179 |

With a Qwen3-1.7B student on the n = 16 releases (50 games), student LiRA AUROC is 0.527 against
0.513 with 0.6B (paired +0.014 [+0.001, +0.028]), while LiRA on the student's text is unchanged
(0.541 for both; paired +0.000 [-0.008, +0.009]). Accuracy is 0.687 against 0.652 (real records
0.817, zero-shot 0.210, 5-game references).

![Defenses](docs/figures/defenses.png)


## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. Dependencies are pinned in `uv.lock`.
Run every command from the repository root.

```bash
uv sync                    # creates .venv from uv.lock
uv run pytest              # fast tests
uv run pytest -m slow      # tests that load Qwen3-0.6B
uv run ruff check . && uv run ruff format --check .
```

Banking77 (`PolyAI/banking77`, train and test merged, near-duplicates collapsed) is split once
into four disjoint pools: private 50%, shadow 30%, dev 10%, test 10%. Pools are built on first
use. All runs use seed 0.

### Quick run on a laptop

`dev_small` uses Qwen3-0.6B as teacher and student, one game of 8 prompts at n = 4 and 8 shadow
releases, and writes to `data/` and `results/dev_small/`. Only its AUROC is meaningful: it has
too few non-members for a TPR at 1% FPR.

```bash
uv run python -m dleak.run configs/dev/dev_small.yaml             # release attacks
uv run python -m dleak.run configs/dev/dev_small.yaml students    # student attacks
```

### Full runs

The other configs write to `${DLEAK_ROOT}/data` and `${DLEAK_ROOT}/results/<name>` and fail if
`DLEAK_ROOT` is unset. Each stage is one command:

```bash
export DLEAK_ROOT=/path/to/dleak
# plain generation, copy filter, attack-matched filter, random drop, canaries
uv run python -m dleak.run configs/<group>/<name>.yaml [students]
# paraphrase, task description, number sequences, DP
uv run python -m dleak.generation.methods configs/<group>/<name>.yaml [students]
# student accuracy: every target student in a directory, the zero-shot base model, or a
# student trained on real private records of the same size as one release
uv run python -m dleak.eval.utility configs/<group>/<name>.yaml $DLEAK_ROOT/results/<name>/students
uv run python -m dleak.eval.utility configs/<group>/<name>.yaml base
uv run python -m dleak.eval.utility configs/<group>/<name>.yaml real
```

Every stage resumes: finished shards, releases, shadow releases and students are reused, so an
interrupted job can be resubmitted as it is.

### On a Slurm cluster

All reported runs used the TAMU VISION cluster, one NVIDIA H200 (141 GB), 14 CPU cores and
200 GB RAM per job. Compute nodes have no internet access and no uv. On a login node, with the
same `DLEAK_ROOT` and `HF_HOME` the job uses (`scripts/vision/run.sbatch` defaults them to
`/scratch/user/$USER/dleak` and `/scratch/user/$USER/hf_cache`):

```bash
uv sync
export DLEAK_ROOT=/scratch/user/$USER/dleak HF_HOME=/scratch/user/$USER/hf_cache
uv run python -m dleak.data.banking77 configs/plain/plain_n16.yaml # builds the pools
uv run hf download Qwen/Qwen3-8B && uv run hf download Qwen/Qwen3-0.6B
uv run hf download Qwen/Qwen3-1.7B                                  # 1.7B student only
```

Then submit one stage per job. `DLEAK_MODULE` picks the entry point (default `dleak.run`), and
the default time limit is 12 h:

```bash
sbatch --chdir=$PWD scripts/vision/run.sbatch configs/<group>/<name>.yaml [students]
sbatch --chdir=$PWD --export=ALL,DLEAK_MODULE=dleak.generation.methods \
    scripts/vision/run.sbatch configs/<group>/<name>.yaml [students]
sbatch --chdir=$PWD --time=04:00:00 --export=ALL,DLEAK_MODULE=dleak.eval.utility \
    scripts/vision/run.sbatch configs/<group>/<name>.yaml base
```

## Reproducing the results

The release stage writes `results/<name>/metrics.json` and `scores.npz`; the student stage
writes `results/<name>/students/metrics.json`; `dleak.eval.utility` writes `utility.json` in each
student's directory, `utility_zero_shot.json` (base) and `real_student/utility.json` (real).
Times are wall clock on one H200; run the plain conditions first, since the others reuse their
releases or shadow releases.

| Result | Configs | Entry point | Time |
|---|---|---|---|
| Attacks on release and students, n = 4 and 16 (50 games) | `students_n4`, `students_n16` | `dleak.run`, then `students` | 2-3 h per stage |
| Attacks by n (2, 5 and 13 games) | `plain_n4`, `plain_n16`, `plain_n64` | `dleak.run` [`students`] | 2-3 h per stage |
| Copy filter (reuses the plain releases) | `plain_n{4,16,64}_filtered` | `dleak.run` [`students`] | minutes, then 1-1.5 h |
| Attack-matched filter and random drop, tau in {4, 32, 64, 128, 256} (reuse `plain_n16`) | `plain_n16_matched_*`, `plain_n16_random_*` | `dleak.run` [`students`, tau = 32] | 10-30 min each, students 1-1.5 h |
| Same on students, tau = 32 (reuse `students_n16`) | `students_n16_matched_32`, `students_n16_random_32` | `dleak.run` [`students`] | 2 h per stage |
| Filter at plain's release size: 64 samples per prompt on the `plain_n16` game, then tau = 64 and its random drop | `plain_n16_s64`, then `plain_n16_s64_matched_64`, `plain_n16_s64_random_64` | `dleak.run` [`students`] | 1.5 h, then 1-1.5 h per stage |
| Plain generation on the DP game (192 records per prompt) | `plain_n192` | `dleak.run` [`students`] | 5 h per stage |
| Student size: Qwen3-1.7B student on the `plain_n16` releases | `plain_n16_student_1p7b` | `dleak.run ... students` | 1.5 h |
| Same over 50 games (reuses the `students_n16` releases) | `students_n16_student_1p7b` | `dleak.run ... students` | 3.5 h |
| Paraphrased demonstrations | `paraphrase_n16` | `dleak.generation.methods` [`students`] | 1.5 h per stage |
| Task description only | `task_description_n16` | `dleak.generation.methods` [`students`] | 1 h per stage |
| DP generation, sigma in {4, 6, 8} (resubmit, or pass `--time`) | `dp_m40_sigma{4,6,8}` | `dleak.generation.methods` [`students`] | 25-28 h, then 5-8 h |
| Number-sequence stress test and its control (release only) | `numbers_n16`, `numbers_n16_control` | `dleak.generation.methods` | 2.5-3.5 h |
| Planted canaries (reuse `students_n16` shadows) | `canaries_n16` | `dleak.run` | under 1 h |
| Query-access reference (plain and paraphrased prompts) | `students_n4`, `students_n16`, `plain_n16`, `plain_n64`, `paraphrase_n16` | `dleak.attacks.query` | 1-3 h each |
| Student accuracy | any of the above | `dleak.eval.utility` | 5-50 min |
| Accuracy references: real records (320 for `plain_n16` and `plain_n16_student_1p7b`, 512 for `dp_m40_sigma4`) and zero-shot | `plain_n16`, `dp_m40_sigma4`, `plain_n16_student_1p7b` | `dleak.eval.utility ... real` / `base` | minutes |

Paired differences between two conditions scored on the same candidates (a filter and its random
drop, or a defense and the plain release), with 95% intervals:

```bash
R=$DLEAK_ROOT/results
uv run python -m dleak.eval.compare $R/plain_n16_matched_32 $R/plain_n16_random_32
uv run python -m dleak.eval.compare $R/students_n16_matched_32/students $R/students_n16/students
# two differently named attacks on the same candidates: query access vs the release
uv run python -m dleak.eval.compare $R/students_n16/query $R/students_n16 \
    query_likelihood_lira likelihood_lira
```

## Method

![Likelihood attack](docs/figures/attack.png)

- **Membership game.** Each prompt holds n private records of one topic, and no record is used
  twice in a game. Non-members are drawn from the same private pool; prompts and non-members
  cycle through the 8 topics. A condition pools several games. DP prompts instead draw from a
  pool of 192 records per topic (`game.n` is the pool size).
- **Copy attack.** The longest word run (up to 32) a candidate shares with any released sample of
  its topic.
- **Likelihood attack.** How much more likely the 20 most similar released samples (TF-IDF, same
  topic) are under the public teacher with the candidate as the last demonstration than with a
  public record of the same topic. **LiRA** compares this with the candidate's value on 32 shadow
  releases generated by the same method from the shadow pool, which cannot contain it; filters
  are applied to the shadow releases too.
- **Student attacks.** The student's log-likelihood of the candidate's training example (message,
  topic and end token) minus the base model's, its LiRA version against 32 shadow students, and
  every release attack applied to text the student generates (as many samples as its training
  set, same temperature and top-p as the release).
- **Query access (reference).** An adversary who can query each deployed prompt (its topic known,
  its demonstrations not) scores a candidate on every prompt of its topic and keeps the largest,
  minus the same under a prompt of public stand-ins: the candidate's likelihood (with offline
  LiRA over 32 shadow games), a Repeat-style continuation of its first three words and an
  Inquiry ("have you seen this message"), after Wen et al. (2024). Results in
  `results/<name>/query/`.
- **Metrics.** AUROC, and TPR at 1% FPR. Each game is split in half, members and non-members
  alike; the threshold is set on the first half's non-members and read on the second half.
  95% bootstrap intervals (1,000 draws) resample members by prompt and non-members individually;
  on students, whole games are resampled. We count a result as leakage when the AUROC interval
  excludes 0.5 and the TPR lower bound is above 1%.
- **Control.** Every attack is also scored with membership shuffled within each topic
  (`shuffled_label_control` in `metrics.json`); it stays at chance.
- **Number sequences.** A stress test: the prompt keeps the demonstrations but asks the teacher to
  continue a random number sequence, so any signal must travel through numbers unrelated to the
  records. A control release uses the same prompts without demonstrations.
- **DP.** Tang et al. (2024): every token is a noisy vote over 40 one-shot prompts drawn from the
  pool, with 64 samples of up to 32 tokens per pool. The planned ε is an upper bound at δ = 1e-5.

| Setting | Value |
|---|---|
| Teacher sampling | temperature 1.0, top-p 0.95, up to 64 new tokens, 16 samples per prompt |
| Game size (n = 16, defenses) | 20 prompts (320 members) and 400 non-members per game, 5 games |
| Game size (students, n = 16, 50 games) | 24 prompts (384 members) and 40 non-members per game |
| Likelihood attack | 20 nearest released samples per candidate, 32 shadow releases |
| Student fine-tuning | LoRA r = 16, α = 32, dropout 0.05; lr 2e-4, 3 epochs, batch 16, 128 tokens |

## Layout

| Path | Contents |
|---|---|
| `src/dleak/data/` | Banking77 loading, topic grouping, deduplication, pools, games, canaries |
| `src/dleak/generation/` | Teacher generation, copy and attack-matched filters, paraphrase, task description, numbers, DP and its accountant |
| `src/dleak/students/` | LoRA fine-tuning, student attacks |
| `src/dleak/attacks/` | Scorer, copy and likelihood attacks, offline LiRA, query-access reference attacks |
| `src/dleak/eval/` | Metrics, bootstrap intervals, paired comparisons, student accuracy |
| `src/dleak/run.py` | Release and student stages for plain generation, filters and canaries |
| `src/dleak/{config,io,runtime,text}.py` | Config loading, pool and release files, devices and model loading, word runs and n-grams |
| `configs/` | One config per condition, in folders by experiment (see `configs/README.md`) |
| `scripts/vision/` | Slurm job script |
| `tests/` | Unit tests; `-m slow` loads a real model |
| `docs/figures/` | Figures used in this README |
| `paper/figures/` | Report figures: LaTeX sources, `forests.py` and `tau_sweep.py` (run from that folder) and the metrics they read (`metrics_dump.json`) |
