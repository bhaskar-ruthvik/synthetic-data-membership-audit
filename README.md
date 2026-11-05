# Do Few-Shot Demonstrations Leak through Distillation? Auditing Synthetic Data and Student Models
> CSCE 689: Special Topics in AI Security and Privacy - Course Project

Organizations increasingly generate synthetic training data by prompting a large language model with
private records as few-shot demonstrations, then release the resulting dataset or a student model
distilled from it. Prior membership inference work assumes query or logit access to the prompted
model, so it remains unclear whether demonstrations leak when only the dataset or student is
released. We propose a membership audit of such releases under a release-only threat model, in
which the adversary sees only the released artifact, the generation instructions, and public
resources. To separate leakage by verbatim copying from leakage beyond copying, we also attack
copy-filtered releases and further compare leakage through the dataset with leakage through a
student trained on it, measuring whether distillation amplifies or reduces exposure. Finally, we
compare five generation methods (a copy filter, an attack-matched filter, paraphrased
demonstrations, a task description only, and differentially private generation) at matched student
accuracy, evaluating filters against an adversary who knows them.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                # creates .venv from uv.lock
uv run pytest          # tests
uv run ruff check .    # lint
uv run ruff format .   # format
```

## Layout

| Path | Contents |
|---|---|
| `src/dleak/data/` | Banking77 loading, label grouping, deduplication, pools |
| `src/dleak/generation/` | Prompts, teacher generation, generation methods, DP, number sequences |
| `src/dleak/students/` | Student fine-tuning (LoRA), accuracy evaluation |
| `src/dleak/attacks/` | Scorer and membership attacks |
| `src/dleak/eval/` | Metrics, confidence intervals, controls, plots |
| `configs/` | Experiment configs (`dev_small` runs on a laptop) |
| `scripts/slurm/` | Job templates for GRACE / VISION |
| `results/` | Run outputs (ignored by git; manifests are kept) |

