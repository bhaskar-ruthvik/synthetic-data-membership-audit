# eval

| File | Contents |
|---|---|
| `candidates.py` | Members and non-members of a release, pooled across the games of one condition. |
| `metrics.py` | AUROC, TPR at 1% FPR with the threshold set on a calibration half, bootstrap intervals and the shuffled-label control. |
| `compare.py` | Paired differences between two conditions scored on the same candidates: `python -m dleak.eval.compare <dir a> <dir b> [<attack in a> <attack in b>]`. |
| `utility.py` | Student topic accuracy on the test pool, the zero-shot base model and a student trained on real records: `python -m dleak.eval.utility <config> <students dir> \| base \| real`. |

## Method

To obtain a calibrated TPR, we split both the members and non-members of each game into two halves. We set the threshold at 1% FPR using the non-members of the first half and evaluate the TPR on the members of the second half, so none of the candidates used in this evaluation are seen when setting the threshold. To measure uncertainty, we use a bootstrap that resamples members by prompt and non-members individually, across 1,000 draws, to obtain the 95% intervals. However, for attacks on students, we resample whole games since the members of a game share the same student and are therefore not independent. We also evaluate each attack with membership shuffled within each topic. If the attack is indeed picking up a signal from membership and not from the topics, we expect its performance under this setting to be at chance.
