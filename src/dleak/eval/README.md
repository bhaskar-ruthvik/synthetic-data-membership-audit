# eval

| File | Contents |
|---|---|
| `candidates.py` | Members and non-members of a release, pooled across the games of one condition. |
| `metrics.py` | AUROC, TPR at 1% FPR with the threshold set on a calibration half, bootstrap intervals and the shuffled-label control. |
| `compare.py` | Paired differences between two conditions scored on the same candidates: `python -m dleak.eval.compare <dir a> <dir b> [<attack in a> <attack in b>]`. |
| `utility.py` | Student topic accuracy on the test pool, the zero-shot base model and a student trained on real records: `python -m dleak.eval.utility <config> <students dir> \| base \| real`. |
