# configs

One YAML file per condition; `name` is the file stem and the results directory. The `dev_small*`
configs write to `data/` and `results/` in the repository; all others need `DLEAK_ROOT`.

| Folder | Conditions |
|---|---|
| `dev/` | `dev_small*`: laptop runs with Qwen3-0.6B as teacher and student; `pilot_n16`: timing pilot |
| `plain/` | Plain generation at n = 4, 16 and 64 (`plain_n*`), the 50-game versions with students (`students_n*`), and plain_n16 with a Qwen3-1.7B student |
| `copy_filter/` | Copy filter on the plain releases |
| `matched_filter/` | Attack-matched filter (`*_matched_<tau>`) and its random-drop control (`*_random_<tau>`) on the plain_n16 and students_n16 releases |
| `methods/` | Paraphrased demonstrations, task description only, and DP generation at sigma = 4, 6, 8 |
| `matched_accuracy/` | Comparisons at equal release size: 64 samples per prompt on the plain_n16 game, filtered at tau = 32 and, back to about 16, at tau = 64 (with its random drop), and plain generation on the DP game (`plain_n192`) |
| `checks/` | Planted canaries and the number-sequence stress test with its control |

`label_descriptions.yaml` holds the topic descriptions used by the task-description method.
