# students

| File | Contents |
|---|---|
| `api.py` | LoRA fine-tuning of the student on a release, the student as a scorer, and topic prediction for accuracy. Each training example is the message, its topic and the end token. |
| `attacks.py` | Student likelihood attack (student minus base model log-likelihood of the training example) and its offline LiRA version over shadow students; `sample_student` draws the text the release attacks are also run on (see `src/dleak/run.py`). |
