# attacks

Release attacks: each takes only what the adversary sees (the released text and topic labels, the
public teacher and the shadow pool) and returns one membership score per candidate.

| File | Contents |
|---|---|
| `copy.py` | Copy attack: the longest word run a candidate shares with a released sample of its topic. |
| `likelihood.py` | Likelihood attack (candidate vs a public same-topic record as the last demonstration, scored on the 20 nearest released samples) `make_shadow_releases` (the attacker's releases from the shadow pool), and offline LiRA with pooled variance over them. |
| `query.py` | Query-access reference attacks on the deployed prompts: likelihood (and offline LiRA over shadow games), Repeat-style and Inquiry. `python -m dleak.attacks.query <config>`. |
| `scorer.py` | Batched log-likelihoods under a model, with an on-disk cache. |
