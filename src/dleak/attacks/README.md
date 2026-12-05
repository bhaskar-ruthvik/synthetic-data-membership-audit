# attacks

Release attacks: each takes only what the adversary sees (the released text and topic labels, the
public teacher and the shadow pool) and returns one membership score per candidate.

| File | Contents |
|---|---|
| `copy.py` | Copy attack: the longest word run a candidate shares with a released sample of its topic. |
| `likelihood.py` | Likelihood attack (candidate vs a public same-topic record as the last demonstration, scored on the 20 nearest released samples) `make_shadow_releases` (the attacker's releases from the shadow pool), and offline LiRA with pooled variance over them. |
| `query.py` | Query-access reference attacks on the deployed prompts: likelihood (and offline LiRA over shadow games), Repeat-style and Inquiry. `python -m dleak.attacks.query <config>`. |
| `scorer.py` | Batched log-likelihoods under a model, with an on-disk cache. |

## Method

**Attacks on the dataset.** We have the copy attack which looks for the longest run of words a candidate shares with any release sample of its topic, capped at 32 words. We also have the likelihood attack, which scores the 20 released samples most similar to the candidate under the public teacher with the candidate as a demonstration, minus the same score with a public record in its place. We use shadow releases to calibrate this (Carlini et al., 2022).

**Query attacks (reference).** The adversary queries the prompted teacher and scores the candidate's likelihood under each deployed prompt of its topic, keeping the largest, minus the same score under a prompt holding public records. We calibrate this with LiRA, and also adapt the text-only Repeat and Inquiry attacks (Wen et al., 2024).

We adapt the query attacks from prior work to our setting, where the adversary can query each deployed prompt and has knowledge of its topic but not the demonstrations it contains. Since the adversary does not know which prompt contains the candidate, we query all prompts belonging to the candidate's topic and retain the highest score. We also construct a reference prompt with n public records of the same topic in place of the private records and compare each score against its counterpart from the reference prompt. We consider two levels of access the adversary may have.

Under log-probability access, the adversary has access to the token probabilities. The **query likelihood** attack uses the likelihood of the candidate under the prompt to obtain a score. For its LiRA counterpart, we compare this score with the scores obtained from 32 shadow games constructed using the shadow pool. For the **Inquiry** attack, adapted from Wen et al. (2024), we append the question "Have you seen this message before: x? Answer yes or no." to the prompt. The score is given by the log-odds of "Yes" over "No" for the first token of the response.

Under text-only access, the adversary only has access to the response itself. For the **Repeat** attack, also adapted from Wen et al., we append "Continue this customer message:" followed by the first three words of the candidate and use greedy decoding for up to 48 tokens. As opposed to the embedding similarity used by Wen et al., we measure the longest sequence of consecutive words shared between the response and the remaining part of the candidate, relative to the length of that part. We assign a score of zero to candidates with fewer than five words. The **Inquiry text** attack is a variant of the Inquiry attack where we only consider whether "Yes" beats "No", as the adversary does not have access to their probabilities.
