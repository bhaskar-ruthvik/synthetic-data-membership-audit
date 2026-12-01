# data

Builds the records and the membership game every stage reads.

| File | Contents |
|---|---|
| `banking77.py` | Loads Banking77 (train and test merged), groups the 77 intents into 8 topics, collapses near-duplicates (word 3-gram Jaccard 0.5) and splits the private, shadow, dev and test pools. `python -m dleak.data.banking77 <config>` builds them. |
| `game.py` | Draws a game: prompts of n private records of one topic, no record in two prompts, and non-members from the same pool. Also gives each prompt its demonstrations. |
| `canaries.py` | Planted records for the canary conditions, built from public (dev pool) records: copied verbatim into the release, with a high-perplexity ending, or with a unique personal detail. |
