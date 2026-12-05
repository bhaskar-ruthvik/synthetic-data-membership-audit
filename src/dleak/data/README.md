# data

Builds the records and the membership game every stage reads.

| File | Contents |
|---|---|
| `banking77.py` | Loads Banking77 (train and test merged), groups the 77 intents into 8 topics, collapses near-duplicates (word 3-gram Jaccard 0.5) and splits the private, shadow, dev and test pools. `python -m dleak.data.banking77 <config>` builds them. |
| `game.py` | Draws a game: prompts of n private records of one topic, no record in two prompts, and non-members from the same pool. Also gives each prompt its demonstrations. |
| `canaries.py` | Planted records for the canary conditions, built from public (dev pool) records: copied verbatim into the release, with a high-perplexity ending, or with a unique personal detail. |

## Method

We build each condition from the same membership game to ensure that we compare the attacks and defenses on the same candidates. We first combine the training and test splits of Banking77, collapse near-duplicates and group the 77 intents into 8 topics. The records within each topic are then split once into four disjoint pools: a private pool (50%), a shadow pool (30%), a development pool (10%) and a test pool (10%). Both members and non-members are drawn from the private pool. The shadow pool is only used by the adversary, for shadow releases, shadow students and the public records the attacks compare against, while the test pool is only used to evaluate student accuracy.

For each game, we construct a set of prompts, each comprising n records of the same topic from the private pool. We ensure that no record is used twice within a game. Additionally, both the prompts and the non-members cycle through the 8 topics so that members and non-members cover the same topics, in equal shares when the number of prompts is a multiple of 8. As such, the only distinction between members and non-members is whether they were shown to the teacher. Therefore, any signal the attack picks up should come from membership and not from the topics. We pool the results of several independent games for each condition.
