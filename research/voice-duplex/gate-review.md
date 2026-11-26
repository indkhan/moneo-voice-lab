# Review of early reads and a speech-native front end

**Decision.** Keep both proposals experimental. The trace supports testing whether a partial utterance can buy time for a read. It provides no measured reduction in time to a correct, audible financial answer.

## What the replay establishes

The saved trace entered Git in `a6f0e06` and moved in `684965d`. The producer, `experiments/spike-end-to-end/e2e.py`, selects the first eligible English test prompts by class and synthesizes a single Pocket TTS voice. The 26 rows comprise 14 reads (four with a scripted 700 ms pause), six writes and six small-talk turns. All start with the assistant silent. One write has an end-to-end error but retains a routing trace and counts in the replay. The producer still writes to the old `spike/e2e.json` path. This audit reran the replay against the checked-in JSON only.

| Minimum score | Consecutive hits | Read turns triggered / 14 | Other turns triggered / 12 | Median lead on triggered reads |
|---:|---:|---:|---:|---:|
| 0 | 1 | 14 | 3 | 1,465 ms |
| 0 | 2 | 11 | 1 | 1,180 ms |
| 0.4 | 1 | 12 | 1 | 1,595 ms |
| 0.4 | 2 | 11 | 0 | 980 ms |
| 0.6 | 1 | 10 | 0 | 1,595 ms |
| 0.6 | 2 | 9 | 0 | 1,180 ms |

The script correctly counts the first qualifying streak strictly before the recorded endpoint. “Correct” means the eventual **route label** matches. The trace omits partial text and query arguments, so a read for the wrong account or period still earns credit. Adjacent classifications share most of their audio. Scores and timestamps are rounded, and frame arrival precedes transcription and classification. Lead therefore measures audio position against a trim-derived endpoint. Misses drop out of the median, which explains how a stricter gate can appear faster. Zero observed false starts on twelve negatives offers little assurance, especially after comparing six settings on the same rows.

## Consequences for Moneo

**Speculative reads.** The producer called a reasoner instructed to invent figures and timed a synthesized chunk. It never executed a financial query or measured playback. A credible next trial would shadow the gate on held-out speakers against endpoint-only dispatch. Log wall-clock decision time, the normalized query at launch and commit, discarded work, and time to the first audible correct figure across *all* turns. Include late corrections to merchant, account and period. Reuse a result only when the final authorized query matches. Keep speculative writes out of the experiment and preserve tap-to-save proposals.

**Speech-native front end with a finance backend.** Prosody may improve turn-taking, but this trace tests a text router over repeated STT and includes neither overlapping speakers nor a speech-native model. A fluent acknowledgment can mask a slow backend, and an interrupted or corrected reply can leave stale audio queued after the card changes. Compare both front ends on identical audio and the same authenticated backend. Give each turn and card revision an identifier, cancel superseded playback, and verify spoken amounts against the returned card. Score interruptions, stale figures and time to a grounded answer separately from time to first sound. Those measurements can justify a change to the current cascade.
