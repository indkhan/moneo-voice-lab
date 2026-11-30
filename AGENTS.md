# Working in Moneo Voice Lab

The [project plan](plan.md) sets the research direction. Start from a failure a caller experiences, find the latest relevant experiment in the [log](research/voice-duplex/LOG.md), and check open PRs for evidence or work worth reusing.

- Trace the bottleneck through the actual implementation. Identify the representation, state, decoding step or data decision that a change would affect. Compare it with the incumbent and a credible alternative, including a simple control where informative.
- Freeze splits, the success criterion and scoring before opening a holdout. Keep contributors and related scenario families together. Record the model revision, data and code fingerprints, runtime settings, hardware, reproduction command and failures. Distinguish a synthetic probe, a timed software replay, a device capture and a human evaluation in the report.
- Measure the financial outcome the caller receives. Include wrong or stale amounts, missed valid requests and the time to the completed useful information. Promote a change when the matched call and held-out evidence justify it. A model's prior integration cost gives it no preference.
- Keep recordings and derived personal data under the ignored root `audio/`, including source names, split mappings, waveforms, transcripts, embeddings, adapter weights and review exports. Use synthetic ledgers for tool experiments. Check staged paths before each small, focused commit.
- Commit the main line of research directly to `main` in small, focused commits. Use a branch only for an isolated side experiment that may be thrown away, and merge what survives back to `main`.
- Work directly when one researcher can answer the question. Delegate to GPT-6.2 Sol when an independent experiment or review materially helps. For an important finding, have the measurements and their interpretation independently checked.
