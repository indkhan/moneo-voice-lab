# Moneo Voice Lab — Project Plan

## Goal

Build a real-time, full-duplex voice assistant that handles personal finance more accurately and naturally than the best available alternatives. Keep private speech local and let independent backend tasks progress while the caller continues speaking. A modular pipeline, a native speech-to-speech model, a hybrid, or a new design can earn its place on the same call scenarios.

The competitive target is to outperform OpenAI Realtime and other voice assistants on financial conversations. Compare them on identical spoken requests, fixture tools and interruptions. Measure exact financial arguments, wrong or stale amounts heard, time to the completed correct amount, and recovery after a correction. Report coverage, resource use and the model version alongside each comparison.

## Desired behavior

- Listen continuously, even while speaking. Handle interruptions, pauses, corrections and acknowledgements naturally. Stop playback immediately when genuinely interrupted.
- Start reasoning and safe read-only work as soon as enough of a request is understood, without waiting for the user to finish speaking. Revise or discard speculation when the request changes.
- Run multiple independent reasoning sessions concurrently. Keep talking to the user, track each task, deliver results when appropriate, and support task-specific follow-ups, corrections, status checks and cancellation. Interrupting speech must not automatically cancel unrelated work.
- Answer straightforward financial questions quickly using reliable tools and structured data. Ground monetary facts in verified results, and require explicit approval for financial changes.

## How to choose an architecture

Make quality the first comparison. Measure whether the caller got the requested amount, category, currency and period, whether a correction took effect, and whether unrelated work continued. Among designs that meet those needs, prefer the one with lower memory, compute, transfer of personal data and cost per completed request. Keep a record of the failure that would make us replace each working choice. Whistle's reusable audio states and Woof's incremental decoder illustrate how changing a model internally can open up a new experiment. Both remain replaceable.

| Part of the call | Competing experiments | Outcome that decides |
|---|---|---|
| Recognition and personalization | Inspect early, middle and final acoustic states. Compare a shared encoder and specialized heads with an independent recognizer, a streaming transducer and contextual decoding. Test a relevant account or merchant hint alongside plausible absent hints. | Recovery of the final name, amount, currency and correction on new speakers. Count invented entities and measure how long a correct partial stays stable. |
| Turn taking and duplex audio | Compare silence, lexical completion, and learned heads conditioned on incoming speech and assistant playback. A native duplex codec can expose separate user and assistant streams. Test acknowledgements, cross-talk, long pauses and genuine interruptions. | Premature cuts, missed interruptions, speech played after a cut, and human judgments of turn timing and naturalness. |
| Financial interpretation and early reasoning | Compare a parser, acoustic heads, a local language model with structured outputs, and a native speech model calling the same tools. Vary intermediate layer, a frozen head, fine-tuning or an adapter one at a time. Distill a stronger model's decisions only where the training label can be verified. | Exact arguments, valid corrections, safe abstentions, unnecessary reads and lead time before an endpoint. Wrong spoken figures and wrong writes are separate outcomes. |
| Background work and memory | Compare serial execution, speculative reads, coalesced queries and independent session workers. Associate every candidate and cached result with the session, task, request revision and ledger version. Inject a correction while two queries are in flight. | Time to useful information for **both** tasks, duplicate work, stale releases, and correct task-specific cancellation. |
| Speech synthesis and playback | Trace text normalization, codec generation, vocoder look-ahead and buffered output. Compare stock streaming, custom incremental decoding, cached states and a replaceable synthesis head. Exercise changes of category and cents halfway through playback. | The complete correct labeled figure in recorded output, intelligibility of money, listener preference and the last stale sample after interruption. |
| Deployment and training | Compare separate encoders with shared layers or joint training. Test LoRA, QLoRA, distillation, quantization and structured pruning against the same uncompressed model. Measure training memory and evaluate the exported inference graph on the device. | Per-task quality, peak memory and latency under contention. A cheaper system has to preserve the required quality across tasks. |

### From an interesting result to a system decision

1. Write the failure and the rival explanation before tuning. Pin the data split by contributor and scenario family, the model and decoder revisions, hardware, scorer, metric and a baseline. Preserve the ability to abstain. Isolate training, tuning and the final test. A holdout inspected for diagnosis becomes development material for its successor.
2. Trace shapes, timing, look-ahead and state ownership in code. Check what the model could actually hear at the decision time. Run one change at a time with matched inputs. Compare a simple baseline and controls for shortcuts such as duration, speaker or prompt wording. Keep counterexamples and failed runs.
3. Replay complete conversations against the same synthetic ledger, tool delays, audio and interventions. Measure median and tail time to the completed correct information alongside coverage, wrong releases, and resource use. Record frame handoff, device capture and acoustic playback separately. Review listening quality and real-speaker generalization with independently checked references.
4. Compare modular, native and hybrid systems under the same permissions and release rules. Record the particular competitor, date, settings, network and metering. State the population and uncertainty supported by the measurements. Promote, revise or retire the change based on this evidence. An efficient component can remain an experiment if the call outcome stalls.

### Keeping the research current

For each material research question, revisit primary papers, model cards, implementation changes, open PRs and techniques used outside voice. Record the dated source, which weights or code can actually run, the competing explanation and the cheapest experiment that would change a decision. Published benchmark numbers belong to the original setup. Track local reproductions and failures in the [research log](research/voice-duplex/LOG.md).

- A draft model and a verifier can reduce autoregressive work. For finance, test draft tool arguments from a prefix, validate the final arguments and ledger revision, and count stale spoken results and wasted queries. The speculative decoding paper's distribution guarantee applies to its sampling procedure. [Speculative decoding](https://arxiv.org/abs/2211.17192)
- Gradients from recognition and turn detection can point in conflicting directions. Start with separate frozen heads, measure conflict in shared layers, then compare ordinary joint training against projected gradients. Score money transcription as well as turn taking. [Gradient surgery for multi-task learning](https://arxiv.org/abs/2001.06782)
- Low-rank updates and frozen four-bit backbones give two ways to train an adapter on constrained hardware. Compare their downstream decisions to a frozen probe and full tuning. Verify the merged or quantized export actually preserves corrections on the laptop. [LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314)
- Moshi exposes a streaming codec and parallel dialogue streams for a native speech baseline. MOSS-Live describes foreground speech coordinated with background tool work. Test those ideas on the same interruption during two ledger reads, with an exact check on which amount gets spoken. [Moshi implementation](https://github.com/kyutai-labs/moshi) · [MOSS-Live architecture at the reviewed revision](https://github.com/OpenMOSS/MOSS-Live/tree/de618ada5845bb3b2018d4c74ce47d3445cda4b7#architecture)
