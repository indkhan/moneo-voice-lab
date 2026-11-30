# Moneo Voice Lab — Project Plan

## Goal

Build a standalone, backend-agnostic, full-duplex voice engine. A lightweight foreground engine holds the conversation by itself: it listens continuously, speaks naturally, takes turns and handles ordinary exchanges without a backend. When a request needs deeper reasoning, tools, investigation or outside information, the foreground delegates it to a more capable backend through a generic interface and keeps talking. This mirrors the separation of conversation and reasoning in OpenAI Realtime, but the engine must sit on top of any reasoning system.

Personal finance is the first demanding domain: exact amounts, corrections and approvals make wrong or stale speech easy to measure. MoneoChat is one possible backend. The engine must not depend on its implementation, and this lab does not modify it. Experiments use a simulated backend and synthetic ledgers behind the same interface.

The main research focus is **intelligent conversational control**: continuous listening, natural speaking, interruptions, speculative execution, sharding independent sessions, and editing, branching, cancelling, resuming and coordinating several background tasks. Stopping speech never stops reasoning by itself. Speech, tasks and delivery have separate lifecycles.

The competitive target is to outperform OpenAI Realtime and other voice assistants on these conversations. Compare them on identical spoken requests, fixture tools and interruptions. Measure exact arguments, wrong or stale amounts heard, time to the completed correct amount, and recovery after a correction. Report coverage, resource use and the model version alongside each comparison.

### The laptop is the baseline device

The engine has to run on ordinary hardware, starting with the owner's laptop: an Intel i5-12450HX (12 logical CPUs), an RTX 3050 with 6 GB, Windows 11. Every component in the default call must run there in real time, alongside the other components and with live audio. A larger model may serve as a comparator, an offline teacher for distillation, or a data generator. It enters the call only through the generic backend interface, never as a foreground requirement. When a candidate is too slow on the laptop, measure it on the laptop GPU first, then shrink it by distillation, pruning, quantization or a larger step size, and re-score it on the same probes.

## Architecture

| Layer | Responsibility | Must not |
|---|---|---|
| Audio front end | Capture, echo handling, voice isolation, playback with sample-accurate position | Decide meaning |
| Listening models | Streaming recognition, turn and backchannel detection, interruption detection, early intent heads, ideally from shared representations | Block on the backend |
| Foreground controller | Dialogue state, turn taking, chit-chat, acknowledgements, status talk, delegation decisions, speech planning and release checks | Hold financial truth or run tools itself |
| Session manager | One record per background task: identity, revision, branch, state, owner turn, result and delivery progress. Edit, branch, cancel, resume and prioritize tasks independently | Cancel a task because speech stopped |
| Backend adapter | A generic request/stream/cancel/revise protocol. Any reasoning system (a hosted model, a local model, MoneoChat, a simulator) implements it | Leak backend-specific types into the controller |
| Speech output | Incremental synthesis with interruptible, span-aware playback and spoken corrections | Speak a result whose revision is stale |

The interface contract lives in [experiments/expL-session-engine](research/voice-duplex/experiments/expL-session-engine/README.md). Each component stays replaceable: a model wins its slot on matched quality, then efficiency.

## Model philosophy

No model is preferred because we already integrated or customized it. Whisper, Whistle, Woof, Parakeet and every newer candidate compete on the same recordings and call replays. Inspect internals (encoder states, streaming caches, decoder steps, codec frames), reuse computation across heads, and customize, fine-tune, distill, quantize or replace a model wherever that helps. Quality comes first, followed by efficiency. Parakeet was faster than Whisper offline on our corpus (LOG 29); its streaming caches, intermediate states and room for custom heads are now a primary investigation, with accuracy and live performance verified before any choice.

## Desired behavior

- Listen continuously, even while speaking. Handle interruptions, pauses, corrections and acknowledgements naturally. Stop playback immediately when genuinely interrupted.
- Start reasoning and safe read-only work as soon as enough of a request is understood, without waiting for the user to finish speaking. Revise or discard speculation when the request changes.
- Handle ordinary conversation in the foreground and delegate only what needs a backend. Say what was delegated and keep talking.
- Run five or six independent background sessions concurrently. Track each task, deliver results when appropriate and in a sensible order even when they finish out of order, and support task-specific follow-ups, corrections, branches, status checks, pausing, resuming and cancellation. Interrupting speech must not cancel any task.
- Answer straightforward financial questions quickly using reliable tools and structured data. Ground monetary facts in verified results, and require explicit approval for financial changes.

## How to choose an architecture

Make quality the first comparison. Measure whether the caller got the requested amount, category, currency and period, whether a correction took effect, and whether unrelated work continued. Among designs that meet those needs, prefer the one with lower memory, compute, transfer of personal data and cost per completed request. Keep a record of the failure that would make us replace each working choice. Whistle's reusable audio states and Woof's incremental decoder illustrate how changing a model internally can open up a new experiment. Both remain replaceable.

| Part of the call | Competing experiments | Outcome that decides |
|---|---|---|
| Recognition and personalization | Inspect early, middle and final acoustic states. Compare a shared encoder and specialized heads with an independent recognizer, a streaming transducer and contextual decoding. Test a relevant account or merchant hint alongside plausible absent hints. | Recovery of the final name, amount, currency and correction on new speakers. Count invented entities and measure how long a correct partial stays stable. |
| Turn taking and duplex audio | Compare silence, lexical completion, and learned heads conditioned on incoming speech and assistant playback. A native duplex codec can expose separate user and assistant streams. Test acknowledgements, cross-talk, long pauses and genuine interruptions. Give interruption detectors the assistant's clean output as a second input channel. Score turn ends with a semantic "has the caller finished?" judge over streaming partials as well as acoustic heads (LOG 32, 34). | Premature cuts, missed interruptions, speech played after a cut, and human judgments of turn timing and naturalness. |
| Financial interpretation and early reasoning | Compare a parser, acoustic heads, a local language model with structured outputs, and a native speech model calling the same tools. Vary intermediate layer, a frozen head, fine-tuning or an adapter one at a time. Distill a stronger model's decisions only where the training label can be verified. | Exact arguments, valid corrections, safe abstentions, unnecessary reads and lead time before an endpoint. Wrong spoken figures and wrong writes are separate outcomes. |
| Background work and memory | Compare serial execution, speculative reads, coalesced queries and independent session workers. Associate every candidate and cached result with the session, task, request revision and ledger version. Inject a correction while two queries are in flight. | Time to useful information for **both** tasks, duplicate work, stale releases, and correct task-specific cancellation. |
| Speech synthesis and playback | Trace text normalization, codec generation, vocoder look-ahead and buffered output. Compare stock streaming, custom incremental decoding, cached states and a replaceable synthesis head. Exercise changes of category and cents halfway through playback. | The complete correct labeled figure in recorded output, intelligibility of money, listener preference and the last stale sample after interruption. |
| Deployment and training | Compare separate encoders with shared layers or joint training. Test LoRA, QLoRA, distillation, quantization and structured pruning against the same uncompressed model. Measure training memory and evaluate the exported inference graph on the device. Fine-tune small open controllers (around 100M parameters) on the 6 GB GPU. Treat models too large for the laptop as teachers or comparators only, and give them only synthetic or consented data. | Per-task quality, peak memory and latency under contention. A cheaper system has to preserve the required quality across tasks. |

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
- RightNow Duplex v0 (Apache-2.0, checked 2026-11-30) runs an 89M causal controller and a 38.7M distilled streaming encoder over two channels: the microphone and the assistant's clean output. On our synthetic overlap probes it never stopped on the assistant's own echo, even at -20 dB, where every other detector we tested did. It cannot tell when a turn has ended. It also talks through too few backchannels, and on CPU a streaming step is slower than real time. The authors' release ships the training code and a data recipe: LLM-written dialogues, Kokoro voices, and shared 80 ms timelines with noise, room, line and echo, held out by voice and by scenario. Generate finance timelines with that recipe and fine-tune the stop/backchannel head locally. Their best turn-end signal is a large speech model asked yes or no; test the text form on a local model. [Model card](https://huggingface.co/RightNowAI/duplex-v0) · [Local run](research/voice-duplex/experiments/expM-model-candidates/turn-taking/README.md)
- Qwen-Audio-3.1-Live (hosted, announced 2026-11-30) claims the same split we are building: interleaved user and assistant streams, barge-in correction, tool calls during speech and a pluggable backend agent. Add it to the whole-call comparison with GPT-Realtime-2.1 and Gemini Live. Test it on the interruption during two ledger reads and the mid-request correction. [Announcement](https://x.com/alibaba_qwen/status/2127335657353969688)
