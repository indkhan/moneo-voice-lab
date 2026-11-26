# Full-duplex agency: literature check (2026-11-26)

Why this exists: `plan.md` asks for concurrent reasoning tasks, early read-only work and grounded answers. LOG 5 and 7 recorded what was still open. Seven papers named by the owner, the Thinking Machines interaction-models post, and newer work found by search were checked against that. This file records what each one does, what Moneo can take from it, and how far its numbers can be trusted.

**Method.** Each arXiv source was read in its HTML full text, including the appendices where they matter (Duopra). Abstract pages were used for authors and dates. Thinking Machines was read from its own blog post; there is no paper. Search covered work up to 2026-11-26. **Not done:** no code was run, no number was reproduced, and the PDFs were not compared with the HTML. Every figure below is the authors' own.

## Verdict

1. **The architecture has converged.** A live conversational front end plus an asynchronous back end, with a task record between them, is now the standard design: Qwen-Audio-Agent, DuplexAgent, SALMONN-duo, Hu et al. (NVIDIA), Thinking Machines and GPT-Live all use it. Moneo's split (code fast path, chat model as fallback) is one instance of it, not a new idea.
2. **Starting a request fails more often than running it.** Duopra shows a front end that never sends a request caps success, whatever the back end. DuplexAgent shows that passing a prose description to the back end drops the typed arguments. Both support Moneo's typed card and draft. Both also say a handed-off turn should carry that structure, not only the transcript.
3. **Speculative tool execution on partial speech is now a crowded area.** Three October papers cover it: 2610.07641, RASSG and Heartbeat Thinking. Moneo's "start safe reads early" plan no longer has a novelty claim of its own. What is left is the safety rule (reads only; reuse only on an exact match with the final card) and measuring it on real speakers.
4. **The most actionable pieces are small:**
   - a versioned task ledger in which stopping speech is separate from cancelling a task, and finishing a task is separate from telling the user;
   - a cancel-before-commit gate for speculative work;
   - asking the turn detector again every 0.25 s while a silence lasts;
   - a coverage × conditional-accuracy scoreboard.

   None of them needs a 9B speech model.

## Sources the owner named

### Duopra: from full-duplex conversation to full-duplex agency (arXiv 2611.25773, SJTU and Tencent, 19 Nov 2026)

- **Mechanism.** A 9B full-duplex model (RV-Audio, thinker-talker) emits private JSON actions every 1 s. The back end is just one more tool, `query`, which takes a self-contained natural-language task. Training has three stages:
  - protocol SFT (12,800 sessions);
  - Dr. GRPO reinforcement learning with deadline-tiered rewards: full credit for acting within 3 units, less up to 8 units, a penalty for using a value the user corrected, a penalty for duplicate work, and −1 for a made-up result;
  - "projector-only repair", which retrains the 3.7M-weight thinker-to-talker projector so speech stays intelligible after the thinker changed.
- **Key finding.** Pass@1 on FDB v3 factors into Call (sessions where a domain tool ran) × Pass|call. RV-Audio + Harness hands off in only 11% of sessions. That is a ceiling no back end can lift: no back end can run a request that was never sent. With the same Qwen3-8B back end, Duopra raises Pass@1 from 4.7% to 44.7%. Almost all the gain comes from sessions the baseline never started. When domain tools are visible, Duopra almost never delegates.
- **Also measured.**
  - Restricting it to the back end gives more wrong arguments and a slower factual answer: 14.9 s against 10.4 s.
  - A stronger back end raises Pass|call but lowers Call.
  - Once calls happen, wrong arguments become the biggest failure class. One example: the letter O in an order ID became a zero.
  - Spontaneous backchannels disappear after training.
- **Limits.**
  - FDB v3 is 100 recordings, run with 3 seeds, judged by Qwen3.8-27B.
  - Training speech is synthetic from few voices, and 70% of the RL tasks are Chinese.
  - The authors' own streaming protocol scores RV-Audio at 4.7%, against a published 42% from offline runs with tools in the prompt. The protocol, not the model, can move a score nine-fold.
  - The published reference rows (GPT-Realtime 60%, Gemini Live 3.1 54%) come from other judges and setups.
  - Time to a factual answer is 10-15 s, so this is not a latency result.
  - Training ran on Kunlun P800 accelerators; it cannot be reproduced on a laptop.
- **For Moneo.**
  - Report the scoreboard as coverage (code took the turn) × accuracy given coverage, never as one number. Our "handled right / wrong / handed off" already has this shape.
  - Time-anchored deadlines and a "corrected value used" penalty are a ready-made scoring scheme for the learned extractor (package B).
  - The O-to-zero error supports the ROADMAP rule that amounts come from the recogniser's raw words.

### Qwen-Audio-Agent technical report (arXiv 2609.25195, Alibaba, 21 Sep 2026; Apache-2.0 code at github.com/QwenAudio/qwen-audio-agent)

- **Mechanism.** A Frontend Agent chooses a direct tool call or `spawn_thinking` delegation. An Orchestration Runtime keeps a task record (objective, status, progress, outputs, pending requests) that moves through queued, running, completed, failed or cancelled.
  - It returns a task ID immediately.
  - It keeps **speech interruption separate from task cancellation** and **execution completion separate from result delivery**. Results are held while the user speaks, and results arriving in one window are merged into one reply.
  - A request for user input or approval stays linked to its task. Customer service uses **preview-and-commit**: the tool prepares a change, the task pauses for the user's decision, then commits.
  - Memory has an order of precedence: the current request beats explicit preferences, which beat inferred ones. Revision checks stop late background updates from overwriting newer corrections.
- **Numbers.** An in-house cockpit benchmark has 134 cases and 41 tools. Mixed routing succeeds 91.0% of the time, against 72.4% for direct calls only and 80.6% for delegation only. Mean execution latency is 4.73 s, about 27% and 31% lower than those two.
- **Limits.**
  - The benchmark is in-house and unreleased, with no speech conditions described.
  - Latency is measured only on turns every configuration got right. The multi-step group is 6 turns, and reply generation and playback are excluded.
  - Mixed routing sent every short task to the front end and every multi-step task to the back end. That is close to a fixed rule, so the "adaptive" claim is untested.
  - DuplexAgent's run of this harness on VoiceChat scored FDB v3 Pass@1 5%, below the bare model's 16%, because delegating replaced calls the model would have made.
- **For Moneo.** This runtime contract is the part of `plan.md` that ROADMAP has no package for: concurrent tasks, follow-ups per task, status questions, cancellation, and interruption that does not cancel. The contract can be copied whole. Preview-and-commit is our `agent_proposals` tap-to-save, so that part is prior art, not ours.

### DuplexAgent-RSI: recursive harness improvement (arXiv 2610.11299, CUHK-Shenzhen and Amphion, 8 Oct 2026)

- **Mechanism.** The harness is six editable modules:
  - **Policy:** answer, delegate, or task control;
  - **Intake:** which operation, on which live task;
  - **Hold:** receipts and progress while work is pending;
  - **Worker:** which delegate, what context, what result contract;
  - **Deliver:** when to speak, and success versus failure;
  - **Memory.**

  A **task ledger** holds identity, version, status and delivery history. A late result is recorded but "cannot make an obsolete task current again". The evaluator checks six invariants. Two of them: only a current result may be delivered, at most once, and acceptance comes before completion.

  The improvement loop runs as follows:
  - a simulator builds timed conversations (19 request types × 22 interaction patterns, rendered with Qwen3-TTS plus noise);
  - a diagnoser assigns each failure to one module;
  - DeepSeek-v4-flash plans the next exam;
  - Codex (gpt-5.6-sol) edits only the declared module files;
  - a candidate is kept only if it wins more paired cases than it loses on development and does not lose on a hidden protection set.
- **Numbers.**
  - Collaboration score on VoiceChat: 54.6 for the initial harness, 57.4 with one-shot editing, 61.9 with sequential editing, 85.3 with RSI. Missed delegation falls from 30.3% to 1.3% and extra delegation rises from 3.9% to 6.6%.
  - Retained repairs:
    - Deliver: "speak only once the user is silent; report failure as failure";
    - Intake: resolve a late cancellation against live task state;
    - Memory: assemble the complete turn before delegating.
  - FDB v3 Pass@1 on Qwen-Realtime: 39 → 49.
- **Limits.**
  - The fixed core and protection sets come from the same simulator, with LLM-written content and TTS voices, that drove the edits. Gains on it are largely in-distribution.
  - FDB v3 arguments use exact-string matching, which differs from the other papers.
  - The baselines were run by these authors with their own adapters.
  - Model weights are unchanged, so perception and timing errors stay where they were.
- **For Moneo.**
  - The ledger semantics and the six invariants make a precise test specification for our call controller (`voice-call-controller.ts` already keeps one card or draft; it will need several versioned tasks).
  - "A failure is attributed to one module" is a good rule for LOG write-ups.
  - Running RSI itself waits on a simulator, so it is not worth building now.

### A frontend-backend architecture for tool calls in full-duplex speech models (arXiv 2609.19334, NVIDIA, Hu et al., v2 18 Sep 2026)

- **Mechanism.** A duplex speech-to-text front end (Parakeet encoder plus Nemotron-Nano-9B) is trained to emit `<tc_bos>`, a ~1 s filler ("Let me pull that up") and `<tc_eos>`. At `<tc_eos>` the streaming transcript goes to a LangGraph ReAct back end. The back end's natural-language answer is **prefilled** into the agent-text channel, and the front end is trained to **repeat it exactly** before TTS. The filler gives streaming recognition time to finish the transcript.
- **Numbers.**
  - Delegation-token recall is 92-97% on spoken BFCL, and 81.2% of irrelevant calls are rejected.
  - FDB v3 Pass@1 is 48% with a Qwen3-235B back end (GPT-realtime-mini 51%).
  - EVA-Bench median time to a non-filler answer is 2.8-3.1 s, against 0.72-0.8 s to the filler.
  - Tool-call training cost about 0.7 WER points and made pause handling worse (FDB v1 pause TOR 53 → 68%).
- **Limits.**
  - FDB v3 scores come from the agent's *text*, not its audio.
  - End-to-end latency was deliberately left out.
  - The 640 ms delay before the filler was hand-placed in the training data.
  - EVA-Bench user turns were synthesised with Chatterbox.
- **For Moneo.** Two separate numbers, first sound (filler) and time to the grounded answer, are exactly the split `gate-review.md` asks for. Prefill-and-repeat is the speech-model version of our "number spoken as written" rule. It confirms the rule but adds nothing new for us.

### Context Spanning (arXiv 2609.33443, Mindlogic, 27 Sep 2026; code released)

- **Mechanism.** In a Moshi/PersonaPlex-7B model, back-end text is injected as a span (`<sos>…<eos>`) and prefilled in one forward pass inside the 80 ms frame budget, with no autoregressive decoding of the span. During the span, agent audio is silent and user audio is replaced by a 440 Hz tone. All numbers are **verbalised with NeMo text normalisation**, because Moshi's digit and byte tokens drifted out of frame alignment on large numbers. The model speaks a lead-in that needs no facts, then the grounded body.
- **Numbers.** FDB v3 Pass@1 is 47% against MoshiRAG's 28%. FDB v3 turn latency is 5.83 s, the interruption rate 73.7% and the filler rate 96%. The authors call multi-turn conversation a weakness.
- **Limits.**
  - Training data is all TTS (2,100 h).
  - The QA results inject *pre-computed* GPT answers after a fixed 0.8 s.
  - The injected span takes one frame per token, so memory overhead is high.
- **For Moneo.** This only matters if a speech-native front end is ever tried. Two lessons carry over now: exact figures must reach the speaker as text, not as compressed latents, and the speaker should hear numbers in words. The lead-in-then-body pattern matches our "number last" ordering.

### Hiding tool latency in an on-device cascaded voice agent through speculative execution (arXiv 2610.07641, Qualcomm AI Research and KAIST, 6 Oct 2026)

- **Mechanism.** A rule-based predictor runs on partial recogniser output:
  - it runs after a minimum number of words, again every few words, or at a pause;
  - it splits the text into clauses at "and / but / then / also / while";
  - it maps each clause to one of 12 coarse topics and launches a read-only search;
  - results go into a cache and are **injected into the 3B LLM's prompt**;
  - if the LLM still calls a tool, the cache is checked first;
  - otherwise the normal path runs, so the worst case is bounded by the serial pipeline.

  A rule-based validator drops cached results that a self-correction made invalid.
- **Numbers.** The test device was a Galaxy S26 Ultra, with Llama-3.2-3B W4A16 on the NPU. Median time to first audio fell from 5.79 s to 4.60 s, and p99 from 19.8 s to 15.1 s. Tool F1 rose from 44.8% to 60.6%, which the authors put down to injected context helping the small LLM. Prefetch alone did not help (median 6.03 s); **injection is what gave the gain**. On 24 adversarial correction cases there were 21 wasted calls and a 12.3% false-read rate. An LLM predictor would route better offline (59.9 against 39.4 F1) but cannot finish in time on the device.
- **Limits.**
  - The test set is 146 hand-written English utterances with Gemini TTS.
  - The baseline is weak (F1 45%).
  - 4.6 s to first audio is still slow.
  - There are no confidence intervals.
  - Wasted calls cost only network traffic, because only search is speculative.
- **For Moneo.** This is the closest published match to our early-read plan, on comparable hardware. Two direct lessons:
  - Speculative results only pay off when the final step *consumes* them. For us that means the fast path answers from the prefetched rows, and a result is not merely cached for later.
  - A rule predictor is the right cost point on a laptop. We already have one (`editCard` on each partial).

### VoxTurn (arXiv 2610.21150, Yang Xiao, 15 Oct 2026; weights CC-BY-NC-4.0 at huggingface.co/AustinXiao/voxturn)

- **Mechanism.** A Qwen3-ASR-0.6B backbone with the encoder frozen and LoRA training (11.8M trained weights). The last 8 s of audio is encoded once. Five multiple-choice questions (end of turn; when the user resumes; four-way dialogue state; interruption or backchannel; not speech) are each scored from an option's hidden state. A block-isolating attention mask answers all five in one pass, exactly as if they were asked one at a time. Training uses **real conversational pauses** (SpokenWOZ phone calls, Seamless face-to-face, RAMC). Labels come from timing, and the decision time is drawn from anywhere inside the pause. In use, the model is **asked again every 0.25 s while a silence lasts**, with a timeout as fallback.
- **Numbers.**
  - eot-bench English: 11.5% false cut-offs at a 300 ms budget, against Smart Turn v3.2's 35.2%. The 14-language mean is 19.9%.
  - The time per decision is 8.3 ms on an **L40S GPU**.
  - Pipecat replay of 150 turns: 16.7% of turns cut off with VoxTurn, against 45.3% with Smart Turn v3. Asking only once instead of re-checking costs ~0.9 s.
  - Real pause data alone took English from 26.2% to 16.3%, which is more than the new backbone gave.
- **Limits.**
  - eot-bench picks each detector's best policy from a sweep, so the reported operating points are tuned on the test set.
  - The replay is 150 turns.
  - It has a single author.
  - CPU time is not reported.
  - The licence is non-commercial (the LOG 4 Woof problem again).
  - The weights are 0.8B against Smart Turn's 8 MB.
- **For Moneo.** This bears directly on the LOG 2 problem (all 4 mid-sentence pauses triggered early answers). Three cheap steps:
  1. Re-check Smart Turn every 0.25 s instead of once.
  2. Treat VoxTurn as a research comparator in package F, not something to ship.
  3. Reuse the label recipe (decision time drawn inside real pauses, labels from what happened next) when training our own Whistle-feature head (LOG 2 got 92.7% with 1.5K weights). Check SpokenWOZ's licence first.

### Thinking Machines: interaction models (blog post, 11 May 2026, doi 10.64434/tml.20260511; no paper)

- **Mechanism.** TML-Interaction-Small is a 276B mixture-of-experts model with 12B active weights, trained from scratch.
  - It works in **200 ms micro-turns** that interleave input and output.
  - There is no audio encoder: audio comes in as dMel through a light embedding, and speech is produced by a flow head.
  - It has no VAD or separate dialogue manager.
  - When it delegates, it sends the **whole conversation**, "not a standalone query". Back-end results stream back and are woven in "at a moment appropriate to what the user is currently doing".
  - Serving appends each 200 ms chunk to a persistent GPU sequence (upstreamed to SGLang).
- **Numbers (self-reported).** FD-bench v1 turn latency 0.40 s; FD-bench v1.5 average 77.8. FD-bench v3 Pass@1 is 68.0 *with the background agent on*, against 52-58 for GPT-realtime and Gemini Live in their table. Time-awareness and cue benchmarks are internal (TimeSpeak 64.7 against 4.3).
- **Limits.**
  - It is a research preview with no paper and no weights.
  - The new benchmarks are internal, and the results have not been replicated independently.
  - It needs datacentre GPUs and a reliable network; the post itself says the experience degrades on a poor connection.
- **For Moneo.** There is nothing to run. It is the strongest argument against hand-built harnesses (the "bitter lesson" framing). It sets a public FDB v3 point to compare against, and it reinforces one design rule: a delegated request should carry its context.

## Newer and adjacent work found

| Source | What it adds | Limits | For Moneo |
|---|---|---|---|
| **Joi-Bench-Task** (arXiv 2611.12118, Tencent, 9 Nov 2026) | A benchmark for *task coordination* in full-duplex agents. Status questions, priority change, withdrawing a task, adding a task, and pause-resume and question-resume during spoken results. Metrics: tool start latency, announcement latency, request-change success, result completion, information omission, resumption. Five commercial APIs: GPT Live 1.0 resumes 90% with 3.5% omission but **handles a withdrawn task only 40% of the time**; best completion under request changes is 55%. Grok and Gemini sometimes announce results that did not exist yet. | 60 scenarios, 20 cases per condition. The simulator is GLM-5.3 plus Qwen3-TTS with one voice. Claude Opus 5 judges and GPT 6 Astra reviews. GPT Live could not use the pausable clock. Fixed tool times (60/15/5/5/5 s). | The ready-made evaluation for `plan.md`'s parallel tasks. Withdrawal and omission are where GPT-Live is measurably weak and where a ledger does well. Use its metric definitions for our parallel-task tests. |
| **RASSG** (arXiv 2610.14659, Beihang, 10 Oct 2026; code released) | Launches a tool only when **three consecutive ASR arrivals give identical arguments**. A small GRU then predicts the risk that the argument will be superseded, and the call is **cancelled at the last chance before it becomes irreversible**. "Stale execution" means a superseded version passed its deadline, even if the final call was right. On ReCAST corrections: 3.15% stale, against 50% for 2-agreement and for eager speculative calling. Cancellation, not delayed launch, gives the gain. | Synthetic speech, fixed tool runtimes and costs, Whisper small.en prefixes every 960 ms. On FDB v3, stale rates stay at 57%, mostly from parser errors. | For reads, being stale costs compute only. The dangerous case is a stale *figure being spoken*. Use "K consecutive identical cards" as the launch gate in the speculative-read shadow test and sweep K = 1-4, as RASSG does. |
| **Heartbeat Thinking** (arXiv 2610.26233, Ant International, 19 Oct 2026) | A periodic Thinker on the partial transcript whose runs and dispatched tools are **not interrupted by new speech**. A shared record of completed work feeds later runs, so dependent calls can start. At the end of speech a Responder checks the prepared work against the full request and reuses what still applies. On FDB v3: tool coverage 34.7% → 50.7%, final-response latency 6.90 → 4.39 s. **4% of answers used outdated results despite correct call arguments.** Quality drops slightly on two of the three benchmarks. | Qwen3.6-35B as Thinker and DeepSeek as Responder (cloud scale). Latency was measured on FDB v3 only. | Call correctness and correct use of the result are separate failures. Our "reuse only when the final card matches the launched card" rule removes the 4% class by construction, so measure it explicitly. |
| **SALMONN-duo** (arXiv 2609.34247, Yu, Wang, … Chao Zhang, 28 Sep 2026) | A fast full-duplex front end that learns *when* to delegate, from training aware of its knowledge limits, plus cost-aware RL that trades task success against how often the back end is used. Tested on a customised τ-Voice. | Full text was only skimmed; numbers not checked. | The cost-aware routing objective could later tune the fast-path / chat-model threshold. It is not needed while the rules hand off safely. |
| Not read in full; cited by the papers above | Speculative Interaction Agents (arXiv 2605.13360: asynchronous I/O, editing or withdrawing unfinished calls, sensitive tools held until confirmation); SHANKS (ACL 2026, thinking while listening); Stream RAG (ICML 2026); DuplexSLA (arXiv 2605.20755); EVA-Bench; τ-Voice (arXiv 2603.13686); Audio2Tool (arXiv 2604.22821); eot-bench and TurnBench | - | Read SIA before any claim about "speculative calls with confirmation for writes"; it appears to cover it. |

## Mechanisms worth taking, ranked by value for cost

| # | Mechanism | From | Roadmap fit | First test |
|---|---|---|---|---|
| 1 | Scoreboard split into coverage × conditional accuracy, with wrong answers counted separately | Duopra | A | Recompute LOG 13-17 tables in this form; no new data needed |
| 2 | Versioned task ledger. Stopping speech ≠ cancelling; finished ≠ delivered; a late result never becomes current; deliver only in a silence window, at most once; failure is reported as failure | Qwen-Audio-Agent, DuplexAgent | **Missing package**: `plan.md` requires concurrent tasks, ROADMAP has none. Belongs before H | Pure-function controller tests from Joi-Bench-Task conditions (status, withdraw, add, priority, resume) on text turns |
| 3 | Speculative read gated on K identical consecutive cards, cancel or discard on change, reuse only on an exact final match, the fast path answers from the prefetched rows | 2610.07641, RASSG, Heartbeat | The shadow trial in `gate-review.md` | Replay real recordings with word timings; log launch card, final card, wasted reads and time to the *audible* correct figure |
| 4 | Hand-offs carry structure: the card or draft, the leftover words and the conversation, not just the transcript | DuplexAgent (Worker/Memory), Duopra (Backend costs arguments and 4 s), TML | Call route (`app/api/chat/route.ts`) | On handed-off real turns, compare model answers with and without the card in the brief |
| 5 | Ask the turn detector again every 0.25 s during silence; train on real pauses with timing labels | VoxTurn | A-turn-detection, F | Smart Turn with re-checks on the 4 paused cases and on the reading recording's pauses |
| 6 | Filler latency and time to the grounded figure reported separately; grounded text spoken as written | Hu et al., Context Spanning | I, H | Already the rule; add both columns to every latency table |
| 7 | Module-attributed failures and a repair loop with paired wins and losses and a hidden protection set | DuplexAgent-RSI | Later, after a simulator exists | Use the six invariants as test assertions now |

## Novelty challenges to the claim in LOG 7

The claim was: *a full-duplex cascade whose dialogue state is an executable typed query, re-evaluated on every recogniser increment including overlapped speech, with in-turn re-binding of data-grounded answers, on a laptop CPU.*

| Part of the claim | Status after this check |
|---|---|
| Re-evaluating on every recogniser increment and starting work early | **Taken.** 2610.07641 runs a rule predictor on partials on a phone; RASSG tracks argument versions on every ASR arrival; Heartbeat runs a periodic Thinker; SHANKS and Stream RAG came earlier. Only the deterministic typed executor with no LLM in the instant loop is still ours |
| Task state that survives turns, with cancellation and versioning | **Taken.** DuplexAgent's ledger, Qwen-Audio-Agent's runtime, SIA |
| Writes only after explicit approval | **Taken.** Qwen-Audio-Agent preview-and-commit; SIA holds sensitive tools until confirmation |
| Measuring how well corrections are handled | **Crowded.** FDB v3, ReCAST (RASSG), Joi-Bench-Task, Duopra's corrected-value penalty |
| On-device | **Narrowed.** 2610.07641 runs ASR, a 3B LLM and TTS on a phone, though at 4.6 s to first audio |
| Changing a data-grounded answer *while it is being spoken* | **Still open.** None of these systems does it. Joi-Bench-Task measures resuming after an interruption and what the user has already heard, which is the nearest thing, and PACE (LOG 2) covers playback-aligned history |

What can still be defended: **a laptop-CPU call that answers money questions from a typed card with no LLM in the instant path, scored on real speakers with wrong spoken figures counted separately, and that re-binds the answer mid-sentence when the card changes.** The contribution is now mostly a safety and evaluation result (zero wrong figures, measured per speaker) plus the re-binding. "First to start work early" or "first task ledger" can no longer be claimed. Credit 2610.07641, RASSG, Heartbeat, Qwen-Audio-Agent, DuplexAgent and Joi-Bench-Task in package I.

## Method lessons for our own measurements

- **The protocol dominates the score.** One model scored 42% offline and 4.7% streaming (Duopra on RV-Audio). Never put published numbers in one table with ours as a ranking. Run the comparison under our own protocol, or label it "reference point".
- **Report misses as well as speed.** Qwen-Audio-Agent's latency uses only turns every configuration got right. `gate-review.md` noted the same flaw in our replay, where misses dropped out of the median. Report latency over all turns, counting misses at the fallback time.
- **Synthetic speech and LLM judges are the norm and the weak point.** Every paper here relies on TTS users, an LLM judge, or both. Our real-recording scoreboard is the scarce asset; keep it the deciding test (ROADMAP rule 4).
- **Tuning on the test set.** eot-bench sweeps policies per detector, and DuplexAgent edits on its own simulator. Any threshold we sweep (K for speculation, the turn threshold) must be chosen on one speaker and reported on others.
- **First sound is not a useful answer.** Fillers arrive in 0.7-0.8 s while grounded answers take 2.8-15 s across these papers. Always report both.

## Sources

- Duopra: https://arxiv.org/abs/2611.25773
- Qwen-Audio-Agent: https://arxiv.org/abs/2609.25195 ; code https://github.com/QwenAudio/qwen-audio-agent
- DuplexAgent-RSI: https://arxiv.org/abs/2610.11299
- Hu et al., frontend-backend tool calls: https://arxiv.org/abs/2609.19334
- Context Spanning: https://arxiv.org/abs/2609.33443 ; code https://github.com/mindlogic-ai/ContextSpanning
- Speculative tool execution on device: https://arxiv.org/abs/2610.07641
- VoxTurn: https://arxiv.org/abs/2610.21150 ; weights https://huggingface.co/AustinXiao/voxturn
- Thinking Machines, Interaction Models: https://thinkingmachines.ai/blog/interaction-models/
- Joi-Bench-Task: https://arxiv.org/abs/2611.12118
- RASSG: https://arxiv.org/abs/2610.14659 ; code https://github.com/daijinhu/RASSG
- Heartbeat Thinking: https://arxiv.org/abs/2610.26233
- SALMONN-duo: https://arxiv.org/abs/2609.34247
- Cited, not read in full: Speculative Interaction Agents https://arxiv.org/abs/2605.13360 ; Stream RAG https://arxiv.org/abs/2510.02044 ; Full-Duplex-Bench v3 https://arxiv.org/abs/2604.04847
