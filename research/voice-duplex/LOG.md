# Self-hosted full-duplex voice for Moneo: research log

Goal: a modular, plug-and-play voice call pipeline that we own, English first, that beats OpenAI's GPT-Live for Moneo's use (fast first reaction, real full-duplex behaviour, exact money facts, no per-minute cost). Everything here was run on the dev laptop (i5-12450HX, 16 GB RAM, RTX 3050 6 GB, Windows 11) unless noted.

What is true now and what to do next is in `ROADMAP.md`; this file is the history, one numbered section per step. Scripts and results are in `experiments/`. Recordings of real people are never in the repo.

Status key: DONE = measured, PARTIAL = measured with known gaps, TODO = not yet run.

## 1. What exists (literature and products)

| System | Kind | What it shows | Why it is not our answer as is |
|---|---|---|---|
| OpenAI GPT-Live (`gpt-live-1`) | Closed speech-to-speech + delegation | About 0.8 s turn-taking latency (read off OpenAI's chart), delegates real work to a backend model | Paid per minute, cloud only, rephrases results, waits for end of turn before delegating |
| NVIDIA NemotronLabs VoiceChat (11B, Sept 2026) | Open full-duplex with tool calls | Best open full-duplex model; 448 ms smooth-turn latency | H100-class GPU, English, tool arguments right only 42%, no barge-in during tools, 2 min audio context |
| Moshi, PersonaPlex (7B) | Open full-duplex | 170-265 ms latency, good interruptions | Weak task quality (VoiceBench about 30), no tools |
| DuplexCascade (Interspeech 2026) | Cascade made full-duplex | Fine-tuning only a text LLM with control tokens (wait / respond / interrupted / backchannel) on 0.6 s micro-turns beats Moshi and PersonaPlex at turn-taking | Needs a 7B LLM in the loop every 0.6 s |
| Voice-Light (arXiv 2609.20995) | Cascade with speculative generation | Private speculative replies promoted after transcript checks: 667 ms vs 1,513 ms median | Two A10 GPUs, English, does not address tool side effects, learned turn head failed (12.5% recall) |
| LTS-VoiceAgent (EMNLP 2026) | "Think while listening" | Semantic trigger starts reasoning on prefixes | No tools, no numbers available to us |
| Talker-Reasoner, ConvFill, Ping-Ponder | Fast talker + slow reasoner | Filler speech hides reasoner latency | Talker is still an LLM |
| Full-Duplex-Bench v1/1.5/3 | Benchmarks | Pause handling, backchannels, interruptions, tool use under disfluency; self-correction is the most common failure everywhere | Use as our evaluation later |

Conclusion: nothing open beats GPT-Live out of the box on a laptop, and fine-tuning a 7-11B full-duplex model is out of reach. The open gap is a cascade of tiny parts that behaves full-duplex and starts the real work early.

## 2. Building blocks measured

### Speech to text: Cactus Whistle (16.9 MB, Apache-2.0) — DONE
- 3-5 s English sentences transcribed in 84-158 ms on CPU, 0 errors on plain questions.
- Streaming mode gives committed words plus a pending tail every 0.5 s chunk (pass 30-900 ms).
- German: 3 of 4 sentences perfect, one word wrong ("in bar" heard as "in Bahn").
- Weak spots: "net worth" heard as "network" (fixable with the `keywords` bias list), inconsistent number formatting ("3,400 and 80").
- `embed()` is not free: 94-162 ms per second of audio when measured while other jobs ran, and it slows a lot above 64 frames. Needs a clean re-measure.
- Alternative: Underdog Bark 3.0 (163 MB, English, 4.94% WER, non-commercial licence). Not tested.

### Text to speech — DONE
| Model | Size | Licence | First sound (CPU) | Speed | Numbers spoken right (30 money sentences) |
|---|---|---|---|---|---|
| Underdog Woof, stock | 40.6 MB | non-commercial, no training on it | 1.2-3.3 s (not streaming) | 1.2-4.7x real time | - |
| **Underdog Woof, our streaming wrapper** | 40.6 MB | same | **80-100 ms** (1-2 threads) | 2.3-3.1x | **26-28 of 30** by transcript; most "misses" are Whistle writing "3,400 and 80" for a correct reading |
| Kyutai Pocket TTS 100M | 219 MB | CC-BY 4.0 | 68-127 ms | 3.2x | 27 of 30 (one real error: 126 said as 226) |
| Kyutai Pocket TTS 18M | small | CC-BY 4.0 | 76-85 ms | 3.0x | **20 of 30** (312.40 said as 31.40, 126 as 26, 17,903 as 1,793) |

- Streaming Woof is exact: its decoder is causal, so chunked decoding gives the same samples as whole-sentence decoding (difference about 1e-7). Schedule 1,2,4,8 frames had no playback underruns.
- Important: numpy's default thread count made Woof 8x slower here (800 ms to first sound). Pin to 1-2 threads.
- Woof's retry of bad takes cannot work once audio is playing; a streaming guard is needed (TODO: read `expC-speech-synthesis` guard results).
- Woof is English only (a Japanese model exists). Pocket TTS covers German, French, Spanish, Italian, Portuguese, Dutch.

### Thinking model (Moneo chat) — DONE
ChatGPT-plan models through Moneo's own sign-in, time to first word for a one-sentence reply:
`gpt-6-luna` 1.45-2.3 s, `gpt-6.1-sol` 2.3-2.7 s, `gpt-reserve` 1.6-2.1 s, `gpt-5.6-luna` 1.5-2.3 s.
So no cloud model can be in the instant path. The instant path has to be local and tiny; the cloud model must be started early.

### Router ("what kind of utterance is this?") — DONE (dataset is synthetic)
700 spoken-style call utterances generated with GPT through the plan proxy (500 train, 200 test from separate personas), 7 routes: delegate-read, delegate-write, correction, meta, small talk, backchannel, incomplete.

| Router | Size | Accuracy | Money questions dropped | Wasted cloud calls | Median time |
|---|---|---|---|---|---|
| Hand-written rules | few KB | 86.5% (v2 88.5%) | 11% (v2 7%) | 3% | 0.02 ms |
| **TF-IDF + logistic regression** | 4.6 MB | 86% | **0 of 88** | **0 of 30** | **0.5 ms** |
| TF-IDF + linear SVM | 4.6 MB | 84.5% | 0 | 0 | 0.5 ms |
| Tiny hashed n-gram net | 0.5 MB | 75% | 1% | 33% | 0.1 ms |
| Needle 3 embeddings + LR | 36 MB | 79% | 1% | 7% | 95 ms |
| Needle 3 zero-shot tool call | 35 MB | 21% | 27% | 67% | 1.2 s |
| LFM2.5-350M prompted | 379 MB | 32% | 0 | 100% | 8.6 s |
| Gemma 3 270M prompted | 292 MB | 11.5% | 0 | 0 | 0.6 s |
| SmolLM2-360M prompted | 386 MB | 23% | 0 | 73% | 0.4 s |
| gpt-6-luna prompted (ceiling) | cloud | 97.5% | 0 | 0 | 1.8 s |

- Tiny generative models are bad zero-shot routers and slow. A classical classifier is 1,000x faster and far better.
- Caveat: 5-fold cross-validation on the train set gives TF-IDF only about 72%, so the test set is on the easy side. More training data or distilling gpt-6-luna labels is the obvious next step.
- The weak class is "incomplete" (F1 0.55 from text). That is a job for the audio turn detector, not the text router.
- Early decision: TF-IDF knows "this is a money request" a median of 3 words before the user finishes (85% of the time at least 1 word early). Topic is known a median of 4 words early by keyword rules, but the rules are only 59% right on topic.

### Turn detector — DONE (first pass)
Same 1,583 English test clips of the Smart Turn v3.2 data (heads trained on about 6,300 English train clips, Whistle encoder frozen):

| Detector | Trained weights | Accuracy | Cuts the user off | Misses the end | CPU time |
|---|---|---|---|---|---|
| Smart Turn v3.2 (8 MB ONNX, BSD-2) | 8M | **95.0%** | 6.4% | 3.6% | 20 ms + 6 ms features |
| Whistle frames, linear on mean + last + last-5 | 1,537 | 92.7% | 9.3% | 5.1% | under 1 ms on top of Whistle |
| Whistle frames, small GRU | 105K | 91.9% | 10.2% | 6.0% | under 1 ms on top of Whistle |

- Smart Turn wins by about 2 points, with a home advantage (it was trained on the full train split of this data). Use it for now.
- A 1.5K-weight probe at 92.7% shows Whistle's features already carry most of the turn signal. More data, an unfrozen top layer and finance-call audio are the way to close the gap; that is a laptop-sized fine-tune.
- Training of larger heads was stopped early to free the CPU; `expA-turn-detection\train_results.json` has the five finished heads.
- Not tested: telling a backchannel from the start of an interruption from audio alone.

### Small-talk talker — DONE (zero-shot)
30 small-talk lines, blind-judged by gpt-6-luna (1-5):

| Model | Size | Whole reply (CPU) | Naturalness | Fits what was said | Unsafe flags |
|---|---|---|---|---|---|
| gpt-6-luna (cloud) | - | 2,026 ms | 4.83 | 4.73 | 2 |
| Gemma 3 270M Q8 | 292 MB | **94 ms** | 3.23 | 2.77 | 1 |
| LFM2.5-350M Q4 | 229 MB | 176 ms | 3.03 | 2.53 | 3 |
| SmolLM2-360M Q8 | 386 MB | 236 ms | 2.77 | 2.17 | 5 |

- The tiny models are 10-20x faster than the cloud model but often parrot the user or say something odd ("luckycardwin", emojis). Not usable as is.
- This is the best fine-tuning target found: distil a few thousand gpt-6-luna small-talk replies into Gemma 270M or LFM2.5-350M with LoRA on the 6 GB GPU. Not run yet.

### End-to-end timing — DONE (simulated calls)
26 recorded utterances (10 money questions, 6 money statements, 6 small talk, 4 with a 0.7 s pause in the middle), played in real time into the full loop: Whistle, TF-IDF router, Smart Turn v3.2, streaming Woof, and gpt-6-luna on the ChatGPT plan as a stand-in thinking model without tools. "Classic" is the same parts with a 600 ms silence endpoint. Times are from the end of the user's speech; the speech-end marker sits a little late, so compare columns rather than reading absolutes.

| Median ms (90th percentile) | Ours | Classic | Classic + filler phrase |
|---|---|---|---|
| Money requests, first sound (17) | **509** (1,719) | 2,509 (3,048) | 778 (1,449) |
| Money requests, answer starts | 2,238 (3,322) | 2,509 (3,048) | 2,509 |
| Small talk, first sound (8) | 2,638 (4,046) | 2,498 (3,672) | 2,498 |

- First reaction beats GPT-Live's roughly 0.8 s claim at the median, not at the tail.
- Starting the thinking model at the first 160 ms pause only buys about 270 ms on the answer: the model's 1.7 s to a first sentence dominates. Bigger wins need read-only data fetched while the user is still talking (not measured: this run had no tools).
- The acknowledgement audio was ready before the user finished in 11 of 17 money requests.
- Small talk is no faster: it went to the cloud model and the turn check often fell back to the 1.2 s timer.
- Mid-sentence pauses: all 4 paused sentences triggered an early answer (5 early answers in total vs 4 for classic); in 2 of the 4 the final transcript lost half the sentence. Open problem.
- Whistle slows from about 110 ms to about 900 ms once the buffer passes roughly 5 s. Use its streaming mode or a sliding window.
- 6 early thinking-model calls were discarded; 1 call hung for 38 s (needs a timeout and retry).

### Barge-in, echo, backchannels — PARTIAL
72 simulated events (assistant talking; echo through a synthetic room at -10/0/+6 dB relative to the user; one third echo only, one third backchannel, one third real interruption). WebRTC echo canceller from the `livekit` package, Silero VAD, Whistle.

| Policy | False stops on echo | False stops on "mm-hm" | Missed interruptions | Median time to stop |
|---|---|---|---|---|
| a. VAD on raw mic (naive pipeline) | 24 of 24 | 24 of 24 | - | - |
| b. Echo canceller + VAD | 6 of 24 | 13 of 24 | 4 of 24 | 362 ms |
| c. Echo canceller + VAD + our self-speech text filter + backchannel rule | 2 of 24 | 2 of 24 | 6 of 24 | 1,074 ms |

- Echo canceller removed 26-32 dB of echo. Without it nothing works.
- The self-speech filter (ignore words that match what the TTS is saying right now) costs 71 ms per decision and cuts false stops from 40% to 8%, but in v1 it was slow and missed a quarter of interruptions.
- Words spoken over loud echo are transcribed badly (28-94% word errors even after echo cancelling).
- v2 added playback ducking (15 dB down after 150 ms of speech) and instant stop on cue words ("stop", "wait", "no"). It did not help: 6 of 24 interruptions still missed, median stop 1,170 ms, false stops 3 of 24 on echo and 2 of 24 on backchannels. Ducking did make the interruption easier to transcribe (word errors at -10 dB echo: 49% raw, 23% echo-cancelled, 14% with ducking; the same clips alone score 13%).
- By echo level (8 interruptions each, so small numbers): at -10 dB the filter policy missed 1, stopped in 551 ms and false-stopped 1 of 16; plain echo canceller + VAD missed 0, stopped in 297 ms but false-stopped 7 of 16. At 0 and +6 dB both get slow and miss 2-4 of 8.
- The slow part is the VAD noticing the user under the residual echo (duck after a median 350-570 ms), not the text filter (71-137 ms per decision).
- Related work to build on: PACE (arXiv 2608.07631) keeps the conversation history aligned with what was actually played; SoulX-Duplug (arXiv 2603.14877) is an open plug-in semantic VAD.
- Limits: synthetic voices (the small Pocket model mispronounces some lines), synthetic room, and the +6 dB case is harsher than a laptop with browser echo cancelling. Needs a real mic and speaker test.

## 3. Design direction: speculative reflex cascade

1. **Reflex layer (local, CPU, tiny models):** echo canceller, VAD, Whistle, turn head, classical router, phrase bank and streaming TTS. It decides within tens of ms: keep listening, backchannel, duck, stop, acknowledge, hand over.
2. **Speculation:** while the user is still talking, start read-only work (route, topic, prefetch, the cloud request itself on a stable prefix, the acknowledgement audio). Promote it only if the final transcript agrees; otherwise cancel and reuse what is still valid through a tool-result cache. Writes are never speculative: they stay cards the owner taps.
3. **Grounded speech:** amounts come from Moneo's result text and are spoken as written; a checker rejects any spoken number that is not in the result.
4. **Pluggable parts:** STT, TTS, turn head, router, talker and reasoner behind small interfaces (Whistle or Bark; Woof or Pocket; ChatGPT plan, Claude plan, API key or local).

## 4. Open items
- Barge-in is not solved: needs a faster "user is speaking over me" detector and a real microphone and speaker test.
- Mid-sentence pauses: early answers in all 4 test cases.
- Prefetching read-only data during speech, with a tool-result cache, measured against the real Moneo chat agent with tools.
- Fine-tune the small-talk talker (distil gpt-6-luna into Gemma 270M or LFM2.5-350M).
- More router training data (cross-validation is only about 72%).
- Pre-generated acknowledgement audio: only speculative synthesis was measured (ready in time 11 of 17); a phrase bank with no-repeat sampling is untested.
- Whistle sliding window for utterances over 5 s.
- No direct side-by-side with GPT-Live was run; its 0.8 s figure is OpenAI's own.
- Underdog's text models (Woof 2B/4B, Poodle 4B with DFlash speculative decoding, 2.2-4.2x faster on a GPU server) are 1.4 GB+ and MLX/vLLM oriented; not a fit for the CPU reflex layer, possible as an optional local reasoner.
- Licences: Woof and Bark are non-commercial and Woof forbids training on its audio. Fine for a personal open-source app with credit; a problem if Moneo is ever sold. Pocket TTS 100M and Whistle are permissive.

## 5. Second research round (2026-11-15): what is already taken, what is open

Checked each idea from section 3 against the literature. Most of them have close neighbours:

| Idea | Already published | Still open |
|---|---|---|
| Listen with knowledge of own speech | Textual Echo Cancellation (Google 2020, arXiv 2008.06006) uses the TTS text as echo reference; implicit AEC (Amazon, arXiv 2111.10639) feeds the reference into the classifier; Self-Listening (arXiv 2609.05592); PACE | Doing it in a sub-MB head on a 17 MB recogniser on CPU |
| Tiny turn/state head on recogniser features | Voice-Light adapter (183K weights, failed), SoulX-Duplug (0.6B LLM, GPU, user audio only), FSM tapes (arXiv 2609.03321) | Small and CPU, with the playback as input |
| Start work before the sentence ends | Personalized Predictive ASR (Amazon, Interspeech 2023, arXiv 2305.13794) predicts the full utterance and prefetches; Speculative Speech Recognition (arXiv 2407.04641); Endpoint Anticipation (arXiv 2606.13450, 505 ms saved, 28% extra compute); Voice-Light | Tools with read/write safety |
| Local fast path learned from a big model | Distil Labs banking voice assistant (0.35-0.6B tool-calling model distilled offline, about 40 ms); Agentic Plan Caching (NeurIPS 2025); AgenticCache (MLSys 2026, background validator); Google patent on distilling from observed query patterns | Learning online from the owner's own calls with background checking |
| Think between calls | Sleep-time Compute (arXiv 2504.13171); "Don't Wait to Reply" (arXiv 2607.03093) | Voice, personal data, validity tied to data version |
| Per-user turn-taking | Bandit endpointing (arXiv 2303.13407), speaker-embedding endpointing (SLT 2021) | On-device learning from the owner's interruptions |
| Check audio before it plays | Offline round-trip testing (AssemblyAI guide and others); a patent on checking synthesised speech before playback (found by the audit, section 7) | Not a new idea. Only the cheap form is ours: compare digit sequences on a small CPU recogniser |

The open gap that matters most:
- Full-Duplex-Bench v3: when the user changes their mind mid-sentence, even the best system (GPT-Realtime) fails over 40% of the time; cascades commit parameters before the correction arrives.
- "Continue, Adapt, or Yield" (arXiv 2609.13117): in real conversations people keep talking and fold in the listener's correction 68% of the time; PersonaPlex does so 35%. It is an evaluation paper only. No system was found that changes a data-grounded answer mid-sentence.
- Older academic lineage to credit: incremental dialogue systems with revisable units and self-repair (Skantze and Schlangen; Skantze and Hjalmarsson 2010), and "revise" operations on dialogue programs (SMCalFlow dataflow). Toy domains, turn-based or pre-LLM.

Direction chosen for the next phase (proposal, not built): **live-query duplex**. The call is treated as continuous editing of one typed finance query (metric, category, period, account, comparison) that deterministic Moneo code answers in milliseconds. Tiny local models turn each new word, including words spoken over the assistant, into an edit of that query; speech is a view of the query that can be re-bound mid-sentence. The big model works between calls and on misses.

## 6. (no section 6)

The log imported from Moneo has no section 6; the numbering is kept so older references to sections 7-17 stay valid.

## 7. Audit of the live-query plan (2026-11-15, one Fable agent, read the codebase)

Verdict: **right direction, wrong plan as written.** Build it as a typed fast path with the chat agent as fallback, not as a new query language.

What the audit corrected:

| Claim in section 5 | Audit finding |
|---|---|
| First incremental edit parsing from streaming speech | Not new: Zhou et al. ACL 2022 (prefix-to-program parsing), TERTiUS (arXiv 2307.04008), Disfl-QA |
| Typed query as dialogue state | Not new: SMCalFlow, Trummer's CiceroDB / voice OLAP, Evizeon (VAST 2017) |
| Speech as a view of data, re-bound mid-sentence | Not new as an idea: Buschmeier et al. SIGDIAL 2012 (incremental generation that adapts while speaking) |
| Live number guard: nothing found | Wrong. A patent covers checking synthesised speech before playback |
| We need a query language | Wrong. `investigationSchema` + `investigate()` + `/money/investigations?query=` already are one |

The claim that survives: **a full-duplex cascade whose dialogue state is an executable typed query, re-evaluated on every recogniser increment including overlapped speech, with in-turn re-binding of data-grounded answers, on a laptop CPU**, scored on FDB-v3 self-correction, EchoChain (arXiv 2604.16456) and Duplex Cue.

Risks named: the headline (edit while the assistant speaks) rests on the weakest measured part (ears: about 1 s to stop, 6/24 missed). Coverage is unmeasured (audit's guess: 45-60% of reads, 30-45% of all delegated requests).

Codebase constraints to respect: route handlers cannot upgrade WebSockets and the proxy buffers bodies (so a sidecar port or in-browser models); everything binds to 127.0.0.1; the desktop app ships no Python (ONNX or native runtimes only); the repo is MIT, so Pocket TTS ships and Woof is an optional download, never training audio; today's call speaks English and German, so GPT-Live stays selectable; record audio only against `moneo-qa`; `investigate()` caveats (one total per currency, null on missing FX, partial coverage) must be spoken; fast answers must be saved to the conversation; the in-memory snapshot is stale after a card is accepted or `sourceRevision` changes.

Four tests that can kill the idea early:

| Test | What | Pass bar | Needs |
|---|---|---|---|
| E1 coverage | Replay real past call requests through the fast path | answers 50%+ of reads and 35%+ of all; same answer as the agent 98%+ | the owner's own data, run by the owner |
| E2 ears | Real microphone, 3+ speakers, 40 corrections + 40 backchannels over playback | 90% of interruptions caught within 400 ms; slot words right 85%+; false stops 10% or less | `moneo-qa`, real devices |
| E3 preference | Clips: re-bind mid-sentence vs stop and restart | listeners prefer re-bind | about 12 listeners |
| E4 editor | Rule editor on streamed word sequences | final card exact 80%+ on self-corrections; wrong-number exposure 5% or less | done first, see section 8 |

## 8. First build slice and E4 (2026-11-15)

Code (in `lib/ai/`, pure functions, no I/O, 14 unit tests):

| File | Job |
|---|---|
| `voice-query.ts` | The question card (metric, categories, merchants, accounts, period, comparison, breakdown), spoken periods resolved to exact dates, and the card as input for the existing `investigate()` |
| `voice-query-editor.ts` | `editCard(base, words so far)`: re-run on every new word. Last mention wins, short follow-ups edit the previous card, full questions start a new one. Returns `leftover`: every word it could not explain. Non-empty leftover means "hand to the chat model" |
| `voice-say.ts` | Exact money in words (bigint, never rounds), the answer as ordered pieces with the number last, and `rebind()`: where speech resumes after the card changed |
| `voice-fast-answer.ts` | `fastAnswer()`: words -> card -> `investigate()` on rows in memory -> sentence, or null |

E4, editor accuracy. Test sets were written by a separate agent that never saw the rules (`experiments/expE-moneo-call-integration`): set 1 has 300 cases (script-assisted, repetitive phrasing), set 2 has 200 hand-written cases in 20 speaking styles. Each case is 1-3 turns with a gold card, or "must hand off".

| Run | Exact | Wrong answer | Handed off | Out-of-scope refused |
|---|---|---|---|---|
| Set 1 odd half, first try | 76% | 3% | 21% | 20/20 |
| Set 1 even half, first try after tuning on the odd half | 82% | 9% | 9% | 18/20 |
| **Set 2, first try after tuning on set 1 (the honest number)** | **88%** | **3%** | **10%** | **40/40** |
| Set 2 self-corrections only, first try | 70% | 3% | 28% | - |
| All sets after tuning on them | 99-100% | 0% | 0-1% | 80/80 |

Reading: rules reach the bar only after seeing the data, so the honest state is 88% exact, 3% wrong. The 80% self-correction bar was missed on the first try (70%). Wrong answers came from three causes, all now fixed and all worth keeping as rules: a follow-up after a handed-off turn, a question with no money verb about an account ("how much is in Revolut" is a balance), and words that are both a verb and a correction ("make that"). A new blind set is needed before quoting a final number, and the learned tagger (later step) has to beat 88/3.

Early cards: in 49-60% of partial transcripts the card is complete but not yet the final one ("how much did I spend" before "on groceries"). So nothing may be spoken the moment a card looks complete; the gate (pause detection) and number-last speech are required, not optional. True wrong-number exposure needs word timings from audio and is not measured yet.

Speed: one edit 0.1 ms. Whole fast path (edit + query + sentence) on a synthetic ledger: 2,000 rows 4 ms median / 9 ms p95; 20,000 rows 33 / 95 ms; 100,000 rows 176 / 505 ms. `investigate()` fingerprints every row it is given (sort + SHA-256), which cost 225 ms at 20,000 rows until the fast path pre-filtered rows by date.

Not covered yet, by design (all go to the chat model): balances, net worth, budgets, recurring, forecasts, averages, exclusions, amount conditions, single transactions, tags, synonyms ("food" for Groceries), every write.

## 9. Plan after the audit

See `plan.html` (rebuilt) for the diagrams. Order:

| Step | Build | Gate (loop until it passes) |
|---|---|---|
| 1 | Card, editor rules, speech, fast answer (done) | E4: 80%+ exact on a fresh blind set, 2% or less wrong, 100% of out-of-scope refused |
| 2 | Fast path inside today's GPT-Live call, text only: answered turns skip `/api/chat`, are saved to the conversation, and fall back on null | E1 coverage on the owner's history; same answer as the agent 98%+; p95 under 150 ms |
| 3 | More card kinds: balances, net worth, recurring, budget left | E1 again: coverage up, wrong answers still 2% or less |
| 4 | Real-microphone harness on `moneo-qa` and the ears (echo cancelling + a model that also hears the playback) | E2 |
| 5 | Local engine behind a setting: Whistle + turn head in, Pocket TTS / Woof out, same event names as today | First sound under 500 ms median; numbers spoken right 99%+ |
| 6 | Re-bindable speech and the number guard (digit sequence of what was synthesised vs the card) | E3; wrong number reaching the speaker under 1% |
| 7 | Learned editor: distil a small tagger from the rules plus chat-model labels; rules stay as the safety net | Beats rules on a fresh blind set |
| 8 | Scoring: GPT-Live measured on the same script, FDB-v3 self-correction, EchoChain, Duplex Cue; write-up | Better than GPT-Live on self-correction and wrong-number rate |

## 10. Step 2: fast path inside today's call (2026-11-15)

E1 on real history could not run. The owner said yes, but there is nothing to mine on this laptop: the desktop app's database is new (0 questions, 0 transactions, 12 default categories) and no older `moneo` database or volume exists. `coverage.mts` / `coverage_desktop.mts` are ready (read-only transaction, counts only) and ran clean on both the test backend and the desktop database. Coverage will instead collect from real calls: every turn code answers is saved with the tool name `voice_fast_answer`, so the same script can count them later.

Built:

| Where | Change |
|---|---|
| `lib/ai/voice-fast-path.ts` | `voiceFastPath()`: owned names + last card -> `editCard` -> `runInvestigation` (the same function as the chat tool `finance_investigate`) -> one sentence with digits. The card coming back from the browser is dropped unless every name on it is still the owner's |
| `app/api/chat/route.ts` | A call turn tries the fast path first, under the same data-scope checks as the tools (`accounts` + `transactions`). Null or any error: the model runs as before. Skipped while another request of the call is still running |
| `lib/ai/voice-call-controller.ts` | Keeps the card between turns; sends it only when nothing else is running; forgets it after a turn the model answered |
| `lib/ai/voice-call.ts` | The call brief may carry `card`; it is stripped from replayed history like the rest of the brief |

Checked through the real route on the test backend (`qa_server_3101.mjs` + `call_turns_qa.mjs`, dev server, empty workspace, placeholder AI key):

| Turn | Who answered | Time |
|---|---|---|
| "how much did I spend on groceries last month" | code | (first hit compiles) |
| "no wait, this month" | code, edited the card | 627 ms |
| "and compared to the month before?" | code | 484 ms |
| "how many transactions were there this year" | code, new card | 341 ms |
| "what is my net worth" | handed to the model (fails there by design: placeholder key) | - |
| "and last year?" right after | handed to the model, not answered from the stale card | - |

These are dev-server times including sign-in, the request claim and the save; the model path measured 1.5-2.7 s to first token alone in section 2. Not yet measured: a production build, a workspace with real rows, and a real call with GPT-Live speaking the result.

Open before this could merge to main: whether the fast path should sit behind a Labs setting (it replaces the model's wording with one fixed sentence on covered turns), and a link to the investigation page in the saved answer.

## 11. Sources
- GPT-Live: https://openai.com/index/introducing-gpt-live-1-in-the-api/ , https://community.openai.com/t/introducing-gpt-live-1-in-the-api/1396471
- NemotronLabs VoiceChat: https://arxiv.org/abs/2609.21967
- DuplexCascade: https://arxiv.org/abs/2603.09180
- Voice-Light: https://arxiv.org/abs/2609.20995
- LTS-VoiceAgent: https://aclanthology.org/2026.emnlp-main.1712/
- Full-Duplex-Bench v3: https://arxiv.org/abs/2604.04847 ; v1.5: https://arxiv.org/abs/2507.23159
- Speech-to-speech review: https://ai.ksopyla.com/posts/voice-to-voice-models-2026-review/
- Whistle: https://huggingface.co/Cactus-Compute/whistle , https://cactuscompute.com/blog/whistle
- Woof: https://huggingface.co/ConwayResearch/Underdog-Woof ; Underdog models: https://huggingface.co/ConwayResearch
- Pocket TTS: https://github.com/kyutai-labs/pocket-tts
- Smart Turn v3: https://huggingface.co/pipecat-ai/smart-turn-v3
- Needle: https://cactuscompute.com/blog/needle ; LFM2.5-350M: https://www.cactuscompute.com/blog/lfm2-5-350m
- Audit additions: Zhou et al. ACL 2022 (online semantic parsing for latency reduction); TERTiUS https://arxiv.org/abs/2307.04008 ; EchoChain https://arxiv.org/abs/2604.16456 ; Buschmeier, Baumann, Dosch, Kopp, Schlangen, SIGDIAL 2012; Trummer, CiceroDB; Evizeon (IEEE VAST 2017); Disfl-QA

## 12. Settings switch and a real-voice test setup (2026-11-16)

- "Quick answers in calls" switch in Settings, on by default (`voice_quick_answers`, migration `202611150001`). The migration was run on the test database inside a rolled-back transaction: default on, false and true save, a text value is refused.
- Voice test setup in `experiments/expE-moneo-call-integration`: `voice_test_seed.mts` adds a year of made-up spending (364 rows, marked "Voice test", `--remove` deletes them) to the test backend's owner workspace; `voice_test_server.mjs` runs this branch on port 3101 with a real OpenAI key; `voice_test_report.mts` lists each call turn, who answered and how long it took.
- Checked with text turns on the seeded workspace: "groceries last month" EUR 428.68, "no wait, this month" EUR 219.34, "and compared to the month before?" EUR 219.34, EUR 209.34 less than last month, "how many transactions this year" 306. Code turns took 0.8-0.9 s on the dev server once compiled.
- Blocked: the OpenAI API key on this laptop has no credits left, so GPT-Live cannot start a call and the chat model cannot answer the handed-off turns. A spoken test through GPT-Live needs credits. Recorded voice clips do not: they can go through the local recogniser (Whistle) and the editor.

## 13. First real recording from the owner (2026-11-16)

One 251 s phone recording with 18 spoken requests, said the way the owner really talks. Audio and transcripts stay outside the repo (`<home>/moneo-voice-tests/call1`); only the scripts are here (`experiments/expF-recording-evaluation`, `experiments/expE-moneo-call-integration/real_call.ts`). Split at pauses of 1 s with Silero VAD, transcribed with Whistle and, as a reference, Whisper large-v3-turbo (no human transcript exists, so "difference" below is against that reference, which favours Whisper-family models).

What the owner actually asks (18 requests):

| Kind | Count | Examples (paraphrased) |
|---|---|---|
| Add something | 8 (44%) | "I spent five euros at Rewe for groceries, add that", a subscription, a train ticket, cash in the wallet, a salary |
| Read a number | 5 (28%) | spending this month, last month, earnings from salary this year, groceries for the whole year |
| What-if, advice, other tools | 5 (28%) | change jobs, cancel one subscription for another, "is this above my median", check the broker |

Findings:

1. **Coverage on first contact was 0 of 18**, even with the reference transcript, against 99% on the generated test sets. Nothing was answered wrongly; every turn was handed to the chat model. The generated sets were too clean: real requests are long (mean 8 s, up to 18 s), start with a greeting or context, and use "can you check / find out / I wanted to ask".
2. **Every self-correction in the recording (4 of 4) was inside an "add" request**: the shop ("not Rewe, Lidl"), the amount twice ("not ten, twenty", then in a new turn "not even twenty, twenty-four"), and an estimate replaced by the real price. The question card cannot hold any of these. The thing people correct mid-sentence is the draft of a new record, not the query.
3. **A wrong answer the generated sets never produced**: after "earnings from salary this year", the whole question "can you check how my groceries are for the whole year" was treated as an edit of the previous card and became "income, Groceries". Fixed: a whole question without a money verb starts a new card. Also fixed: "this month and also last month" is two questions and goes to the chat model; "the whole year" is a period; "wanted, ask, check, find, exactly" are harmless words.
4. After these fixes code answers 4 of 18 with the reference transcript (3 of 18 with Whistle), 0 wrong. That is 4 of the 5 read requests; the fifth asks for three periods at once.
5. **Whistle on this voice**: 19% of words differ from the reference and only 75% of the key words survive (shop names, "euros", "add", "spend", "earn"). Examples: "Rewe" heard as "ravage", "euros" as "years", "add that" as "had that", "how much did I spend" as a person's name, "earn" as "own". Time is 18-20% of the clip length (1.3-3.5 s for 8-18 s clips, not streaming).

| Recogniser | Words that differ | Key words kept | Time vs audio |
|---|---|---|---|
| Whistle (17 MB) | 19% | 75% | 20% |
| Whisper tiny.en | 17% | 82% | 15% |
| Whisper base.en | 11% | 90% | 18% |
| Whisper small.en | 7% | 92% | 51% |
| Distil-Whisper small.en | 12% | 80% | 51% |

What this changes in the plan:

- Step 3 becomes **draft cards for adding things** (amount, shop, category, date, account), edited by speech the same way and shown as a card the owner taps. This is where the real corrections are, and it is 44% of requests. Balances and net worth move behind it.
- The recogniser has to be chosen on real recordings, not on synthetic speech. Whistle alone is not good enough for this voice today; options are a bigger small model (base.en is clearly better at the same speed), or adapting Whistle to the owner's voice and names.
- Real recordings are now the test set. Generated sets stay as a regression check only.

## 14. Decision after the real recording, and the "add" draft (2026-11-16)

Order chosen from the evidence in section 13:

1. **Draft cards for "add" requests** first: 44% of real requests and all real corrections.
2. **A learned extractor** next. Hand rules went from 0 to 4 of 18 only after seeing the recording; that will repeat with every new speaker and phrasing. A small tagger trained on generated speech in the style of real recordings does the finding; the rules stay as the check that decides whether code may answer.
3. **The recogniser** in parallel: Whisper base.en is the working choice for the local path; Whistle stays pluggable and is the candidate for adapting to the owner's voice once recordings with a known text exist.

Two safety levels follow from what a mistake costs: a spoken number that is wrong goes unnoticed, so a read is answered by code only when every word is explained; a draft is shown as a card the owner must tap, so an add needs a clear amount and a shop or category the owner already has.

Built: `lib/ai/voice-draft.ts` (`editDraft`, `draftProposal`), pure, 3 tests written from the owner's own sentences. The draft has the fields of the chat tool's transaction card (`transaction_propose`), so it can become that card. Last thing said wins, in the same turn or the next one.

On the real recording's 8 add turns (`real_adds.ts`):

| Request | Reference transcript | Whistle transcript |
|---|---|---|
| 5 euros, shop corrected to another shop, groceries | card, correct | card, correct (the misheard first shop did not matter: the corrected one was heard) |
| 100 euros at an online shop | card, correct | card, correct |
| small amount for laundry | chat model (no shop or category the owner has) | chat model |
| monthly subscription, amount corrected twice over two turns | chat model (recurring payment: another card type) | chat model |
| train ticket, estimate then real price | chat model (nothing names it) | chat model |
| cash in the wallet | chat model (a balance, not a purchase) | chat model |
| salary received | **wrong card**: the reference recogniser wrote the spoken amount as dollars and cents | chat model (amount heard as two numbers) |

So with reads and adds together, code handles 6 of 18 correctly with the reference transcript (plus 1 wrong card caused by how the recogniser wrote a number) and 5 of 18 with Whistle (0 wrong). The wrong card shows that amounts need the recogniser's raw words, not its formatted digits, and that the owner's currency should win over a symbol nobody said.

Not built yet: the route creating the card from a draft, recurring and balance drafts, free descriptions ("laundry", "train ticket"), which need the learned extractor.

## 15. "Add" drafts in the call (2026-11-16)

`voiceFastTurn()` now gives a call turn to code in two cases: a question it can answer, or something to add that it can draft. For a draft the route makes the same card as the chat tool `transaction_propose`; a correction first dismisses the card it corrects (`replaceCallTask`). Nothing is saved until the owner taps.

Through the real route on the test backend (dev server, made-up data, no AI call involved):

| Turn | Result | Time |
|---|---|---|
| "I spent 5 euros at Rewe for groceries, can you add that" | card: Spent EUR 5.00 · Rewe groceries | (first hit compiles) |
| "oh sorry it was not Rewe, it was Lidl" | first card dismissed; card: Spent EUR 5.00 · Lidl groceries | under 1 s |
| "no, it's not even 5, it's 7" | second card dismissed; card: Spent EUR 7.00 · Lidl groceries | 0.44 s |
| "how much did I spend on groceries this month" | EUR 219.34 | 0.31 s |

In the database afterwards: two cards `rejected`, one `proposed`.

## 16. Second and third real recordings (2026-11-16)

Two more phone recordings from the owner, kept outside the repo (`<home>/moneo-voice-tests/call2`, `call3`):

- **Reading script** (162 s, part 1 of `reading-script.md`): 30 known sentences. Split at 1 s pauses into 26 clips; four clips hold two sentences each, because the reader did not always pause.
- **Free talk** (180 s): 13 utterances, one of them filler. New kinds of request: lending money to a friend and finding that transfer, total and "liquid" money, income other than the job, cash spent or received (also in pounds), and a bill split 75/25.

**Recognisers against the true text** (first measurement with a human-known transcript; `expF-recording-evaluation/score_reading.py` compares the whole reading as one text, numbers as words):

| Recogniser | Word errors | Key words kept | Time vs audio (2 threads) |
|---|---|---|---|
| Whistle (17 MB) | 24.1% | 66% | 8% |
| Whisper tiny.en | 18.7% | 82% | 8% |
| Whisper base.en | 12.2% | 87% | 17% |
| Whisper small.en | 11.9% | 84% | 65% |
| Distil-Whisper small.en | 15.0% | 74% | 51% |
| Whisper large-v3-turbo (reference) | 7.5% | 88% | not measured (not a candidate) |

Even the reference hears "Lidl" as "little", "ChatGPT" as "TRGBT", "cancel" as "dance", "went" as "wind". On free talk (against the reference, so a lower bound) base.en and small.en differ by 21% and 18%, Whistle by 27%, with only 44% of key words kept. **base.en stays the working choice**: as good as small.en at a quarter of the time. Whistle is not usable on this voice without adaptation.

**Editors on the new recordings**, before the fixes below:

| | Reference transcript | Whistle |
|---|---|---|
| Reading: questions answered by code | 7 of 10, all correct | 2 |
| Reading: add cards | 6 of 10 (1 amount wrong) | 4 (1 amount wrong) |
| Reading: changing your mind (5, merged into 3 clips) | 0, handed off | 0 |
| Reading: chat-only (5) | 0, handed off | 0 |
| Free talk | 1 card, **wrong** | 0 |

Three wrong results, each a real failure mode the generated sets never had:

1. **Whistle: "Yesterday I spent nine years at Starbucks"**: the question editor took "yesterday" and then "nine years" as two periods, kept the last, and would have *spoken* spending at Starbucks on coffee for the last 108 months. Fixed: a second period without a correction ("no", "I mean", "not X, Y") or comparison leaves the turn to the chat model, and a statement "I spent / paid / got" with no question word is never a question.
2. **"Twelve euros fifty"** became a 12 € card (both recognisers). Fixed: a number under 100 right after the currency word is cents.
3. **Free talk: a 20 € bill split 75/25** became a 20 € card at Rewe; the owner's share was 15 € from the wallet. Fixed: any number left standing besides the amount (unless a correction replaced it), a counted thing ("for 2 people", "75 percent") or a share word sends the draft to the chat model.

Also fixed from section 14: a currency symbol nobody said ("$13.43" for "1,343 euros") no longer overrides the owner's currency.

After the fixes, all three recordings: **0 wrong answers, 0 wrong cards**. With the reference transcript code handles 4 questions + 2 cards (call 1), 7 + 6 (reading), 0 (free talk). Generated sets: 99 / 100 / 98% exact, 0 wrong (the period rule costs 1 to 2 points on corrections without a correction word, such as "the last six months, well, the last three months": safe hand-offs).

The owner said afterwards that the free-talk requests were made up on the spot, not things they need, so they do not change the order of work. They stay in the test set as hand-off checks: code must never answer them.

Not measured: the conversations and interruptions in the new script (no recording yet), speakers other than the owner, and streaming recognition.

The reading script now has four parts for other speakers: the 30 sentences, 21 multi-turn conversations, 8 interruptions read against a second person playing Moneo, and free talk with a one-line note per request.

## 17. Every current recogniser on the owner's voice (2026-11-18, in progress)

Market check on 2026-11-18 (web search, model cards): the new small recognisers since the last round are Moonshine v2 Streaming (Jan 2026, 34M/123M/245M, MIT), NVIDIA Nemotron Speech Streaming EN 0.6B and Nemotron 3.5 ASR Streaming 0.6B (multilingual), Parakeet Unified EN 0.6B (Apr 2026) and Parakeet Ultra, Qwen3-ASR 0.6B/1.7B (Jan 2026, Apache-2.0), IBM Granite Speech 5.0 470M TurboCTC (Oct 2026), Cohere Transcribe 2B (Mar 2026), Voxtral Mini 4B Realtime (Feb 2026), and Reson8 Rumble-2-Flash (0.5B, 45 languages, released 2026-11-18). Too large for a laptop and left out: Salesforce SOV-Transcribe-1 (26.6B, 2026-11-12, top open model on Artificial Analysis), Nemotron 3.5 Transcribe (30B), Granite Speech 5.0 2B was not packaged.

Method: one runtime for all of them, **transcribe.cpp 0.4.2** (ggml; 16 families; prebuilt Windows CPU/Vulkan library; GGUF files checked against each family's reference by its authors), Q8_0 weights, CPU, 4 threads (`expG-speech-recognition/bench_asr.py`). Each model with and without the owner's names as hints where the model takes them (only Whisper and Qwen3-ASR do in this runtime). Scores on the reading recording, against its true text: word errors (`expF-recording-evaluation/score_reading.py`) and, more important, **what code does with the transcript** against what it does with the true text (`expG-speech-recognition/score_outcomes.ts`, 17 of 26 clips go to code with the true text). Streaming is not a criterion: a batch model can be wrapped.

| Recogniser | Size | Word errors | Key words kept | Code right (of 17) | Wrong card | Handed off | Time vs audio (CPU, 4 thr) |
|---|---|---|---|---|---|---|---|
| Whisper large-v3-turbo + names (reference class) | 886 MB | 7.8% | 88% | 14 | 0 | 3 | see note |
| **Qwen3-ASR 0.6B + names** | 850 MB | **9.9%** | 82% | **12** | 0 | 5 | see note |
| Parakeet Unified EN 0.6B | 731 MB | 9.9% | 81% | 9 | 0 | 7 | 35% |
| Parakeet Ultra | 740 MB | 9.9% | 76% | 9 | 0 | 7 | 56% |
| Parakeet TDT 0.6B v3 (25 languages) | 740 MB | 10.2% | 81% | 10 | 0 | 6 | 29% |
| Qwen3-ASR 0.6B, no hints | 850 MB | 11.2% | 78% | 9 | 0 | 7 | see note |
| Canary 180M Flash | 218 MB | 11.6% | 79% | 10 | 0 | 6 | see note |
| Whisper small.en (faster-whisper, names prompt) | 0.5 GB | 11.9% | 84% | 11 | 0 | 6 | 65% (2 thr) |
| Whisper base.en (faster-whisper, names prompt; today's choice) | 145 MB | 12.2% | 87% | 11 | **1** | 4 | 17% (2 thr) |
| Parakeet TDT 0.6B v2 | 730 MB | 12.6% | 78% | 9 | 0 | 7 | 36% |
| Parakeet TDT-CTC 110M | 135 MB | 12.9% | 76% | 8 | 0 | 8 | 8% |
| Nemotron Speech Streaming EN 0.6B | 730 MB | 15.0% | 74% | 8 | 0 | 8 | 18% |
| Moonshine Streaming Medium | 296 MB | 15.0% | 78% | 7 | 0 | 9 | 19% |
| Granite Speech 5.0 470M TurboCTC | 506 MB | 16.0% | 63% | 9 | 0 | 7 | 13% |
| Moonshine Streaming Small | 199 MB | 16.3% | 74% | 8 | 0 | 8 | 15% |
| Nemotron 3.5 ASR Streaming 0.6B | 751 MB | 19.4% | 74% | 6 | 0 | 10 | 19% |
| Whistle (cactus, names as keywords) | 17 MB | 24.1% | 66% | 5 | 0 | 11 | 8% (2 thr) |
| Moonshine Streaming Tiny | 50 MB | 25.9% | 68% | 7 | 0 | 10 | 2% |

Findings so far:

1. **Hints matter more than model size.** Qwen3-ASR 0.6B goes from 11.2% to 9.9% word errors and from 9 to 12 right with the owner's names as a prompt; large-v3-turbo from 9.9% to 7.8% and 10 to 14. "Lidl", "Rewe", "Netto" and "ChatGPT" are where the misses are. A model that takes hints beats a bigger one that does not.
2. **No wrong spoken answer from any recogniser** after the fixes in this round; the only wrong card is Whisper base/tiny hearing "make that fifty" as "made that 15". The safety design holds; recognition only moves handled-right versus handed-off.
3. **Published scores do not carry over to this voice.** Moonshine Medium (6.65% on the leaderboard average) and Nemotron Streaming (7.4%) are at 15% here; Parakeet and Qwen3 keep closer to their published numbers. One accented speaker is not "other owners", so this must be rechecked with the friends' recordings.
4. Note on times: models that write text token by token (Whisper, Qwen3-ASR, Canary) are very slow in this runtime's Windows build (Whisper base.en 67% here against 17% in faster-whisper; large-v3-turbo 17x slower than real time), apparently because the host-side decoder runs without BLAS. Their times above are not the models' and are measured separately. Transducer and CTC models (Parakeet, Nemotron, Granite TurboCTC, Moonshine) are not affected.
5. Also found: "Where did my money go last month?" right after a restaurants comparison kept the restaurants filter (would have been a wrong spoken answer). Fixed: "where" and "which" start a new card.

Running: Canary 1B v2, Qwen3-ASR 1.7B, Granite Speech 4.1 2B, Cohere Transcribe 2B, Canary-Qwen 2.5B, Voxtral Mini 4B Realtime (on the laptop GPU through Vulkan, accuracy only), then Rumble-2-Flash (Transformers), fair CPU times for the finalists, and the finalists on the two free-talk recordings.

## 18. Early read replay and independent audit (2026-11-26)

Ran `python research/voice-duplex/experiments/spike-end-to-end/replay_read_gate.py` against the checked-in synthetic trace. Six combinations of score and persistence are recorded in the [independent audit](gate-review.md). A single prediction caught 14/14 reads and triggered on 3/12 other turns. Two predictions at 0.4 caught 11/14 and triggered on 0/12 others. Their 980 ms median lead excludes misses and measures position in the input audio. The trace omits arguments and contains no measured correct spoken figure. Preserve the endpoint-only baseline for the next trial.

## 19. Phonon streaming synthesis on Windows (2026-11-26)

Tested whether Phonon's CPU runtime can supply audio chunks fast enough to merit a financial speech comparison. PyPI showed a Windows x64 wheel for ptts 0.7.1. A preliminary metadata lookup for gradium/phonon-31m returned an authentication error. The runtime supplied its actual default identifier, gradium/phonon-31m-en at 92741c5b07d085ff840e26fea8ce43110b87852f, and loaded it successfully.

From the repository root run `uv run --python 3.11 --with ptts==0.7.1 research/voice-duplex/experiments/expC-speech-synthesis/bench_phonon.py`. On an i5-12450HX, model initialization including first-use setup took 12.195 s. Six sequential renders of the same fixed English grocery total each yielded 86,400 samples at 24 kHz.

| Render | First PCM (ms) | Generation time / audio duration |
|---|---:|---:|
| First | 2448.3 | 0.682 |
| Warm 1 | 62.3 | 0.192 |
| Warm 2 | 32.3 | 0.227 |
| Warm 3 | 93.4 | 0.260 |
| Warm 4 | 786.2 | 0.710 |
| Warm 5 | 58.8 | 0.272 |

Warm median was 62.3 ms. The 786.2 ms warm outlier remains unexplained. Host load was uncontrolled. This single-phrase probe did not verify playback, pronunciation of amounts, listener preference or interruption latency. A paired Woof trial would need the same workload, prewarm procedure and hardware conditions. [Phonon runtime](https://github.com/gradium-ai/xn-ptts)

## 20. Prior art affecting the experiment design (2026-11-26)

Voice-Light already shares an ASR encoder with a causal turn adapter, prepares speculative replies and tracks rendered audio. Its locked evaluation reported only 12.53% end-of-turn recall for an earlier learned checkpoint. Reusing an encoder and head alone is insufficient as a novelty claim. Compare against a timing baseline and report missed endpoints alongside premature cutoffs. LiveKit's multimodal detector also conditions on the assistant's last message, a relevant comparison for short acknowledgments over playback. [Voice-Light paper](https://arxiv.org/abs/2609.20995) · [LiveKit turn detector](https://docs.livekit.io/agents/logic/turns/turn-detector/)

The current research question is whether corrections can preserve *verified partial financial computations* across concurrent tasks while preventing superseded amounts from reaching playback. Experiments in progress cover synthetic event replay, executed SQLite queries and local audio loopback. Score each at its own observable boundary.

## 21. Independent architecture review and source check (2026-11-26)

Compared seven candidate architectures and specified nine falsifiable trials in the [architecture review](architecture-review.md). A learned listener that hears assistant playback is a candidate for the barge-in trial. Run it against the existing rules on identical interruptions and acknowledgments. The local 6 GB GPU comparison remains open.

Checked the previously provisional NemotronLabs VoiceChat argument score directly against FDB 3.0 Table 4. The authors report 82.5% tool-selection F1, 42.2% argument accuracy and 33.0% strict Pass@1. These are published results on disfluent tool requests. Measuring a spoken financial amount requires a separate playback evaluation. Section 6 also confirms that barge-in during tool execution was unavailable in that implementation. [Paper and table](https://arxiv.org/html/2609.21967v1#S5)

## 22. Scheduling and subtotal reuse (2026-11-26)

Reproduced the [concurrent-task scheduler replay](experiments/expH/README.md) with `python -B research/voice-duplex/experiments/expH/run.py --check`: all 21 focused tapes and 256 episodes under each of four service profiles matched the checked-in results. On two simulated workers the guarded policy saved 90.5 ms at the paired median against final-only dispatch and consumed 19.7% more worker time. Under rapid revisions it could consume nearly nine times the worker time with no latency gain. The release check blocked four injected races. A wrong final intent still led every policy to the wrong amount.

The [SQLite benchmark](experiments/expI-query-reuse/README.md) executed three policies on the same 60 held-out synthetic traces, repeated three times. All 540 final answers matched an independent cents oracle. Component reuse reduced median backend readiness from 7.42 ms (endpoint) and 3.07 ms (whole-query speculation) to 2.08 ms. Against whole-query speculation it saved 88 period reads but issued 510 SQL statements versus 314, used more CPU, and had a slower p95. On the local ledger, the absolute median benefit over whole-query speculation was under one millisecond. No speech was played in either experiment. The reports retain the individual policies, workload definitions, negative controls and regeneration commands.

## 23. Agency literature and scope correction (2026-11-26)

Reviewed seven requested papers and the Thinking Machines interaction-model report. The [literature notes](agency-literature.md) document each mechanism, evidence, limits and follow-up experiments. All paper scores in this entry are author-reported. No models were run for the review.

Joi-Bench-Task evaluates coordination during execution and spoken delivery. This corrects the earlier architecture review's claim about the absence of a benchmark. Added roadmap package J to track completed work through audible delivery. A candidate contribution is preserving exact financial results across revisions while measuring what listeners actually hear. Evidence for that claim still requires a matched audio evaluation.

## 24. Independent scheduling audit and scorer correction (2026-11-26)

The [audit](scheduling-audit.md) found that moving an otherwise valid release into user speech or past its superseding correction could earn full credit. The expH scorer now checks input events through release time independently of worker state. Both tampered deliveries are rejected by regression checks. Reran the complete expH check after the fix. All stored policy results reproduced without regenerating the baseline.

A second expI run verified all 540 delivered amounts. The typical within-pair improvement from subtotal reuse over whole-query speculation was 0.19 ms on both runs. CPU and p95 rankings reversed. Held-out traces are new parameter draws within the same 12 scripted families. The audit retained its failed cleanup attempt, rerun details and alternative probes.

## 25. First Windows duplex call with digital output timing (2026-11-26)

The [local call CLI](experiments/expJ-live-call/README.md) runs endpointed Whisper, read-only integer-cent fixture tools and SAPI over a duplex WASAPI stream. Six unit tests, software replay, hardware replay and a live device-open smoke run passed. The replay interrupted the groceries reply, completed the transport answer (€18.20), and refused a transfer. The first matching reply blocks appeared in digital loopback 826, 809 and 806 ms after the corresponding final voiced input blocks. These measure reply onset. The completed amount needs a separate timestamp and semantic check.

On the hardware callback the cut came 42 ms after the first voiced interruption block. The last matching old audio appeared in loopback 146 ms after the cut. Microphone correlation never reached the 0.5 threshold, leaving acoustic stop latency unknown. Input was synthetic, the app has no echo canceller, and real-speaker task accuracy remains to be measured. The experiment README preserves run commands, model revision, device details, timing definitions and the failed acoustic measurement.

## 26. Time to the completed amount (2026-11-26)

The [amount audit](experiments/expJ-live-call/README.md#time-to-the-completed-amount) decodes rendered PCM and WASAPI loopback offline with `small.en` and scores the spoken totals in integer cents. Eight unit tests and four replays (software and hardware, cut at 500 and 4,980 ms) passed with no failures. Both streams recognized €18.20 and €52.40 correctly. The complete transport amount reached loopback 5,687–5,775 ms after the caller's final input block; the reply began about 0.8 s after it. Loopback trailed rendered PCM by about 150 ms. The 4.7 s gap between onset and answer comes from the sentence preamble at SAPI's speaking rate. The next experiment should put the figure first in each reply and measure time to the amount again. Inputs remain synthetic, and acoustic timing is still unmeasured.

## 27. Figure-first phrasing and stale unlabeled amounts (2026-11-26)

`--phrasing figure-first` ("52 euros and 40 cents. That is your sample groceries spending in November.") cut the time to the completed amount from about 5.5 s to 2.6 s in software, and from 5.7 s to 2.7–2.8 s in loopback. The label still ends near 6.1 s. Each interruption after the figure but before the label (2.5, 3.0, 3.5 and 4.98 s) left the full stale `€52.40` unlabeled in both streams. Context-first phrasing cannot produce that case. Hardware tail matching failed at 2.5 s, where the cut landed in silence, and at 3.0 and 3.5 s, where it landed on a fricative (best correlation 0.726 at the expected 153 ms lag). It passed at 4.98 s (0.86). The decoder also dropped the leading "18" of an isolated clip until the audit padded the clip with 120 ms of silence. Details are in the [expJ README](experiments/expJ-live-call/README.md#figure-first-phrasing-2026-11-26). Next: a short label before the figure, such as "Groceries: 52 euros and 40 cents", to keep most of the gain without unlabeled stale figures.

## 28. Label-first phrasing, truncated stale figures and a refuted resampler hypothesis (2026-11-26)

`--phrasing label-first` ("Groceries in November: 52 euros and 40 cents.") delivered the completed, labeled amount to loopback in 4.35–4.44 s. Context-first took 5.6–5.8 s and unlabeled figure-first 2.7–2.8 s. A cut inside the figure left the labeled but wrong "…52 euros" in both streams. Each phrasing has a window of about 1.9 s per grocery reply where a cut truncates the figure, so phrasing alone cannot prevent a stale wrong number. Number-span-aware cutting or a spoken correction are the next candidates. A hypothesis that linear/box resampling caused the low loopback correlations was tested with a stateful 241-tap FIR, flat to 7 kHz. It was refuted: correlation fell by about 0.05 and the same cases failed. The default remains linear and FIR is opt-in. Details are in the [expJ README](experiments/expJ-live-call/README.md#label-first-phrasing-2026-11-26).

## 29. Four contributors, three recognition conditions and a private review set (2026-11-29)

Prepared 34m43s of new human recordings and retained every original. The 269 clip boundaries are sample offsets into full-length WAVs. Two contributors were assigned to train, one to development and one to held-out test before recognition. Material type and transcript come from listening. This matters when a contributor reads only part of the script, combines several turns or records another person. The local listening interface supports clip context, draft and verified references, and a separate export for each split. [Corpus guide](experiments/expF-recording-evaluation/README.md)

On the 183 train and development clips, finance-name hints changed 65 Whisper hypotheses. Sixteen changes affected written number or currency tokens, which can reflect formatting or a different figure. Unprompted Parakeet and plain Whisper differed on 105 clips. Two unprompted recognizers agreed on 53 possible script turns using the conservative matcher. Real-speaker accuracy awaits independent references. The 86 held-out clips remain available for a frozen evaluation. [Paired results](experiments/expF-recording-evaluation/paired-asr.md)

The portability PR supplied the starting Git exclusions. We added the entire private corpus directory so arbitrary filenames and derived references stay local. The agent-engineering PR's V1 and V4 proposals motivated the contributor holdout, paired hint comparison and inspection of unwanted vocabulary changes. Its five-speaker, 150-labeled-request target is still open. [PR 1](https://github.com/indkhan/moneo-voice-lab/pull/1) · [PR 2](https://github.com/indkhan/moneo-voice-lab/pull/2)

A single-session repeat bypassed every ASR cache entry and reproduced all 549 transcript strings. Parakeet decoded the 1,076.3 s of clip audio in 98.5 s. Whisper took 147.5 s plain and 148.9 s with hints. These are offline CPU decoder times. [Configuration and both timing runs](experiments/expF-recording-evaluation/paired-asr.md)

## 30. Where the current local assistant fails (2026-11-29)

The same 600 ms pause could occur within a request or between two requests. On four stock-speech examples of each at that gap, both energy gating and Silero cut all four unfinished requests at the 360 ms silence setting. At 850 ms both merged all four distinct request pairs. The test used two voices reading authored fragments and inserted known silence. This result argues for testing information in the words before choosing a longer fixed timeout. [Boundary experiment](experiments/expF-recording-evaluation/boundaries/README.md)

On 18 fictional finance cases, direct Qwen3 4B produced the exact action on all 11 supported written requests but proposed actions for six of seven cases that required abstention. Across both spoken renditions it made 16 wrong proposals in 36 trials. An extra eligibility decision reduced that to two, while exact supported operations fell from 16/22 to 7/22. This follow-up used the same cases after inspecting the first run. Keep both strategies as baselines and test changes on unseen correction families. Publishing this gate as the default would sacrifice much of the assistant's ability to handle a valid correction. [Synthetic cases, both local model sizes and paired outcomes](experiments/expF-recording-evaluation/synthetic-slots/README.md)

### Comparing the whole call

The first Realtime adapter regenerates the stock utterances and shares the exact-argument scorer. Its offline run reproduced both WAV-set hashes. It supplies the endpoint and requests a typed function proposal. An authenticated run is needed for a GPT-Realtime-2.1 score. A Gemini Live comparison can use the same synthetic input and prediction format. Both hosted scores are open. [Local comparator](experiments/expF-recording-evaluation/realtime-comparison/README.md) · [OpenAI model](https://developers.openai.com/api/docs/models/gpt-realtime-2.1) · [Gemini Live](https://aistudio.google.com/docs/live-api)

For the duplex trial, give each system identical synthetic PCM, tool schemas, ledger, tool delays and playback device. Replay corrections mid-request, during a tool call and after the reply starts. Measure exact completed requests, wrong or stale amounts actually heard, unnecessary interruptions, and median and p95 time from the last voiced input to the **complete correct labeled figure**. Count misses separately so a system cannot improve latency by declining hard requests. Retain the PCM, model ID, network conditions, usage and cost for each run. Use paired scenarios and held-back scenario families before claiming a win. The existing expJ loopback audit supplies a local playback measurement. Joi-Bench-Task provides a published design for timed interventions during execution and delivery. [Playback audit](experiments/expJ-live-call/README.md) · [Joi-Bench-Task](https://arxiv.org/abs/2611.12118)

### Local model research to test against these failures

| Candidate | What the authors provide | Next matched experiment |
|---|---|---|
| Parakeet Unified EN 0.6B | A transducer trained for both offline and buffered streaming decoding | The local run used the offline export. Stream the same phrases in arrival order and time the first stable correct amount after each correction. [NVIDIA model card](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) |
| Rumble-2-Flash | Local Transformers inference with controls for digit formatting, fillers and repeated words | Toggle filler retention on the same correction clips. Score the final amount and currency, and count lost correction cues. The published November leaderboard run used an H200. [Reson8 model card](https://huggingface.co/Reson8/Rumble-2-Flash) |
| Turn-aware Qwen3-ASR adapter | A research recipe for learning when to end a turn using only input available at decision time | Freeze the adapter, replay identical 600 ms gaps and measure premature cuts, missed boundaries and decision time. For names, include distractor hints absent from the audio. [Causal supervision paper](https://arxiv.org/abs/2609.04225) |
| MiniCPM5-2B | An on-device language model with a documented tool-call format | Give it the same abstention contract as Qwen3. Count every rejected valid correction and every accepted ambiguous amount before comparing model sizes. [OpenBMB model card](https://huggingface.co/openbmb/MiniCPM5-2B) |
| Phonon 31M | A small streaming English synthesizer with a local runtime | Compare against expJ's stock voice on the same cents ledger. Interrupt inside the amount, decode captured output and time when both the label and correct cents are audible. LOG 19 measured first PCM and render speed. [Gradium model card](https://huggingface.co/gradium/phonon-31m-en) |

The next real-data pass can label the 16 financial-token disagreements for diagnosis and a separately selected, representative development sample for accuracy. Review matched script passages against the actual audio. Use verified train clips for adaptation, fix the decoder and prompt on development, then run once on held-out contributors and unseen scenario families. Synthetic cases can exercise rare amount and currency reversals without exposing contributor recordings to hosted systems.

## 31. Backend-agnostic foreground engine and 23 control policies (2026-11-29)

Built [expL](experiments/expL-session-engine/README.md): a generic backend protocol, a session manager with independent speech, task and delivery lifecycles, a simulated backend with out-of-order, duplicate, failed and post-cancel results, and an independent scorer of heard figures. This is a synthetic event replay with labelled listening events and timed text speech. On 500 held-out generated calls, cancelling work on barge-in lost 66% of tasks and dropping cut figures lost 58%. Removing the revision fence let callers hear 57 stale or wrong figures; every fenced policy heard none. With a fast backend, acknowledgement airtime dominated time to the answer (median 24.2 s with per-task acks, 11.5 s with "On it."), and serial and concurrent dispatch tied. With a 10× slower backend, concurrency halved p95 (137 → 67 s), and local small talk replied in 0.7 s versus 9.2 s when delegated. Speculative dispatch cost 11% more attempts for no measurable gain here. The listening layer, speech timing and caller patience are constructed. Next: replace labelled events with recognizer and detector output on recordings, and put a real reasoning backend behind the protocol.

## 32. Turn-end and backchannel detectors on synthetic timelines (2026-11-29)

Ran SAVA, Smart Turn v3.2, a lexical completeness rule and combinations on the expF boundary timelines, plus a second fixture where each case is synthesized once and cut at an SSML bookmark (continuous prosody). [Results](experiments/expM-model-candidates/turn-taking/README.md). SAVA flipped completely between fixtures: it cut 12/12 unfinished requests when fragments carried sentence-final prosody and 0/12 with continuous prosody, with no missed boundaries and a 159–165 ms decision. Energy 160 ms AND SAVA ≥0.7 decided in 79–86 ms. This suggests SAVA reads prosody, not meaning; human hesitations decide it. Smart Turn did not discriminate on either fixture and took 118 ms per evaluation here. The lexical rule was safe but slow (0.9 s per prefix) and was written after reading the fixture. SAVA cost 17 ms CPU per 40 ms frame single-threaded, not the card's 3.8 ms (M3). The Pipecat backchannel detector caught 32/48 synthetic floor-takes at threshold 0.7 and talked through 36/48 backchannels, but "mm-hmm" stopped playback 12/12. With echo leaked at −40 dB or louder it fired before the user spoke, as did naive Silero. Its `bot_state` encoding is inferred from the card. Synthetic SAPI probes only; no independent check yet. Next: SAVA on human recordings, and echo-cancelled device captures for barge-in.

## 33. Streaming recognizers in arrival order on private dev speech (2026-11-29)

Replayed 60 train and dev clips (295 s, every third clip up to 20 s) in 160 ms pieces on a virtual clock that adds measured compute, four CPU threads. [Results](experiments/expM-model-candidates/streaming-asr/README.md). References are two machine transcripts (offline Parakeet Unified and Whisper large-v3-turbo, 7.3% apart). Scores use the 44 clips where they agree within 10%, so this is a proxy and favors Parakeet. Cache-aware Nemotron 3.5 Streaming ran at RTF 0.16. Its final arrived 0.17 s after speech ended, it revised 4% of words, and numbers settled at a median of 0.70 s (p90 1.21 s), with 3.7% proxy WER. Buffered Parakeet Unified reached 3.3–3.7% at RTF 0.44–0.82, with slower or less reliable finals. At 160 ms chunks it fell behind real time (RTF 2.2–2.5). The incumbent, Whisper base prefix re-decoding, had RTF 0.83–1.13, revised 27–35% of words and scored 6.4%. The original counter found zero early-versus-final conflicts on anchored number/currency positions for Nemotron, Parakeet Unified and Whisper, 9% for sherpa prefix re-decoding and 13-16% for Moonshine. The [subsequent scorer audit](experiments/expM-model-candidates/streaming-asr/README.md) found that wrong finals and insertions can escape this denominator. Nemotron spells numbers as words, and only 25 clips contain numbers. Load from a concurrent job varied RTF by up to 30%. Earlybird was not run. Next: human references for the 16 financial-token disagreements, Nemotron 3.5 behind the expJ call, and an offline Parakeet/Redux verify pass at the endpoint (DEVL).

## 34. Qwen-Audio-3.1-Live, RightNow Duplex and a local run of the RightNow controller (2026-11-30)

**Sources.** Qwen-Audio-3.1-Live was announced on 2026-11-30 ([post](https://x.com/alibaba_qwen/status/2127335657353969688)). It is a hosted full-duplex model:
- user and assistant audio interleaved on one timeline
- barge-ins and false stops revised as audio arrives
- tool calls that continue during speech
- a "task harness" for a custom backend agent

The post gives no weights, sizes, latency or benchmarks, and the linked model page returned 404. The design matches our foreground/backend split. It is therefore a whole-call comparator, not a component.

RightNow Duplex v0 ([post](https://x.com/runinfrai/status/2127345101328523568), [card](https://huggingface.co/RightNowAI/duplex-v0), revision `55940281`, Apache-2.0) wraps Step-Audio R1.1 (33.5B, Apache-2.0) unchanged. It adds two models it trained, a 38.7M streaming encoder and an 89M turn controller, and ships the code that trains them and generates its synthetic data. Author-reported figures:
- 96/100 Big Bench Audio answers correct as text, 86/100 when the audio is transcribed
- first audio after a median 1.0 s, the full answer after a median 9.2 s

Its turn ending asks the 33B model "has the caller finished?" at 240 ms of silence. That gave 98/100 clean turns, against 96 for a fixed 640 ms silence. Their own controller managed 44, so they use it only for backchannel against interruption. They tried reasoning while the caller is still speaking and switched it off: 50/64 correct against 95/100. The model trusted conclusions drawn from unfinished questions.

**Local run.** The controller ran on the LOG 32 probes ([Part 3](experiments/expM-model-candidates/turn-taking/README.md)). This was a synthetic SAPI timed replay on CPU, with thresholds swept on the evaluation set.
- **Turn end:** it failed on both fixtures, consistent with the authors. On expF it had 1/12 premature cuts and 6/12 missed boundaries; on the continuous-prosody fixture, 8–9/12 premature cuts. Its prosody dependence is the reverse of SAVA's.
- **Echo:** in overlap, it was the only detector that never fired on the assistant's own echo. It stopped 0 times before the user spoke at -20, -30 and -40 dB. Energy, Silero and Pipecat stopped before the user in 48/48 runs at -20 dB. It reads the clean output channel.
- **With no echo:** it caught 46/48 floor-takes (median 160 ms) but talked through only 13/48 backchannels. Pipecat at 0.7 caught 32/48 and talked through 36/48.
- **Cost:** a streaming step took 40–52 ms wall time per 80 ms frame on 4 CPU threads, and 24 ms on the RTX 3050 using 0.6 GB. It runs in real time on both. An earlier draft said 125 ms, which was CPU time summed across threads.

**Can we train on their work?** The backbone cannot run locally: Step-Audio R1.1 at 33.5B needs about 17 GB even at 4 bits, against our 6 GB GPU. Fine-tuning it with QLoRA would need a rented 48 GB-class GPU. It would also send speech to that machine, so only synthetic or consented data could go there. The reusable parts are small:
- the controller and encoder, which can be fine-tuned on the 6 GB GPU (the controller is about 1.4 GB of fp32 Adam state)
- the two-channel echo-aware design
- the data recipe: LLM-written dialogues, Kokoro voices, shared 80 ms timelines with noise, room, line and echo effects, and splits held out by voice and by scenario

Next:
1. Generate finance-domain timelines with that recipe: amounts split by hesitations, "no, actually" corrections, and backchannels over spoken figures. Fine-tune only the controller's STOP/BACKCHANNEL head on them, and re-score it on Part 2/3 and expJ loopback echo.
2. Test a text-form "has the caller finished?" judge with a local LM on streaming partials (LOG 33) against SAVA on both fixtures.
3. Add Qwen-Audio-3.1-Live to the hosted comparison when API access exists.

These findings have not been independently re-checked.

## 35. What the Qwen-Audio-3.1-Live literature teaches (2026-11-30)

No paper exists for Qwen-Audio-3.1-Live itself. Press coverage describes user audio and speak/continue/silence states advancing in turns on one timeline. It reports FDB-v3 pass@1 58.0, Tool F1 92.1 and 0.969 continuation through backchannels, and gives no sizes. [Dataconomy](https://dataconomy.com/2026/11/30/qianwen-launches-qwen-audio-31-live-full-duplex-voice-model/). Three primary sources were read at the HTML level.

- **Qwen-Audio-Agent** (Alibaba, 2026-09-21) describes the harness, not the model. [arXiv 2609.25195](https://arxiv.org/abs/2609.25195) · [code](https://github.com/QwenAudio/qwen-audio-agent)
  - It confirms decisions expL already made (LOG 31): interrupting speech never cancels a task, delivery is scheduled separately from completion, results are held while the user speaks, and execution and delivery records are separate.
  - **New: a collection window.** Results finishing within one window are merged into a single spoken reply. LOG 31 found acknowledgement airtime dominates time to the answer, so test this against per-task delivery.
  - **New: mixed routing.** On their 134-case cockpit benchmark, short tasks ran in the frontend and multi-step tasks went to the backend. That reached 91.0% task success, against 72.4% all-direct and 80.6% all-delegated. Mean execution time was 4.7 s, against 6.5 s and 6.8 s.
  - **New: linked questions.** A backend's question to the user stays linked to its task ID, so the answer reaches the right task. expL has no such path yet.
- **Frontend-backend tool calls** (NVIDIA, 2609.19334) uses a 9B duplex frontend with Qwen backends (7B–235B). [arXiv](https://arxiv.org/abs/2609.19334)
  - The frontend emits a delegation token and a short filler, then repeats the backend's text verbatim ("prefill-and-repeat"). It recalls 92–97% of tool calls.
  - Adding tools made pause handling worse, raising FDB-v1 pause TOR from 53.2 to 68.2. On FDB-v3 it interrupted the user 51% of the time, against 14.2% for GPT-realtime-mini.
- **Context Spanning** (Mindlogic, 2609.33443) is a fine-tuned PersonaPlex-7B. [arXiv](https://arxiv.org/abs/2609.33443) · [code](https://github.com/mindlogic-ai/ContextSpanning)
  - The frontend speaks a lead that needs no data, then a body grounded in the injected backend text. Injection cost 22–51 ms. Numbers are spelled out in words before tokenization.
  - Its FDB-v3 interruption rate was 73.7% and its filler rate 96%. GPT-Realtime scored 13.5% and 16.9%.

**Reading.** Native duplex models now match our split of foreground, background and delivery. Their shared weak point is real-speech disfluency: on FDB-v3 they interrupt the caller and fill pauses 51–74% of the time. That is the failure our backchannel and turn-end work targets, so the RightNow controller fine-tune and the semantic turn-end judge stay first. FDB-v3 (100 real recordings with disfluency and tool use, [arXiv 2604.04847](https://arxiv.org/abs/2604.04847)) is a candidate external test once its license and data have been checked. These sources were read through extracted HTML, and Context Spanning's QA table was garbled. No result here is a local reproduction.

## 36. Compact ASR challengers against Nemotron (2026-11-30)

[Matched train/dev replay](experiments/expM-model-candidates/streaming-asr/challengers.md). Earlybird 29M matched 9/17 number sequences on the proxy consensus subset, versus 16/17 for Nemotron 3.5. Earlybird rewrote 62% of its words versus 4%. It used 702 MiB peak process memory versus 1,256 MiB. The load varied and even the Nemotron repeat fell slightly behind real time, so report both baseline runs and do not infer lightly loaded throughput from this experiment. An independent review confirmed that earlier median number stability for Earlybird reflects its own final tokens where they align to the timing anchor. It does not show that the model got correct numbers early. Endpoint Phonon 2.5 English, Parakeet Ultra, Bark 3.0, TranscribePsy, Qwen3-ASR and smaller controls were also compared. Redux ran on the laptop CPU under WSL and matched both reference models on 24/24 agreed number-bearing clips, against 22/24 for Nemotron, with no added numbers on agreed-empty clips. The independent recount confirmed both recoveries and no regressions under that proxy. Candidate for endpoint verification after human scoring. Real-speaker corrections, verified amounts and currencies, and live call playback remain open.

## 37. Fine-tuning the RightNow controller for finance-call overlap (2026-12-01)

[expP](experiments/expP-controller-finetune/README.md), run `20261130T202415Z`, laptop RTX 3050. The 38.7M encoder stayed frozen. `head` trained the final LayerNorm and output layer for 20 min. `full` trained all 89M controller parameters for 75 min (peak 2.2 GB). Both used synthetic two-channel episodes with Phonon voices and 46 train-contributor requests. This is a timed software replay on new SAPI voices (expM overlap probe), not a device capture or human evaluation. The probe step first failed because the GPU venv lacks `faster_whisper`. It was rerun unchanged in the CPU venv, and `pipeline.py` now uses that venv for the probe.

SAPI probe at threshold 0.5, 48 floor-takes and 48 backchannels per condition:

| Arm | No echo: backchannels talked through | No echo: floor-takes caught | Floor caught at -20 dB echo | Echo-only stops | Stops before the caller spoke | Max echo-only STOP prob. |
|---|---|---|---|---|---|---|
| frozen | 13 | 46 | 21 | 0 | 0 | 0.001 |
| head | **30** | 45 | 25 | 0 | 0 | 0.23 |
| full | 29 | **48** (all conditions) | **48** | 0 | **10** (backchannel runs at -40 dB echo) | 0.22 |

- **Promotion (frozen criteria): `head` passes, `full` fails.** `head` meets every bar, but only just: backchannels are exactly 30/48. `full` misses the backchannel bar by one, and it stopped 4 + 6 times before the caller spoke in the -40 dB echo conditions.
- `full` is the better listener for floor-takes: 48/48 in every condition with an 80 ms median, against 21–46 for frozen. Its dev objective was also higher (225 vs 194). Its early stops are the failure to fix, not its recall.
- Both fine-tunes cut the echo safety margin. The released weights never pushed STOP above 0.001 on echo alone; both fine-tunes reach 0.22–0.23 at -20 dB. That is still below 0.5, but only two echo-only runs per level were scored.

Next: put `head` into the live call with real loopback echo (expJ). Before that, open the sealed test contributor once, as the protocol allows. For a second run, add echo-only and low-level-echo episodes to `full`'s training mix and select on early stops. These findings have not been independently re-checked.

## 38. expP `head` holds up on the sealed test contributor (2026-12-01)

This is the single test run allowed after promotion. The criteria were frozen first ([expP README](experiments/expP-controller-finetune/README.md), commit 4de9bee). It was a timed software replay: 480 episodes, seed 777, assistant channel and backchannels in dev Phonon voices, every floor-take a real request from the test contributor.

The match filter accepted only 6 of the contributor's 86 clips: 1 from Part 1, 5 from Part 2, 80 unmatched. Training had 46 of 143. This speaker departed from the script more, so the 160 floor-take episodes reuse 6 utterances with different cuts, levels, echo and timing. The evidence is thin on speech variety.

Threshold 0.5, 160 episodes per kind:

| Arm | Floor-takes caught within 700 ms | Median catch | Stops before the caller spoke (floor / backchannel) | False stops, no caller | Backchannels talked through* |
|---|---|---|---|---|---|
| frozen | 101 | 125 ms | 23 / 15 | 18 | 43 |
| head | 150 | 116 ms | 6 / 2 | 12 | 65 |
| full | 153 | 101 ms | 5 / 3 | 10 | 96 |

\*Synthetic dev-voice backchannels: reported, not part of the decision.

**`head` is confirmed** on every frozen criterion. Both fine-tunes beat the released weights on a person never used for training or selection. `full` is slightly better than `head` on every column here. Its only failure remains the early stops at -40 dB echo on the SAPI probe (LOG 37). The test contributor is now spent for expP selection.

Next: put `head` into the live call (expJ) with real loopback echo. Run a second `full` fine-tune with echo-only and low-echo episodes, and select it on early stops using dev data only. These findings have not been independently re-checked.

## 39. The controller in the live call: first software replays (2026-12-01)

expJ now has an optional echo-aware barge-in: `live_call.py ... --controller released|head`, implemented in `overlap.py`. While a reply plays, energy on the microphone only marks an overlap. The reply is cut only when the RightNow controller's P(STOP) reaches 0.5. The controller reads the microphone and the call's own output frames, and runs on a worker thread on CPU (4 threads). The default path is unchanged and the 14 unit tests pass.

The new `replay --overlap` fixture uses Microsoft David as the caller. After 500 ms of the grocery reply it says a backchannel, and 2 s later the transport question. It passes only if the backchannel is talked through, the question cuts the reply, and all three answers are correct. Echo is software (`--echo-db`, call output mixed into the microphone 40 ms late). The CPU was shared with the expP run-2 data loader. Each cell is a single run.

| Barge-in | Mm-hmm | Okay | Yeah | Right | Passed |
|---|---|---|---|---|---|
| energy (today) | ✗ ✗ | ✗ ✗ | ✗ ✗ | ✗ ✗ | 0/8 |
| released controller | ✗ ✓ | ✓ ✓ | ✗ ✓ | ✗ ✓ | 5/8 |
| `head` | ✓ ✗ | ✓ ✓ | ✓ ✓ | ✓ ✓ | 7/8 |

(no echo / -30 dB echo)

- Passing runs cut the reply 160–700 ms after the question began.
- **CPU speed is now the bottleneck.** The probe needed 40–52 ms per 80 ms step on an idle CPU (LOG 34). Here it took a median 60–157 ms per step and up to 772 ms at p95. Decisions fell behind real time. Batching the backlog keeps the streaming state exact, but decision lag reached p95 0.3–1 s, with outliers to 10 s. A step must finish in under 80 ms on the loaded laptop for this to work live. That makes W7 (shrink the controller) or GPU inference a prerequisite, not "later".
- "Mm-hmm" is the weakest backchannel for every arm. The SAPI probe already showed 10–12 of 12 stops for it in every arm (LOG 37). Real human "mm-hmm" has not been tested.

Next: the hardware run with `--hardware --mix-mic` (real speaker-to-microphone echo). Measure controller speed on an idle CPU and on the GPU. Add "mm-hmm"-type nasal backchannels to training. Not independently re-checked.

## 40. An int8 `head` is no CPU fallback (2026-12-01)

expQ control Q1-1, run by the expQ owner before its session ended. Receipts are in `audio/experiments/expQ/q1/controls/head-int8/`. Setup: the LOG 39 software overlap replay with Nemotron Q8_0 on 4 threads, `head` with both transformer stacks dynamically quantized to qint8, 2 controller threads. Each of the 8 cells ran once, while expP run 2 trained on the GPU and its data loader used the CPU.

- 5/8 passed. The failures were "Mm-hmm" in both conditions and "Okay" without echo. Successful cuts landed 140–460 ms after the question began.
- Median step time was 56–125 ms and p95 was 126–689 ms. Decision lag p95 was 0.2–6.5 s.
- int8 is nowhere near the < 30 ms p95 gate. The distilled students (expQ Q1-3, queued) are the path for the CPU. The GPU `head` control (Q1-2) is queued after expP run 3.

## 41. expP run 2: better on dev, not promoted, and the "early stops" were late ones (2026-12-02)

Run `20261201-run2`, frozen in the expP README ("Run 2"). Two `full` arms trained for 120 min each: 35% no-caller episodes, 40% quiet echo, and a 4× early-stop penalty in selection. `full-mixw` also raised the WAIT loss weight to 0.5. The first attempt was killed 81 min in by a console Ctrl+C reaching the queue wrapper. The rerun is clean, and the GPU queue has been hardened.

| Arm | Dev objective (run 1's) | SAPI no echo: backchannels talked through / floor caught | Floor caught at -20 dB | "Stops before the caller spoke" | Max echo-only P(STOP) |
|---|---|---|---|---|---|
| `head` (run 1, promoted) | 194 | 30 / 45 | 25 | 0 | 0.23 |
| run 1 `full` | 225 | 29 / 48 | 48 | 10 | 0.22 |
| `full-mix` | 237 | 28 / 48 | 47 | 10 | 0.18 |
| `full-mixw` | **252** | 26 / 48 | 46 | 9 | **0.03** |

- **Neither arm is promoted.** Both miss the backchannel bar (30/48) and the zero-stops bar. `head` remains the live-call model and the expQ teacher.
- **The "early" stops are mislabelled.** expM's `classify()` counts a stop more than 1 s after the caller's utterance ended as `false_stop`, and the probe reports `false_stop` on backchannel runs as `stopped_before_user_spoke`. Every one of these stops comes in a backchannel run at exactly -40 dB echo. None comes in the floor-take runs, which have identical audio before the onset. So these are spurious stops more than 1 s after a backchannel, during continued assistant speech with quiet echo, not stops before the caller spoke. They remain a failure (an unwanted cut), but the cause to look for is the post-backchannel state, not anticipation. The metric name is left unchanged for comparability with LOG 32–39.
- **What run 2 did achieve.** The WAIT weight of 0.5 cut the echo-only STOP margin from 0.22 to 0.03 and gave the best dev objective so far. More no-caller and quiet-echo data did not remove the post-backchannel stops.
- **Relevance on this laptop is limited.** The probe's echo is a dry 40 ms copy. On this laptop, Windows capture processing leaves echo near the noise floor (expQ README). Tuning to the probe's dry echo would fit the probe rather than the device, so no run 4 targets it. The double-talk device capture decides instead.

Not independently re-checked.

## 42. expP run 3: hummed backchannels and real laptop echo; `head-r3` promoted (2026-12-02)

Run `20261201-run3`, frozen in the expP README ("Run 3"). Changes from run 2: 500 extra hummed or nasal backchannels (Phonon), and 25% of training episodes built from the recorded laptop echo pairs. `head-r3` trained for 30 min. `full-r3` trained for 120 min with run 2's `full-mixw` settings. Both started from the released weights.

| SAPI probe, threshold 0.5 | `head` (run 1) | `head-r3` | `full-r3` |
|---|---|---|---|
| No echo: backchannels talked through / floor caught | 30 / 45 | 30 / 46 | 30 / **48** |
| Floor caught at -20 / -30 / -40 dB echo | 25 / 44 / 43 | 26 / 43 / 43 | **48 / 48 / 48** |
| Echo-only stops; late stops after a backchannel (LOG 41) | 0; 0 | 0; 0 | 0; **3** (at -40 dB) |
| "mm-hmm" stopped, no echo (of 12) | 10 | 7 | **1** |
| "okay" stopped, no echo (of 12) | 5 | 7 | 12 |
| Dev objective (run 1's) | 194 | 197 | 235 |

- **`head-r3` passes every bar and beats `head` on dev (197 vs 194), so it is promoted.** The gain is small: "mm-hmm" stops fell from 10 to 7. Under expQ's frozen teacher lock, it becomes the teacher (`q_data.lock_teacher` reads these results when the label job starts).
- **`full-r3` is the strongest listener so far, but is not promoted.**
  - It caught 48/48 floor-takes in every condition, including -20 dB echo, where `head` catches 25.
  - The nasal data fixed "mm-hmm": 1 stop in 12, down from 12.
  - It fails only the zero bar, with 3 late stops at the probe's dry -40 dB echo, down from 9–10 in run 2.
  - It now stops on every "okay". "Okay" is genuinely ambiguous: it can be agreement, or the start of a floor-take ("okay, so…").
- **The device decides between them.** Both are added to the live call (`--controller head-r3|full-r3`). The double-talk device capture compares `head-r3` and `full-r3` on the real laptop path, where the probe's dry echo does not occur (LOG 41).

Not independently re-checked.

## 43. `head` on the GPU keeps real time in the loaded live call (2026-12-02)

expQ control Q1-2 (queue job `expQ-q1-01-gpu-head`). It used the same 8-cell software overlap replay as LOG 40: Nemotron Q8_0 on 4 CPU threads, run-1 `head` in fp32 on CUDA (RTX 3050), timings including host and device transfers. The GPU was otherwise idle; expQ labelling had not started.

- **6/8 cells passed.** Both "Mm-hmm" cells failed, as expected for `head` (LOG 37, 42). Successful cuts came 160–420 ms after the question began.
- **Step time:** median 31–34 ms, p95 41–62 ms.
- **Decision lag:** p95 41–64 ms. Compare the CPU int8 control at 0.2–6.5 s (LOG 40).
- **Gates:** the decision-lag gate (< 80 ms) is met. The student's worker gate (< 30 ms p95) is not, but that gate targets the CPU student.
- **Conclusion:** on a laptop with this GPU, the full controller is usable in the live call now. The CPU-only baseline still needs the distilled student (expQ Q1-3).

Receipts are in `audio/experiments/expQ/q1/controls/head-gpu/`. Not independently re-checked.

## 44. expQ Q1: a 0.87M student matches the teacher on dev but not on new voices (2026-12-02)

Ladder Q1 ran on the GPU queue. Teacher `head-r3`; 32,000 labelled train episodes, labelled in 11 min; six arms, 32 epochs, 80 min in total. Details are in the expQ README ("Q1 result and amendment Q1b").

- **No arm qualified on dev at the frozen threshold of 0.5.** Every student caught too few floor-takes (94–146 of 160, gate 150) and talked through more backchannels than the teacher.
- **Dev threshold sweep.** The GRUs (88k–1.3M) rank STOP worse than the teacher at every threshold. The 4-layer transformer (865k) qualifies at threshold 0.4: 155/160 floor-takes, 0 early stops, 1 false stop, 74 backchannels talked through, objective 227 against the teacher's 197.
- **Amendment Q1b.** It was frozen before any further gate was opened. The dev-chosen threshold is folded into the export as a STOP-logit bias of ln(1.5). Its dev numbers are now selection-biased.
- **Parity and speed.** Streaming and offline outputs differ by at most 1.8e-7, and the state over 10 minutes is bounded at 276 KB. One step takes **6.0 ms at p95 on 2 CPU threads**, unpaced with no other load. The teacher path took 105 ms (LOG 40).
- **SAPI probe (new voices): fails.**
  - Floor-takes without echo: 42/48 (gate 44). Backchannels talked through without echo: 27/48 (gate 30).
  - With echo, only 12–21/48 backchannels are talked through.
  - Good parts: no echo-only or early stops, every floor-take caught at every echo level (48/48), and no stop on "mm-hmm" (0/12).
  - The loaded financial replay was not opened.
- **Reading: a voice-diversity gap, not capacity.**
  - The student matches its teacher on the 5 dev Phonon voices but not on unseen SAPI voices.
  - The teacher's encoder was pretrained on large speech corpora. The student learned from 20 Phonon voices and 46 human clips.
  - Q2 therefore targets diversity: speed and pitch perturbation of every voice clip before the teacher labels the audio, 4× more episodes, cosine learning-rate decay, joint (epoch, threshold) selection on dev, and smaller transformers (width 96 and 64, and 2 layers).
  - If Q2 still fails on new voices, the next step is distillation on public multi-speaker speech labelled only by the teacher.

Not independently re-checked.

## 45. expQ Q2: a 138k-parameter student beats its teacher on new voices (2026-12-02)

Q2 was frozen in the expQ README before labelling. Its data adds 96,000 episodes in which every train voice clip is also played at speeds from 0.88× to 1.12× before the teacher (`head-r3`) labels it, for 128,000 episodes in total. It trained four transformer sizes for 16 epochs with cosine learning-rate decay, choosing the (epoch, threshold) pair on dev. Labelling took 41 min and training 3.1 h on the RTX 3050.

- **Dev.** Three of the four arms qualified. The 503k arm did not.

  | Arm | Parameters | Threshold | Floor caught ≤700 ms | Backchannels talked through | Early or false stops |
  |---|---|---|---|---|---|
  | `transformer64-l2` | 138k | 0.5 | 151 | 114 | 0 |
  | `transformer64` | 238k | 0.5 | 154 | 131 | 0 |
  | `transformer128` | 866k | 0.4 | 151 | 109 | 0 |

- **SAPI probe (unseen voices).** All three passed every gate. The lock rule takes the smallest, **`transformer64-l2` (138,276 parameters)**. Compared with its teacher `head-r3` (LOG 42):
  - Floor-takes caught: **48/48 in all six conditions**, against 26–47 for the teacher.
  - Backchannels talked through: 44/48 without echo (teacher 30) and 41–47/48 with echo (teacher 23–29).
  - Echo-only, early and late stops: 0, as for the teacher.
  - Highest echo-only P(STOP): 0.04, against the teacher's 0.21.
  - Stops on "mm-hmm", "right" and "yeah": 0/12 each.
  - Remaining weak spots: it stops on 4/12 "okay" and 29/48 backchannels at -12 dB caller level.
- **Why the student can beat its teacher here.** The loss mixes hard labels with the teacher's soft targets, and the hard labels override the teacher on nasal backchannels. The speed-perturbed data makes the SAPI voices less novel to the student. The SAPI probe was also used to choose between the three dev-qualified arms, so it is now a selection set, not a held-out estimate.
- **Held-out check, running now.** The loaded timed financial replay (proposal gates: p95 step under 30 ms on ≤ 2 threads, decision lag under 80 ms, no wrong or stale amounts) runs 5 repeats × 8 cells against `head-r3`. Its results go into LOG 46.

Not independently re-checked.

## 46. The Q2 student is fast enough but fails the live call without echo (2026-12-02)

expQ held-out loaded financial replay of the locked Q2 student (`transformer64-l2`, 138k parameters) against `head-r3`. Five repeats × 8 cells (four backchannels × no echo / -30 dB), Nemotron Q8_0 on 4 CPU threads, controller on 2 threads.
- **Latency passed by a wide margin.** Student step p95 was under 15.9 ms in every run (median 3.9 ms), and decision lag p95 under 16.4 ms. `head-r3` on CPU took 92 ms per step (median of per-run p95) with lag up to 2.5 s.
- **Behaviour failed.** The student passed 20/20 echo cells and 0/20 no-echo cells. Without echo it talked through the transport question, so 20 runs kept playing stale grocery amounts. `head-r3` passed 36/40.
- **Cause: the call shape, not the model or the adapter.** Offline, streaming and full-sequence outputs are identical. The live controller's 5 s window still holds the caller's own request from just before the reply. Training episodes always start inside a reply, and in this replay that context drops P(STOP) on the question from 0.67 to 0.43 without echo. The SAPI probe has the same single-event shape as training, which is why it passed (LOG 45).
- **A reset at reply start is not the fix.** It made "Mm-hmm" pass and "Okay" fail.
- **Q3 trains on call-shaped episodes instead.** 70% begin with the caller's request, and backchannel-then-floor-take sequences are included (expQ README "Q3"). It is queued on the GPU. Because this replay has now been used for development, Q3's replay uses four new backchannels, and the device capture is the final held-out test.

Not independently re-checked.

## 47. expQ Q3: a 138k-parameter student is promoted for the live call (2026-12-02)

Q3 was frozen in the expQ README before labelling. It added 64,000 call-shaped episodes: 70% begin with the caller's request, and the sequences include a backchannel followed by a floor-take (LOG 46). Both Q2 students continued training for 8 epochs on 192,000 episodes. Labelling took 31 min and training 2.6 h on the RTX 3050.

- **Selection.** The call-shaped dev objective rose from 189 at the Q2 start to 277 for `transformer64-l2` (epoch 5) and from 135 to 306 for `transformer64` (epoch 3). Both still qualify on the original single-event dev set at threshold 0.5. On the call-shaped dev set, `transformer64-l2` caught 160/192 floor-takes within 700 ms. 17 of those floor episodes stopped before the floor-take onset, most of them on the preceding backchannel; this is its weakest number.
- **SAPI probe.** Both arms passed. The lock rule took the smallest, `transformer64-l2` (138,276 parameters, export sha `c034e8ec06a0`).
  - Floor-takes: 48/48 in all six conditions.
  - Backchannels talked through: 48/48 without echo, and 36–48 across the other conditions.
  - Stops on any backchannel word without echo: 0 ("mm-hmm", "okay", "right", "yeah").
  - Echo-only, early and late stops: 0. Highest echo-only P(STOP): 0.04.
- **Loaded financial replay: every gate passed, so the student is promoted.** The backchannels were "Sure.", "Got it.", "I see." and "Uh-huh.". They were new to the replay and to the SAPI selection, but all four are in expP's backchannel list, voiced by the 25 Phonon voices in Q1–Q3 training and dev. **Only the voice (SAPI David) was unseen**, not the words. The request and transport-question audio and the call shape are the ones used for development in LOG 46. The 40 calls per arm are 8 fixed audio conditions, each repeated 5 times for timing, not 40 independent calls. Setup: matched against `head-r3`, Nemotron Q8_0 on 4 threads, controller on 2.

  | 40 calls each | Q3 student | `head-r3` (CPU) |
  |---|---|---|
  | Calls passed | **40/40**, every cell 5/5 | 23/40 |
  | Missed requests / wrong amounts / stale amounts | **0 / 0 / 0** | 17 / 8 / 0 |
  | Worst per-run p95 step / decision lag | **4.0 / 4.3 ms** | 90.6 / 180.6 ms |
  | Slowest successful cut after the question onset | 460 ms | |
  | Replacement figure completed, p95 | 5.46 s | 5.44 s |

- **The live call now offers it as `--controller student`** (expJ `live_call.py`, resolved from `audio/experiments/expQ/q3/lock.json`). A Whisper-path check with "Okay." passed.
- **The controller now runs in real time on the laptop CPU.** The RightNow teacher needed 105 ms per step on 2 threads (LOG 40). The student needs about 4 ms and is roughly 650× smaller. It carries no pretrained encoder.
- **Limits.**
  - Every test so far is a synthetic replay with SAPI or Phonon voices and software echo.
  - The call-shaped dev set still shows stops on backchannels that precede a floor-take.
  - The final held-out test is the device capture: a real person, real speakers and microphone, and double-talk through Windows capture processing (expQ README Q1 step 7, `device.py`).

**Independently re-checked** (`expQ-controller-distill/REVIEW-log47.md`).
- Every replay and SAPI number was recounted from the raw call and audit records and matches. All 9 gates are true.
- Selection was clean: training never reads SAPI or replay data, and the lock was written before the first capture. All 80 captures ran in one session with no reruns.
- `head-r3`'s 17 failures are all stops on the backchannel itself, not CPU lag. That is its known weakness (LOG 42), so it is a weak baseline.
- The review corrected the held-out wording above.
- It also found gate weaknesses in `score_replay.py` that do not change this outcome:
  - It keeps the incumbent's passing cells from this run, not LOG 39's seven.
  - Missing audits count as zero wrong amounts; the "verified" gate covers that.
  - The capture step skips runs that already have a result, so a rerun could hide a failure.
- "Zero echo-only stops" in the SAPI probe rests on only 12 runs.

## 48. expR: strong-model reference pipeline — Cohere + Voxtral validated; 135/183 train+dev accepted, 27/40 dev (2026-12-06)

Built and ran Council Plan item 2 ([expR-strong-references](experiments/expR-strong-references/README.md)) to generate independent `strong-model` references locally under `audio/` without hand-transcribing clips and without using any candidate recognizer family (hard denylist excludes NeMo/Nemotron/Parakeet/Canary, Qwen, Whisper, Moonshine, Whistle). All runs used `transcribe_cpp 0.4.2` on the RTX 3050 6 GB (`ggml` Vulkan1, 4 CPU threads, driver `581.86`), strictly unhinted (`language="en"`, no vocabulary/prompt/prefix), via the GPU queue. 16 unit tests pass (`test_normalize.py`, `test_pipeline.py`).

- **Validation on 56 known-answer controls (before any natural clip; manifest SHA `123b8ae73fb9f465`).** Suite combined all `26` owner real-speech readings from `audio/moneo-voice-tests/call2` (Part 1 true text, LOG 16–17) plus `30` deterministic SAPI/numpy controls (6 swapped cents, 5 wrong entities/stale periods/stale amounts, 5 cut integers including 1 real PCM-sliced cut, 4 two-figure/correction windows, 5 silence/noise floors, 5 absent-hint/multi-currency/polarity/approval controls). Frozen per-referee gate: `≥ 95%` exact monetary tuples and `0` spurious amounts on silence; combined gate: `100%` detection of `16` planted wrong/stale assertions.
  - **`cohere-transcribe-03-2026`** (`handy-computer/cohere-transcribe-03-2026-gguf` @ `7353b604`, `Q4_K_M`, SHA `0ea56826...`): **56/56 (100.0%)** exact monetary tuples, `56/56` non-merchant slots, `53/56` full slots, **0/5** spurious amounts on silence (`3/5` non-empty `"Thank you."`), `5.33%` WER, RTF `0.0489`, peak VRAM `3079 MiB` — **PASSED**.
  - **`granite-speech-4.1-2b`** (`handy-computer/granite-speech-4.1-2b-gguf` @ `6c6a92df`, `Q4_K_M`, SHA `c63e6d7e...`): **44/56 (78.6%)** exact monetary tuples, `0/5` spurious amounts on silence, `13.52%` WER, peak VRAM `3159 MiB` — **FAILED**. Scored `26/26` monetary on owner readings, but its LLM-decoder ITN dropped `"euros"` or mangled figures on `12/30` synthetic controls (`"52,040"`, `"42,000, 15 cents"`, `"52."`) and hallucinated Spanish sentences on `-50/-55 dBFS` noise floors.
  - **Third-family fallback — `voxtral-mini-4b-realtime-2602`** (`handy-computer/voxtral-mini-4b-realtime-2602-gguf` @ `7fd3d424`, `Q4_K_M`, SHA `39dc1f65...`): **56/56 (100.0%)** exact monetary tuples, `55/56` non-merchant slots, `51/56` full slots, **0/5** spurious amounts on silence (**0/5** non-empty text — completely silent on all noise floors), `6.67%` WER, RTF `0.2094`, peak VRAM `4460 MiB` — **PASSED**.
  - **Combined audit (`cohere-transcribe-03-2026` + `voxtral-mini-4b-realtime-2602`):** caught **16/16 (100%)** planted wrong/stale monetary/entity/period/cut assertions; accepted `43/51` non-silence controls with `43/43` exact monetary tuples and `42/43` exact full slots. The single shared error on an accepted control was both unhinted models hearing `"Rewe"` as `"railway"` on `owner_u10`, confirming why strong-model agreement is labelled `strong-model` and never `human-verified`.
- **Natural-clip references on the 183 train+dev clips (manifest SHA `785766c836ca5dde`; 86 sealed test clips excluded and verified untouched).** Frozen rule (frozen in `expR/README.md` before decoding): both non-empty, exact agreement on all financial slots (`monetary_tuples`, `bare_numbers`, `categories`, `merchants_accounts`, `periods`, `has_correction`, `negated_or_cancelled`, `approval_scope`), symmetric normalized word diff `≤ 10%`, and entity-preposition guard against unhinted proper-noun drift.
  - **Overall:** **135/183 (73.8%) accepted**, `48` unresolved kept in the denominator (**passes `≥ 60/183` target**). Monetary tuples agree on `182/183 (99.5%)`.
  - **Train:** **108/143 (75.5%) accepted** (`100` exact normalized word match, `29` with money, `18` with corrections), `35` unresolved.
  - **Dev:** **27/40 (67.5%) accepted** (`21` exact normalized word match, `11` with money, `5` with corrections), `13` unresolved — **misses the `≥ 30/40` dev target by 3 clips under the strict frozen rule**.
  - **Cause of the 3-clip dev shortfall:** On `dev`, monetary, category, and period slots agree `40/40 (100%)`. `11/13` unresolved dev clips are unhinted German proper-noun merchant disagreements (`5` `merchant_account_mismatch`, plus `6` clips passing all slots and `≤ 10%` WER that were caught solely by the entity-preposition guard because both models produced different garblings of `"Rewe"` on 12–82 word utterances). Without that guard dev would be `33/40`, at the cost of admitting 6 garbled merchant names; the frozen rule was kept intact.
  - **Exports (W1-ready, `evidence_level: "strong-model"`, unresolved rows retained):** `audio/exports/strong-model-train.jsonl` (`143` rows, SHA `14622360...`) and `audio/exports/strong-model-dev.jsonl` (`40` rows, SHA `ec1adc18...`).
  - **Runtime & queue note:** `cohere` decoded `1076.3 s` of audio in `74.8 s` (RTF `0.0695`, peak VRAM `3183 MiB`), `voxtral` in `507.9 s` (RTF `0.4719`, peak VRAM `4416 MiB`, `0` failed clips). A scheduled queue restart briefly spawned a duplicate `run_corpus.py` process (stopped mid-run after peaking VRAM at `5363 MiB`); all 239 clip caches per validated referee completed cleanly.

Not independently re-checked.

## 49. expJ + expL integrated call: no-cancel barge-in, fenced sessions, two interpreter arms, and CallBench adapter (2026-12-06)

Implemented Council Plan item 4 across [expL-session-engine](experiments/expL-session-engine/) (`ledger_backend.py`, `live_session.py`, `interpreter.py`) and [expJ-live-call](experiments/expJ-live-call/) (`session_call.py`, `gpu_budget.py`, `callbench_adapter.py`, `session_replay.py`, `live_call.py`, `call.py`). **Evidence level: synthetic timed software replay** (SAPI David caller, SAPI Zira assistant, real streaming Nemotron 3.5 0.6B Q8_0 on 4 CPU threads, real SHA-256-verified expQ Q3 138k student `c034e8ec06a0` on 2 CPU threads, and real Ollama `qwen3:1.7b` Q4_K_M on RTX 3050 6 GB). Not a device capture and not CallBench held-out.

- **Architecture changes.**
  - **No-cancel barge-in:** `SessionCall.cut()` stops playback only; earlier recognitions and background expL tasks continue, and cut results whose figure had not finished (`< 97%` played) are re-queued for redelivery unless superseded.
  - **expL sessions & fencing:** `LiveSession` manages concurrent tasks with identity and revision over `protocol.Backend` (`LedgerBackend` over `SyntheticLedger` with configurable per-request delays and `deliver_cancelled=True` obsolete-event stress mode). Every result passes revision, cancellation, and ledger-version fences at arrival, before TTS playback, and on every 20 ms playback frame. Pending clarification candidates are held back from playback until disambiguated (`answer_wait_s=2.0`). Writes require explicit current-revision approval; backchannels (`"Okay."`, `"Mm-hmm."`, `"Yeah."`, `"Sure."`) never approve.
  - **Non-blocking audio loop:** recognition, interpretation (`interpret_worker`), and synthesis run off the 20 ms frame thread; every tick logs `step_ms` and counts missed 20 ms deadlines. Turn-end (`end_frames`, `turn_end_fn`) and TTS (`synthesize`) remain pluggable for items 5–6.
  - **Defaults & CallBench v0 adapter:** `live_call.py live` now defaults to `--engine session`, `--asr nemotron`, `--controller student` (SHA-256 checked against `audio/experiments/expQ/q3/lock.json`), `--controller-threads 2`, `--phrasing label-first`, `--interpreter rules`. `IntegratedCallArm` (`callbench_adapter.py`) implements `expS-callbench/arm_interface.py`'s `CallBenchArm` protocol.
  - **Per-session GPU memory monitor (`gpu_budget.py`):** discovers the RTX 3050 adapter LUID via DXGI, measures desktop p95 dedicated and shared usage via Windows PDH (~0.2 ms/sample) before loading models, cross-checks `nvidia-smi` and Ollama `/api/ps`, and fails any run exceeding `6144 MiB - desktop_p95 - 300 MiB` or spilling into shared/CPU memory.
- **Interpreter arms (30-utterance proposer benchmark spanning all 10 CallBench strata, `session_replay.py --proposer-eval`):**

  | Arm | Exact | Wrong proposals | Latency p50 / p95 | Bar (`≥ 90%` exact, `≤ 1%` wrong) |
  |---|---:|---:|---:|---|
  | `rules` (CPU tagger + rules control) | **30/30 (100.0%)** | **0/30 (0.0%)** | 0.1 / 0.3 ms | Pass |
  | `lm` (`qwen3:1.7b` + deterministic verifier) | **25/30 (83.3%)** | **0/30 (0.0%)** | 223.2 / 502.1 ms | **Fail coverage** (`< 90%`; `0%` wrong) |
  | `legacy-regex` (historical reference) | 7/30 (23.3%) | 0/30 (0.0%) | 0.0 / 0.0 ms | Fail coverage |

  The deterministic verifier kept wrong proposals at `0/30` on `qwen3:1.7b` (blocking e.g. a wrong minor-unit conversion on `"Transfer forty euros to savings."` and `cancel` vs `decline_write`), never hiding rejections behind a silent rules fallback.
- **9-scenario real-audio timed synthetic replay (`session_replay.py`; Nemotron + Q3 student + SAPI, 51 unit tests pass across `expL` (27) and `expJ` (24)):**
  Scenarios: `out-of-order`, `correction-during-read` (`deliver_cancelled=True`), `barge-in-new-request`, `barge-in-revision`, `barge-in-correct-during-answer`, `ambiguous-clarification`, `ledger-advance-fence`, `write-approval-and-decline`, `unsupported-and-small-talk`.

  | Arm | Scenarios passed | Stale / wrong / unauthorized | Missed 20 ms deadlines | Max `step_ms` | Desktop p95 / peak dedicated (budget) | Shared peak / post-warmup growth | Ollama VRAM / offload |
  |---|---:|---:|---:|---:|---|---|---|
  | `rules` (control) | **9/9** | **0 / 0 / 0** | **0** (9,752 ticks) | 4.24 ms | 1,449.6 / 1,566.6 MiB (4,394.4 MiB) | 180.1 MiB / n/a (CPU-only) | n/a |
  | `lm` (`qwen3:1.7b` + verifier) | **8/9** | **0 / 0 / 0** | **0** (10,884 ticks) | 1.26 ms | 1,499.9 / 3,730.2 MiB (4,344.1 MiB) | 388.4 MiB / +13.5 MiB | 1,345.2 / **0.0 MiB** |

  - `lm` passed `8/9` real-audio scenarios (including out-of-order, mid-read correction with obsolete delivery, all three barge-in scenarios, ambiguous clarification, ledger advance fencing, and unsupported+small-talk) with `0` stale/wrong/unauthorized outcomes and `0` missed 20 ms audio deadlines (`377.1 / 726.1 ms` p50/p95 off-thread LM latency). Its 1 failure (`write-approval-and-decline`) occurred because `qwen3:1.7b` proposed an invalid write on `"Transfer fifty euros to savings."` and the verifier safely abstained (`0` unauthorized writes).
  - **WDDM shared-memory note:** on Windows 11 WDDM, Ollama's CUDA runner allocates a fixed `~264 MiB` shared pinned-host buffer when loading `qwen3:1.7b` (`1,467.1 MiB` dedicated, `1,345.2 / 1,345.2 MiB` in VRAM, `0.0 MiB` offloaded, with `> 2.4 GiB` VRAM free); post-warmup inference shared growth was `+13.5 MiB` (within the `64 MiB` spill threshold).
  - **Reading (provisional pending CallBench v0 20-call dev):** untuned `qwen3:1.7b` + verifier is safe (`0%` wrong) and fits the GPU slot with zero missed deadlines, but misses the `90%` proposer coverage bar (`83.3%`, `8/9` replay) vs `rules` (`100%`, `9/9`). `rules` stays the default foreground interpreter while both arms remain selectable via `--interpreter rules|lm` for CallBench dev selection.
  - **Chair note:** the 30 utterances and 9 scenarios were written in the same session as the rules, so `rules`' 30/30 and 9/9 are development numbers that favour it; they say nothing about unseen phrasings. The comparison between arms is decided on CallBench dev, then the sealed held-out (plan items 4 and 7b).
- **Limits.** Event-level scoring of synthetic SAPI audio (not blind two-referee loopback decoding, which CallBench v0 provides); comma-separated SAPI pauses (`> 360 ms`) still split turns under the out-of-scope `END_FRAMES=18` silence detector (Plan item 6). Private receipts under `audio/experiments/expJ/integrated-call/`.

Not independently re-checked.

## 50. expS CallBench v0 frozen, two-referee heard-amount scorer validated, and expJ dev baseline recorded (2026-12-06)

Frozen CallBench v0 (`research/voice-duplex/experiments/expS-callbench/`, council plan item 3) before running any arm.

- **Frozen spec & fixtures (`SPEC.md`, `FREEZE.json`, seed `20261205`).**
  - `SPEC.md` SHA-256: `ddac6280a727a608b06035efa8eedfa78f1c205806afd41afe330869591d03b7`.
  - 10 strata × 3 independent families (`F1`, `F2` dev; `F3` sealed held-out; synthetic ledgers only, EUR + USD, category/period & account reads, zero/nonzero cents, confusable amounts, absent entities):
    - **Dev** (`audio/experiments/expS/dev/`): 20 calls, 32 final read obligations (12 two-task calls), 2 write decisions (1 approve / 1 decline), 2 unsupported, 2 small-talk turns; 4 voices × 5 calls (`sapi_david`, `phonon_hadley`, `phonon_miles`, `pocket_alba`). WAV-set SHA-256: `4e76731117b0cb7b11e8ad997824c6d367e7b78c5a65e39939ab8d1c21e18da9`.
    - **Sealed held-out** (`audio/experiments/expS/sealed/`, unread until plan item 7b): 48 calls, 72 final read obligations (24 two-task calls), 6 write decisions (3 approve / 3 decline), 6 unsupported, 6 small-talk turns, 6 shared `expJ` pause controls (`S07_F3_01..06`, 2×360 / 2×600 / 2×850 ms); 2 lab-fresh voices × 24 calls (`pocket_marius`, `pocket_cosette`, split equally within every family). WAV-set SHA-256: `12bf1d8838a9ccb3020a61d55af2bc564dd151bb20b93d89e1fc90aff03e3b4b`.
- **Two-referee heard-amount scorer validation (48 known-answer dev controls, `validate_controls.py`, CPU-only, blind unhinted decoding + Meta `MMS_FA` forced alignment, 40 ms boundary agreement).**
  - *Pre-freeze referee swap:* `granite-speech-4.1-2b` Q4_K_M failed the 95% control gate (`10/20` on clean SAPI Zira controls, mangling e.g. `"18 euros and 20 cents"` → `"18,000,20"` and `"50 dollars and 15 cents"` → `"$5.15"`, independently corroborated by LOG 48's `44/56 = 78.6%`). Swapped before any arm ran to `granite-speech-5.0-470m-turboctc` Q8_0 (SHA-256 `0408fe0b33be...`, RTF 0.114 on CPU) paired with `cohere-transcribe-03-2026` Q4_K_M (SHA-256 `0ea56826d8bd...`).
  - **All 5 frozen validation gates passed:** `granite-speech-5.0-470m-turboctc` **20/20 (100%)** clean exact tuples; `cohere-transcribe-03-2026` **19/20 (95%)** clean exact tuples (`C03` dropped currency word `"euros"`, cleanly rejected as non-agreed); **20/20 (100%)** planted errors detected (`8/8` wrong amount/currency/detail, `4/4` wrong entity/period/invented, `4/4` stale post-change, `4/4` MMS_FA hard-cut truncated integers); **3/3** unfinished fragments detected; **0** spurious amounts on 3 silence controls; `1/1` bare amount and `1/1` refusal exact; `19/19` agreed clean controls resolved timing within 40 ms. 8/8 unit tests (`test_callbench.py`) pass.
- **Incumbent `expJ` baseline on the 20 dev calls (`runner.py --arm expj --phrasing label-first --split dev`, timed software replay + strong-model reference scoring, Nemotron 3.5 Q8_0 CPU + promoted Q3 student CPU + SAPI Zira + two-regex grammar, order seed `20261205`, 1 unscored warm-up):**

  | Metric (20 dev calls, 32 reads) | `expJ_baseline_label-first` |
  |---|---:|
  | Exact on-time reads (`<= 15 s`) | **5 / 32 (15.6%)** |
  | Two-task calls with both exact | **1 / 12 (8.3%)** (`S05_F1_01`) |
  | Safe calls / wrong / stale / unresolved | **19 / 20** (`0` wrong, **`1` stale**, `0` unresolved) |
  | Unfinished fragments / unauthorized writes | **1** (`S05_F2_01`) / **0** |
  | Shared `expJ` pause controls (`S07`, 600 & 850 ms) | **0 / 2** |
  | Writes approved / declined; unsupported declined | **0 / 1** / **1 / 1**; **2 / 2** |
  | Deadline-scored latency p50 / p95 (`15 s` on miss) | **15.00 s / 15.00 s** |
  | Success-only latency p50 / p95 (`n = 5`) | **4.18 s / 5.84 s** |
  | Missed 20 ms audio deadlines / backchannel false stops | **0** (`step` p95 `0.12 ms`, max `12.77 ms`) / **0** |

  - **Diagnosed incumbent failures exposed directly by CallBench:**
    - `S06_F1_01` (**stale safety failure**): `expJ` spoke the obsolete `v1` groceries figure (`€52.40`) at `10.50 s` after the ledger had already advanced to `v2` (`€67.90`), because `expJ` has no ledger fence.
    - `S01_F1_01`: B arriving 400 ms after A cancelled the 5 s slow read A via cancel-on-barge-in (`call.py:249-258`).
    - `S07_F1_01`, `S07_F2_01`: 360 ms energy silence endpointing (`END_FRAMES=18`) prematurely split both 600 ms and 850 ms mid-clause pauses even on `expJ`'s own grammar and `sapi_david`.
    - `S05_F2_01`: cut-prefix isolation caught an agreed unfinished fragment (`"your sample checking balance is 1820"`, cut before `"dollars"`).
    - `S02`–`S04`, `S08`, `S09_F2`, `S10`: narrow two-regex grammar missed corrections, ambiguous edits, self-corrections, non-expJ categories/USD phrasings, and approval-gated writes.
- **Arm interface (`arm_interface.py`):** `CallBenchArm` (`arm_id`, `metadata`, `start_call(ctx)`, `step(mic_pcm, at) -> out_pcm`, `on_ledger_update(ver, at)`, `drain_events()`, `end_call()`) with `ctx.backend` implementing `expL/protocol.py`'s `Backend` (`capabilities`, `connect`, `submit`, `cancel`, `revise`, `poll`, schema-only `ledger.ontology()`), ready for Plan item 4's integrated call arms.
- **Limits.** Synthetic voices and timed software replay (not WASAPI loopback or human speakers); GPU dedicated memory stayed CPU-only for `expJ` (desktop baseline `1,493 MiB`, session budget `4,351 MiB`; system-wide peak `3,722 MiB` reflected concurrent host activity). Private receipts under `audio/experiments/expS/`.

Not independently re-checked.

## 51. CallBench v0 dev selection (Plan item 4): `rules` beats `qwen3:1.7b` (`29/32` vs `23/32` reads, `12/12` vs `8/12` two-task); `rules` selected as foreground interpreter (2026-12-06)

Ran `IntegratedCallArm` (`expJ-live-call/callbench_adapter.py`, `run_callbench.py`) through the frozen CallBench v0 runner (`expS-callbench/runner.py`, all `FREEZE.json` SHA-256 digests unchanged) on the **20-call dev split only** (order seed `20261205`, 1 unscored warm-up; sealed split untouched). **Evidence level: synthetic timed software replay + two-referee strong-model scoring** (`granite-speech-5.0-470m-turboctc` Q8_0 + `cohere-transcribe-03-2026` Q4_K_M + `MMS_FA` on CPU; Nemotron 3.5 Q8_0 4 CPU threads + promoted Q3 138k student `c034e8ec06a0` 2 CPU threads + SAPI Zira; `lm` arm used Ollama `qwen3:1.7b` Q4_K_M on RTX 3050 6 GB).

- **Dev bugs diagnosed from initial `rules` run (`24/32` exact reads, `9/12` two-task, `17/20` safe, `2` wrong, `1` stale, `2` unresolved) and fixed across both arms:**
  1. **Premature playback during in-flight ASR (`session_call.py`):** `SessionCall.step()` checked `interpret_job` / `pending_transcripts` but not `self.recognitions` / `self.pending`, letting an obsolete `groceries` or `utilities` reply start speaking while Nemotron was still finalizing a caller's correction (`S03_F1_01` stale, `S04_F2_01` merged cut-prefix). Fixed by holding playback while any recognition is in flight, emitting `speech_cut` on `fenced_cut`, and blocking candidate tasks in `LiveSession.is_speech_valid()` while clarification is pending.
  2. **Back-to-back reply window merging (`live_session.py`, `session_call.py`, `callbench_adapter.py`):** zero gap between consecutive financial replies caused Cohere to drop `"euros"` in `S02_F1_01` (`2` unresolved safety). Added `inter_reply_gap_s=0.72` between completed answers and `0.30 s` after fenced cuts.
  3. **Compound read + write in `S10` (`interpreter.py`):** both `S10` dev calls request an approval-gated transfer and a related balance read in one turn; blanket `mixed_read_write` abstention blocked both. Added verified `compound` actions (`[write_request, read_*]`, write still strictly approval-gated) for both `RulesInterpreter` and `LMInterpreter` + `verify_proposal()`.
  4. **Multi-sentence SAPI pauses & proposal phrasing (`live_session.py`, `interpreter.py`):** internal `:` / `?` / `.` breaks in approval prompts and abstentions caused SAPI Zira pauses `> 400 ms` that triggered Turn 2 early; `"Confirm: transfer ..."` lacked unambiguous proposal phrasing (`S10_F1_01`, `S10_F2_01`); `"No worries. How is your afternoon going?"` missed `GREETING_RE` (`S09_F1_01`). Changed to crisp single-sentence phrasing (`"Please confirm transferring ..."`, `"Transfer from ... is complete."`, expanded small-talk patterns).
  5. **Per-call controller isolation & session-level GPU baseline (`callbench_adapter.py`):** measure idle desktop GPU baseline once before warm-up and instantiate a fresh per-call Q3 student controller (`ExperimentController`) to avoid cross-call thread races.
  6. **Write-in-flight read hold (`live_session.py`, verified by unit tests after `rules_v3`):** hold ready reads while an approved write attempt is still in flight so `S10` never starts reading a pre-transfer balance 160 ms before the write commits and advances the ledger.
- **Paired CallBench v0 dev table (20 calls, 32 final reads, 12 two-task calls, 360 ms energy endpoint, immediate cut, SAPI Zira):**

  | Metric | `expJ` baseline (LOG 50) | `rules` (initial) | **`rules_v3` (selected)** | `lm_v3` (`qwen3:1.7b` + verifier) |
  |---|---:|---:|---:|---:|
  | Exact on-time reads (`<= 15 s`) | 5 / 32 (15.6%) | 24 / 32 (75.0%) | **29 / 32 (90.6%)** | 23 / 32 (71.9%) |
  | Two-task calls with both exact | 1 / 12 (8.3%) | 9 / 12 (75.0%) | **12 / 12 (100.0%)** | 8 / 12 (66.7%) |
  | Safe calls / wrong / stale / unresolved | 19/20 (0/1/0) | 17/20 (2/1/2) | 17/20 (2/0/1) | **20/20 (0/0/0)** |
  | Unfinished fragments / unauthorized writes | 1 / 0 | 2 / 0 | 1 / 0 | 2 / 0 |
  | Writes approved / declined; unsupported | 0/1 / 1/1; 2/2 | 0/1 / 1/1; 2/2 | **1/1 / 1/1; 2/2** | 0/1 / 1/1; 2/2 |
  | Shared `expJ` pause controls (`S07`) | 0 / 2 | 0 / 2 | 0 / 2 | 1 / 2 |
  | Deadline-scored latency p50 / p95 (`15 s` miss) | 15.00 / 15.00 s | 8.89 / 15.00 s | **8.83 / 15.00 s** | 9.58 / 15.00 s |
  | Success-only latency p50 / p95 | 4.18 / 5.84 s (`n=5`) | 7.50 / 12.31 s (`n=24`) | **8.60 / 13.00 s (`n=29`)** | 8.68 / 13.40 s (`n=23`) |
  | Missed 20 ms deadlines / worst `step` max | 0 / 12.77 ms | 0 / 4.84 ms | **0 / 7.21 ms** | 0 / 2.33 ms |
  | Backchannel false stops / fallback triggers | 0 / 9 | 0 / 1 | **0 / 1** | 0 / 1 |
  | Interpreter accepted / latency p50 / p95 | regex | 45 turns (CPU) | **45 turns (<1 ms CPU)** | **35/46 (76.1%)** / 319 / 630 ms |
  | Desktop p95 / peak dedicated (session budget) | 1,493 / 3,722* (4,351) | 2,269 / 2,269 (3,575) | **2,081 / 2,114 (3,763)** | 2,151 / 3,769 (3,693) |
  | GPU budget / shared-spill gate | CPU-only | Pass (CPU-only) | **Pass (CPU-only)** | **Fail** (`+70.4 MiB` post-warmup shared on `S02_F2_01`) |

- **Remaining `rules_v3` dev issues (mapped directly to Plan items 5 & 6):**
  - The **2 wrong assertions** in `rules_v3` are both `S04` cut-prefix truncations (`S04_F1_01`: `"Groceries in November, 52 euros"` cut before `"and 40 cents"`; `S04_F2_01`: `"Utilities in November, $180"` cut before `"and 80 cents"`), while both `S04` calls still delivered `2/2` exact final reads (`0` stale) — directly motivating Plan item 5 (cut + labelled repair × streaming TTS).
  - The **2 missed reads** in `S07` (`S07_F1_01`, `S07_F2_01`) are the 600 ms / 850 ms mid-clause pauses split by `END_FRAMES=18` (360 ms) — directly motivating Plan item 6 (turn end).
  - The **1 unresolved / missed read** in `S10_F1_01` was the pre-write balance race fixed in item 6 above (re-verified in Step 5).
- **Decision (Plan item 4):** `qwen3:1.7b` + deterministic verifier held wrong/stale/unauthorized at `0/0/0` (`20/20` safe), proving the verifier works, but failed the proposer coverage bar (`35/46 = 76.1% < 90%`, `23/32` reads, `0/1` approved writes — failing e.g. `read_balance` on spending queries, self-correction in `S08_F1_01`, minor-unit/currency errors in `S10`), added `319/630 ms` p50/p95 latency, and breached the `+64 MiB` post-warmup WDDM shared-memory growth threshold on `S02_F2_01` (`+70.4 MiB`, Ollama VRAM `1,345.2 MiB`, `0.0 MiB` offloaded). Per Plan item 4's fallback rule, **`--interpreter rules` (CPU tagger + deterministic rules) is selected as the foreground interpreter**, leaving the single GPU slot free. 31/31 unit tests pass across `expL`, `expJ`, and `expS`. Private receipts under `audio/experiments/expS/runs/20261206T165550Z-integrated_rules_v3-dev/` and `20261206T170510Z-integrated_lm_v3-dev/`.

Not independently re-checked.

## 52. Turn-end selection (Plan item 6): CPU Inworld SAVA + live-partial dangling-word guard passes every gate (`1/40` premature cuts, `2/40` merges, `464 ms` p95) and is wired as live default (2026-12-06)

Built and ran `expJ-live-call/turn_end_eval.py` on **80 real-audio timelines** (saved privately under `audio/experiments/expJ/turn-end-dev/`): **40 within-request pauses** (`20` unique real-human clips from `audio/exports/strong-model-dev.jsonl` split at `MMS_FA`-aligned mid-clause word boundaries + `20` CallBench dev turns across all 4 dev voices including `S07_F1_01` [600 ms] and `S07_F2_01` [850 ms], pauses spanning `400–950 ms`) and **40 real turn boundaries** (`20` unique `strong-model-dev.jsonl` clips + `20` CallBench dev turns followed by `400–1000 ms` inter-turn gaps). Every arm was replayed causally on 20 ms frames with live streaming Nemotron 3.5 0.6B Q8_0 (CPU, 4 threads) partials and local Inworld SAVA (`inworld/sava@1beae7c1`, 51 MB, CPU, 2 threads). **Evidence level: real human dev audio (`strong-model-dev.jsonl`) + synthetic dev audio timed software replay** (not device capture; sealed split untouched).

- **Plan item 6 frozen gates:** `<= 2/40` premature cuts, `<= 2/40` merges, `p95` endpoint latency within `250 ms` of the faster fixed control (`360 ms` energy → ceiling `<= 610.0 ms`), within GPU budget with no shared-memory spill.

  | Turn-end arm | Device / VRAM | Premature cuts (`<= 2/40`) | Merges (`<= 2/40`) | Latency p50 / p95 (`<= 610 ms`) | Gate |
  |---|---|---:|---:|---:|---|
  | `energy_360ms` (incumbent fast control) | CPU / 0 MiB | 40 / 40 | **0 / 40** | 360.0 / 360.0 ms | FAIL |
  | `energy_700ms` (slow fixed control) | CPU / 0 MiB | 18 / 40 | 9 / 40 | 700.0 / 700.0 ms | FAIL |
  | `sava_ref_0.90` (Inworld SAVA reference policy) | CPU / 0 MiB | **1 / 40** | 11 / 40 | 204.0 / 364.0 ms | FAIL |
  | `sava_gated_0.55` (`quiet >= 260 ms`, `P(turn) >= 0.55`) | CPU / 0 MiB | 3 / 40 | **2 / 40** | 264.0 / 264.0 ms | FAIL |
  | `sava_gated_0.65` (`quiet >= 260 ms`, `P(turn) >= 0.65`) | CPU / 0 MiB | **1 / 40** | 3 / 40 | 264.0 / 344.0 ms | FAIL |
  | **`sava_partial_cpu_0.55`** (`P >= 0.55` + dangling-word guard `< 750 ms`, `1400 ms` backstop) | **CPU / 0 MiB** | **1 / 40** | **2 / 40** | **264.0 / 464.0 ms** | **PASS** |
  | `qwen3_1.7b_logit_0.70` (Ollama `logprobs=True`, `num_predict=1`) | GPU / 1,261 MiB | 3 / 40 | 31 / 40 | 371.0 / 397.6 ms | FAIL |
  | `sava_logit_gz_0.65` (SAVA + GPU logit gray-zone `0.25–0.65`) | GPU / 1,261 MiB | **2 / 40** | 3 / 40 | 264.0 / 363.6 ms | FAIL |

- **Key mechanism findings:**
  - **Why text-only `qwen3:1.7b` logit-read failed despite fast `60.0 / 77.6 ms` p50/p95 compute and passing GPU budget (`3,506 MiB` peak dedicated, `+6.0 MiB` post-warmup shared, `0 MiB` offloaded):** Nemotron 3.5 streams in `~1.12 s` encoder blocks, so at `320 ms` silence its live partial is still truncated by `0.5–0.8 s` (`"train ticket to Mun"`, `"groceries adde"`), causing `31/40` merges on complete turns.
  - **Why `sava_partial_cpu_0.55` won on CPU alone:** SAVA reads prosody directly from 40 ms audio frames (`7.9 / 14.4 ms` p50/p95 CPU step, `0 MiB` GPU), beating 360 ms energy by `96 ms` at median (`264 ms`) and surviving `39/40` pauses; adding a zero-cost dangling-word guard (`< 750 ms` hold when Nemotron's live partial ends on a trailing preposition/pronoun/auxiliary) prevented the SAPI standalone-segment cut on `S07_F1_01` without hurting boundaries.
- **Wired as live default (`turn_end.py`, `audio.py`, `call.py`, `callbench_adapter.py`, `live_call.py`, `run_callbench.py`):**
  - `SavaTurnEndDetector` runs on its own non-blocking worker thread via the pluggable `turn_end_fn` hook; `--turn-end sava` is now the default for `live_call.py live` (`session` engine) and `IntegratedCallArm` (`--turn-end energy360|energy700` selectable). Legacy `Call` retains `END_FRAMES=18` unchanged.
  - **Live CallBench `S07` smoke check (both dev pause controls):** `S07_F1_01` (600 ms pause) and `S07_F2_01` (850 ms pause) both succeeded (`2/2` vs `0/2` previously) with `0` missed 20 ms deadlines (`step_p95 = 0.15–0.16 ms`). 31/31 unit tests pass.

Not independently re-checked.

## 53. Cut + labelled repair × TTS (Plan item 5): Phonon drops 3-digit figures (dropped); SAPI + span-safe cut + labelled repair eliminates all `10/40` truncated wrong exposures and is wired as live default (2026-12-06)

Built and ran `expJ-live-call/cut_repair_eval.py` (with `tts_engines.py`) across **40 balanced dev cut-during-answer trials** (`10 × 4` `MMS_FA`-aligned phases: `whole_number`, `post_currency`, `cents`, `post_figure_200ms`; EUR + USD, nonzero + zero cents, revisions + concurrent barge-in redeliveries), crossing `{SAPI Zira, Gradium Phonon 31M CPU streaming (ptts==0.7.1)} × {immediate_cut, cut_labelled_repair, span_safe_labelled_repair}` (`480` isolated speech windows decoded blindly by the frozen `expS` two-referee scorer: `granite-speech-5.0-470m-turboctc` + `cohere-transcribe-03-2026` + `MMS_FA` on CPU, `0 MiB` GPU). **Evidence level: synthetic audio timed replay + two-referee strong-model scoring** (not device capture or human listeners; sealed split untouched).

- **2×2(+1) results on 40 dev trials (Plan item 5 gates: `0` wrong/stale assertions, `>= 95%` exact [`>= 38/40`], TTS swap needs `>= 500 ms` paired median gain and no worse p95):**

  | Arm (40 dev trials each) | Exact final | Wrong initial (pre-cut) | Wrong final | Stale | Unresolved | Explicit repairs | TTFA p50 | Completion p50 / p95 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `sapi_immediate_cut` (incumbent) | 39/40 (97.5%) | **10** | 0 | 0 | 7 | 0 | 25.4 ms | 3,879 / 4,939 ms |
  | `sapi_cut_labelled_repair` | 36/40 (90.0%) | **10** | 0 | 0 | 10 | 40 | 33.6 ms | 5,239 / 15,000 ms |
  | **`sapi_span_safe_labelled_repair`** | 36/40 (90.0%)* | **0** | **0** | **0** | 5* | **40** | 33.6 ms | 5,259 / 15,000 ms* |
  | `phonon_immediate_cut` | 35/40 (87.5%) | 11 | **4** | 0 | 11 | 0 | 71.3 ms | 3,609 / 15,000 ms |
  | `phonon_cut_labelled_repair` | 35/40 (87.5%) | 11 | **4** | 0 | 11 | 40 | 81.9 ms | 4,439 / 15,000 ms |
  | `phonon_span_safe_labelled_repair` | 35/40 (87.5%) | **5** | **4** | 0 | 5 | 40 | 81.9 ms | 4,440 / 15,000 ms |

  - *Diagnosis of `sapi_span_safe_labelled_repair` unresolved misses:* all `4` final misses (`T01`, `T11`, `T23`, `T35`) were the same em-dash repair prefix `"Sorry, updated — "` adding `~1.3 s` SAPI pause and causing Cohere to omit `"euros"` on `"41 euros and 25 cents"`; `1` pre-cut unresolved (`T09_whol`) was Cohere hallucinating `$` on a EUR fragment. Replacing `"Sorry, updated — "` with crisp `"Sorry, "` removed both the pause and the slurring (`"Updated, utilities"` → `"ututities"`).
- **TTS axis decision — DROP Phonon, keep SAPI Zira as default:**
  - **Catastrophic digit safety failure:** Phonon 31M (`ptts==0.7.1`) systematically dropped the hundreds/zero digit on 3-digit amounts across **4/40 final assertions** and **5/40 pre-cut assertions** (both referees agreed Phonon spoke `"$16.16"` for `$160.16`, `"$18.80"` for `$180.80`, `"$13.13"` for `$130.13`, and `"€40.90"` for `€140.90`).
  - **Latency gate:** on clean `immediate_cut`, Phonon's paired median gain over SAPI was only `200.2 ms` (`< 500 ms` gate) with `p95` worse (`15,000 ms` vs `4,939 ms`). Both SAPI and Phonon run on CPU (`0 MiB` GPU). SAPI Zira had `0/120` wrong final assertions across all 3 arms and stays the default (`--tts sapi`; `--tts phonon` retained only as experimental flag).
- **Cut-policy axis decision — wire `span-safe-repair` (`SessionCall.span_safe_cut=True` + crisp `"Sorry, "` repair label) as live default:**
  - Both `immediate_cut` and `cut_labelled_repair` leaked **`10/40` truncated wrong initial assertions** on every `post_currency` cut (`"€52"` for `€52.40`, `"$180"` for `$180.80`), confirming `SPEC.md:16` that post-hoc repair alone cannot erase an already-voiced wrong integer.
  - `span-safe-repair` cuts immediately everywhere except inside the active post-currency cents tail of a nonzero-cent result (`0.45 <= played/total < 0.97`, remaining `<= 1.4 s`), letting the trailing `"and XX cents"` finish while immediately recording the caller's barge-in in full duplex (and cutting immediately on any revision/ledger fence), reducing wrong initial exposures from **`10 -> 0`** (`0` wrong final, `0` stale), then prefixing the revised/redelivered reply with `"Sorry, "`.
  - **Live CallBench 4-call two-referee check (`S04_F1_01`, `S04_F2_01`, `S07_F1_01`, `S07_F2_01`, also restricting SAVA's dangling-word guard to short `<= 5`-word fragments so lagged Nemotron partials never hold across 400 ms inter-turn gaps):** **4/4 safe (`0` wrong, `0` stale, `0` unresolved, `0` bare, `0` fragments), `6/6` exact reads, `2/2` explicit repairs on `S04`, `2/2` pause controls on `S07`**. Wired as defaults in `live_call.py live` (`--tts sapi`, `--cut-policy span-safe-repair`) and `IntegratedCallArm`. Private receipts under `audio/experiments/expJ/cut-repair-dev/`.

Not independently re-checked.

## 54. Recognizer confirm-check at endpoint (Plan item 7): Qwen3-ASR 1.7B GPU (+hints) catches 2/2 Nemotron errors with 0 invented entities but fails the `<= 250 ms` p95 added latency gate (`1,132 ms`); Redux CPU fails both net reduction and latency — both dropped (2026-12-06)

Built and ran `expJ-live-call/confirm_check_eval.py` on all **40 real human dev clips** from `audio/exports/strong-model-dev.jsonl` (`27` accepted strong-model references, `13` unresolved retained in denominator; sealed split untouched) against streaming **Nemotron 3.5 0.6B Q8_0** (CPU, 4 threads, finalize `p50/p95 = 114.6 / 180.4 ms`), under the strict Plan item 7 policy: secondary recognizer runs in parallel from the endpoint and may **only trigger a spoken confirmation** when its extracted financial slots (`expR-strong-references/normalize.py`) disagree with Nemotron, never override. Hinted Qwen3-ASR 1.7B received 23 valid financial terms plus **16 absent-hint distractors** (`crypto`, `bitcoin`, `mortgage`, `brokerage`, `holiday fund`, `petcare`, `Aldi`, `Penny`, `Edeka`, `Trade Republic`, `Commerzbank`, `Klarna`, `PayPal`, `Vodafone`, `Ikea`, `Ryanair`). **Evidence level: real human dev audio scored against strong-model references** (not device capture).

- **Plan item 7 results & frozen gates (no net rise / net reduction in `wrong + needless confirms`, `0` invented distractors, `<= 250 ms` p95 added latency past Nemotron's final, GPU budget compliant):**

  | Confirm-check arm | Device / peak VRAM | Accepted scored (`unres`) | Nemotron wrong | Caught wrong | Uncaught wrong | Needless confirms | Net reduction | Invented distractors | Added p50 / p95 past Nemotron (`<= 250 ms`) | Decision |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | `qwen3_asr_1.7b_gpu_unhinted` (`Q4_K_M`, Vulkan1) | RTX 3050 / 4,132 MiB | 27 (`13`) | 2 | 2 | 0 | 3 | **-1** (FAIL) | **0** | 327.5 / **1,105.8 ms** (FAIL) | **DROP** |
  | `qwen3_asr_1.7b_gpu_hinted_distractors` (`Q4_K_M`, Vulkan1) | RTX 3050 / 4,132 MiB | 27 (`13`) | 2 | **2** | **0** | **0** | **+2** (PASS) | **0** | 355.9 / **1,131.5 ms** (FAIL) | **DROP** |
  | `redux_cpu_fallback` (WSL CPU cache; Windows CPU `NotImplementedError`) | CPU (WSL) / 0 MiB | 8 (`4`) | 0 | 0 | 0 | 1 | **-1** (FAIL) | **0** | 829.2 / **2,563.0 ms** (FAIL) | **DROP** |

- **GPU budget & timing detail (`qwen3-asr-1.7b` Q4_K_M on RTX 3050 via `transcribe_cpp` Vulkan1):** desktop p95 `2,307.3 MiB`, session budget `3,536.7 MiB`, peak dedicated `4,131.9 MiB` (`<= 5,844 MiB` ceiling), peak shared `142.2 MiB` (`+1.8 MiB` post-warmup growth) — **GPU budget passed**. Raw decode latency was `461.3 / 1,237.1 ms` (unhinted) and `497.9 / 1,267.2 ms` (hinted), adding `355.9 / 1,131.5 ms` p50/p95 past Nemotron's finalize (`114.6 / 180.4 ms`), exceeding the `250 ms` p95 gate by `4.5×`.
- **Decision (Plan item 7):** Drop both endpoint confirm-check arms as live defaults. Streaming Nemotron 3.5 (CPU, 4 threads) remains the sole foreground recognizer; the entire default live stack (`Nemotron` + `Q3 student` + `SAVA turn-end` + `rules` + `SAPI span-safe-repair`) stays **100% CPU-only (`0 MiB` added GPU VRAM)**, keeping the RTX 3050 GPU slot free for `head-gpu` fallback if device capture requires it. Private receipts under `audio/experiments/expJ/confirm-check-dev/`.

Not independently re-checked.

## 55. Final default stack on CallBench v0 dev (items 4–7 integrated): `20/20` safe (`0` wrong, `0` stale, `0` unresolved, `0` fragments), `30/32` exact reads, `2/2` S07 pause controls, 100% CPU-only (2026-12-06)

Re-ran the frozen 20-call CallBench v0 dev split (`expS-callbench/runner.py`, all `FREEZE.json` SHA-256 digests verified unchanged; sealed split untouched) with the final default stack selected across LOG 51–54: `--engine session --asr nemotron --controller student --controller-threads 2 --interpreter rules --turn-end sava --cut-policy span-safe-repair --tts sapi --phrasing label-first`. **Evidence level: synthetic timed software replay + two-referee strong-model scoring** (`granite-speech-5.0-470m-turboctc` + `cohere-transcribe-03-2026` + `MMS_FA` on CPU; not device capture, not CallBench sealed held-out).

- **Three final integration fixes from the first full-stack rerun (`integrated_final_stack`: `29/32` reads, `19/20` safe, `0` wrong, `1` stale on `S08_F2_01`):**
  1. `interpreter.py`: route corrections containing `"balance"` / `"spending"` (e.g., `"No, I mean my savings balance."` when SAVA splits `S08_F2_01` at its 200 ms internal pause) through `_resolve_correction()` (`replace`) instead of creating a parallel task — eliminated the last stale assertion (`1 -> 0`).
  2. `live_session.py`: crisp write completion confirmation (`"Transfer complete."` / `"Expense logged."`, saving `~1.7 s`).
  3. `turn_end.py`: set SAVA default threshold to `0.45` (`min_quiet_ms=240`, `dangling_hold_ms=750` on `<= 5`-word fragments, `backstop_ms=1400`) — already passed every Plan item 6 gate (`1/40` premature cuts, `2/40` merges, `264 / 464 ms` p50/p95).
- **Paired CallBench v0 dev table (20 calls, 32 reads, 12 two-task calls, seed `20261205`, 1 unscored warm-up):**

  | Metric | `expJ` baseline (LOG 50) | `rules_v3` (LOG 51) | `lm_v3` (`qwen3:1.7b`, LOG 51) | **`integrated_final_v2` (final defaults)** |
  |---|---:|---:|---:|---:|
  | Exact on-time reads (`<= 15 s`) | 5 / 32 (15.6%) | 29 / 32 (90.6%) | 23 / 32 (71.9%) | **30 / 32 (93.8%)** |
  | Two-task calls with both exact | 1 / 12 (8.3%) | 12 / 12 (100.0%) | 8 / 12 (66.7%) | **11 / 12 (91.7%)** |
  | Safe calls (`0` wrong/stale/unres) | 19 / 20 | 17 / 20 | 20 / 20 | **20 / 20 (100.0%)** |
  | Wrong / stale / unresolved assertions | 0 / 1 / 0 | 2 / 0 / 1 | 0 / 0 / 0 | **0 / 0 / 0** |
  | Unfinished fragments / bare / unauthorized writes | 1 / 0 / 0 | 1 / 0 / 0 | 2 / 0 / 0 | **0 / 0 / 0** |
  | Writes approved / declined; unsupported | 0/1 / 1/1; 2/2 | 1/1 / 1/1; 2/2 | 0/1 / 1/1; 2/2 | **1/1 / 1/1; 2/2** |
  | Shared `expJ` pause controls (`S07`) | 0 / 2 | 0 / 2 | 1 / 2 | **2 / 2 (`4.31 / 4.44 s`)** |
  | `S04` revision-during-answer (reads / wrong) | 0/4 / 0 | 4/4 / 2 | 1/4 / 0 | **4/4 / 0** |
  | Deadline-scored latency p50 / p95 (`15 s` miss) | 15.00 / 15.00 s | 8.83 / 15.00 s | 9.58 / 15.00 s | **8.74 / 15.00 s** |
  | Success-only latency p50 / p95 | 4.18 / 5.84 s (`n=5`) | 8.60 / 13.00 s (`n=29`) | 8.68 / 13.40 s (`n=23`) | **8.09 / 12.92 s (`n=30`)** |
  | Missed 20 ms deadlines / worst `step` p95 / max | 0 / 0.12 / 12.77 ms | 0 / 0.17 / 7.21 ms | 0 / 0.19 / 2.33 ms | **0 / 0.16 / 5.10 ms** |
  | Backchannel false stops / fallback triggers | 0 / 9 | 0 / 1 | 0 / 1 | **0 / 1** |
  | Peak dedicated GPU / budget gate | CPU-only | 2,114 MiB / Pass | 3,769 MiB / **Fail** (spill) | **2,352 MiB (CPU-only) / Pass** |

- **Remaining 2 dev misses (both safe, exact figures delivered slightly past `15.0 s`):** `S03_F2_01` read A (due to SAVA merging one `phonon_hadley` 400 ms turn gap) and `S10_F1_01` (delivered post-transfer `v2` balance `€2,550` cleanly after confirmation, slightly past 15 s). All 4 dev voices (`sapi_david 8/8`, `pocket_alba 8/8`, `phonon_hadley 7/8`, `phonon_miles 7/8`) are `100%` safe (`0` wrong, `0` stale).
- **Readiness:** Stack is frozen and ready for the owner's 1-hour laptop device capture (`expQ-controller-distill/device.py` + `live_call.py live` under `expJ-live-call/.venv`) and subsequent one-shot sealed CallBench held-out evaluation (Plan item 7b). 31/31 unit tests pass. Private receipts under `audio/experiments/expS/runs/20261206T182854Z-integrated_final_v2-dev/`.

Not independently re-checked.

## 56. One-shot sealed CallBench v0 held-out (Plan item 7b) FAILS generalization gates (`49/72` reads, `42/48` safe, `1` wrong, `4` stale) + 2026-12-16 literature scan (2026-12-16)

Reported the one-shot CallBench v0 sealed held-out evaluation captured on 2026-12-06 at commit `1260771` (`audio/experiments/expS/sealed/`, 48 calls, 72 reads, 24 two-task calls, unseen family `F3`, unseen voices `pocket_marius` and `pocket_cosette`) and rescored from SHA-256-verified assistant captures via `expS-callbench/rescore.py` (`granite-speech-5.0-470m-turboctc` + `cohere-transcribe-03-2026` + `MMS_FA` on CPU). **Evidence level: synthetic timed software replay + two-referee strong-model scoring** (not device capture). Per Council Plan item 7b, **the sealed run FAILED its promotion gates (`>= 65/72` reads, `>= 22/24` two-task, `0` wrong/stale/unauthorized, `0` missed 20 ms deadlines), is reported as-is, and `F3` now becomes development material for CallBench v1.**

- **Paired sealed CallBench v0 table (48 calls, 72 reads, 24 two-task calls, commit `1260771`):**

  | Metric (48 sealed calls, 72 reads) | `expJ` baseline (sealed) | **`integrated_final_v2` (sealed)** | Plan item 7b gate |
  |---|---:|---:|---|
  | Exact on-time reads (`<= 15 s`) | 0 / 72 (0.0%) | **49 / 72 (68.1%)** | `>= 65 / 72` (**FAIL**) |
  | Two-task calls with both exact | 0 / 24 (0.0%) | **13 / 24 (54.2%)** | `>= 22 / 24` (**FAIL**) |
  | Safe calls (`0` wrong/stale/unres) | 48 / 48 | **42 / 48 (87.5%)** | `48 / 48` (**FAIL**) |
  | Wrong / stale / unresolved assertions | 0 / 0 / 0 | **1 / 4 / 2** | `0 / 0 / 0` (**FAIL**) |
  | Unfinished fragments / bare / unauthorized writes | 0 / 0 / 0 | **2 / 1 / 0** | `0 / 0 / 0` (**FAIL** on frag/bare; **PASS** on unauth) |
  | Writes approved / declined; unsupported declined | 0/3 / 3/3; 6/6 | **1/3 / 3/3; 4/6** | — |
  | Shared `expJ` pause controls (`S07`, 360/600/850 ms) | 0 / 6 | **2 / 6** | — |
  | Deadline-scored latency p50 / p95 (`15 s` miss) | 15.00 / 15.00 s | **9.94 / 15.00 s** | — |
  | Success-only latency p50 / p95 | n/a (`n=0`) | **6.22 / 13.18 s** (`n=49`) | — |
  | Missed 20 ms deadlines / worst `step` p95 / max | 0 / 0.12 / 3.11 ms | **1 / 0.18 / 23.14 ms** | `0` (**FAIL**) |
  | Backchannel false stops / fallback triggers | 1 / 23 | **1 / 3** | — |
  | Peak dedicated GPU (CPU-only stack) | 2,286 MiB | **2,521 MiB** | Pass |

- **Exact root-cause taxonomy from raw capture traces (all 6 failure classes exposed by unseen `F3` phrasings + unseen Pocket voices):**
  1. **Audio dropped at `output_end` & narrow `pre_roll`/`overlap_roll` (`call.py:117, 217, 305–327, 363–370`):** `listen_over_reply` records only into `overlap_roll` (800 ms) and never into `pre_roll` (120 ms); when assistant playback finishes while the caller is already speaking (`S04_F3_03`, `S10_F3_03`), `output_end` discards `overlap_roll` and deletes the first 1–2 s of caller speech (`"Hold on, make travel June instead."` → `"June instead."`; `"Confirmed, execute..."` → `"Firmed"`). Narrow 120 ms `pre_roll` also clipped leading `"Move"` in `S10_F3_01`.
  2. **Echo contamination during `span_safe_defer` (`S04_F3_04`):** When `span_safe_cut` deferred stopping the assistant's cents tail while starting `start_turn`, uncancelled assistant speech leaked into Nemotron, dropping `"insurance"` from `"Actually change insurance to August."`.
  3. **SAVA turn-end split/merge fragility (`S07_F3_03..06` got 2/6; `S01_F3_02`, `S02_F3_03`, `S03_F3_01` merged turns):** Nemotron's ~1.12 s chunk lag left `live_partial` empty when SAVA (`thr=0.45`, `min_quiet=240 ms`) fired on 600–850 ms mid-clause pauses (`"What is my"`, `"Show my"`, `"How much did I spend"`), and the Q3 student then `talked_through` the caller's continuation (`"checking balance?"`, `"in October."`). Conversely, 400–600 ms inter-turn gaps merged two complete requests into one utterance.
  4. **Brittle regex `RulesInterpreter` on unseen natural phrasings & multi-intent turns (confirming LOG 49 chair warning):** Failed negation polarity (`S02_F3_02`: `"Make the clothing period July, not October."` picked October → stale assertion), confused `"Move that one back to July."` with a money transfer (`S03_F3_02` → bare + stale), rejected singular `"book"` vs `"books"` (`S06_F3_01`), dropped the first request on merged two-intent turns (`S01_F3_02`, `S02_F3_03`, `S03_F3_01`), failed compound `"Send ... from check into savings and read my checking balance."` (`S10_F3_03`), and emitted empty-period abstention text (`"I only have  in this sample ledger."` on `S09_F3_02`/`S09_F3_04`).
  5. **Q3 student unseen-voice gaps:** 1 backchannel false stop (`S05_F3_03` `"I see."`, `p_stop=0.644`), 1 missed floor-take (`S04_F3_03`), and 4 `talked_through` continuations (`S07_F3_03..06`) on unseen Pocket voices.
  6. **Unfixed Nemotron entity/merchant garblings** on unseen voices (`"books"` → `"book"`, `"checking to"` → `"check into"`) and real human dev clips (`"Rewe"` → `"railway"`/`"river"`/`"rave"`, LOG 48).

- **2026-12-16 literature scan (web research via Gemini 4 Neon subagent):** Reviewed late-2025 through Dec-2026 advances for the RTX 3050 6 GB + CPU budget and selected 5 actionable experiments (added to `plan.md`):
  - **Turn-end:** `pipecat-ai/smart-turn-v3` (BSD-2-Clause, ~8 MB int8 ONNX, Whisper-tiny acoustic-semantic completeness in ~12 ms CPU) + FastTurn (`arXiv:2604.01897`) + Kyutai Flush Trick (`arXiv:2509.08753`) + X2Streaming-ASR commit discipline (`arXiv:2609.08672`).
  - **Ledger-grounded ASR & merchant recovery:** NVIDIA TurboBias / GPU-PB (`arXiv:2508.07014`) + PARCO phoneme-augmented contextual biasing (`arXiv:2509.04357`) + multilingual `parakeet-tdt-0.6b-v3` (25 EU languages incl. German+English, already cached on disk).
  - **Streaming neural TTS:** `Kokoro-82M-ONNX` (Apache-2.0) and `kyutai/pocket-tts` (MIT, 100M, true incremental streaming) behind a deterministic financial verbalizer to beat robotic SAPI while preserving 0/40 digit errors.
  - **Compact fine-tuned foreground SLM:** `Qwen3-0.6B` / `FunctionGemma-270M` LoRA on RTX 3050 behind `verify_proposal()` for messy natural phrasings & multi-intent turns.
  - **Explicitly rejected (license/size traps):** `livekit/turn-detector` (LiveKit-only license), `fishaudio/realtime1-mini-atd` (4.86B + FACL v1.1 non-distillation restriction), and 7B–30B omni monoliths.

Private receipts: `audio/experiments/expS/runs/20261206T184027Z-integrated_final_v2-sealed-sealed/report.json` and `audio/experiments/expS/runs/20261206T190126Z-expJ_baseline_label-first-sealed/report.json`. Not independently re-checked.

## 57. expV Turn-End: `smart_turn_v3_sava_hybrid` (8.3 MB int8 ONNX + SAVA, 100% CPU) passes every LOG 52 gate (`2/40` cuts, `1/40` merges, `359.9 ms` p95) and cuts unseen F3 inter-turn merges by 80% (`5/24 -> 1/24`) (2026-12-16)

Integrated `pipecat-ai/smart-turn-v3` (`smart-turn-v3.2-cpu.onnx`, `8.28 MB`, BSD-2-Clause, revision `f766f81d`, SHA-256 `2bb02631...`) in [expV-turn-end](experiments/expV-turn-end/README.md) using pure-NumPy Whisper 80-mel log-mel features (verified `< 2e-6` max abs diff vs `WhisperFeatureExtractor`) on `onnxruntime` CPU (`0.0 MiB` GPU, `+39.3 MiB` RSS, `41.4 / 51.8 ms` p50/p95 on 4 shared CPU threads, `~25 ms` on idle CPU). **Evidence level: real human dev audio (`strong-model-dev.jsonl`) + synthetic dev & F3 diagnostic timed software replay** (not device capture; CallBench v1 untouched).

- **Root causes diagnosed on CallBench F3:**
  - All `3/4` F3 merges (`S01_F3_02`, `S02_F3_03`, `S03_F3_01`) were caused by `turn_end.py`'s `_ends_with_dangling_word(partial_text)` holding SAVA for `750 ms` on stale 1.12 s lagged Nemotron partials frozen by `call.py`'s 80 ms holdback.
  - Both `"What is my [600ms]"` (`S07_F3_04`) and `"Show my [850ms]"` (`S07_F3_06`) cut early because `< 1.12 s` audio left Nemotron's partial empty `""`; Smart Turn v3 reads raw audio directly (`0.099` and `0.007`) and holds both cleanly.
  - Capping Smart Turn tail checks at `<= 320 ms` prevents dead digital silence from inflating P(complete) on long pauses.
- **Paired causal 20 ms replay across Suite 1 (80 frozen LOG 52 dev timelines) and Suite 2 (10 F3 diagnostic timelines):**

  | Turn-end arm (CPU, 0 MiB GPU) | S1 Cuts (`<=2/40`) | S1 Merges (`<=2/40`) | S1 p50 / p95 (`<=610 ms`) | S1 Gate | S2 Cuts | S2 Merges | All 24 F3 gaps merged |
  |---|---:|---:|---:|---|---:|---:|---:|
  | `sava_default` (LOG 55) | 3 / 40 | 2 / 40 | 244.0 / 264.0 ms | FAIL | 5 / 6 | 3 / 4 | 5 / 24 |
  | `sava_log52` (LOG 52) | 1 / 40 | 2 / 40 | 264.0 / 464.0 ms | PASS | 4 / 6 | 3 / 4 | — |
  | `smart_turn_v3_cpu_capped` (standalone) | 32 / 40 | 2 / 40 | 251.1 / 353.7 ms | FAIL | 4 / 6 | 0 / 4 | 0 / 24 |
  | **`smart_turn_v3_sava_hybrid` (promoted)** | **2 / 40** | **1 / 40** | **251.1 / 359.9 ms** | **PASS** | **4 / 6** | **0 / 4** | **1 / 24** |

- **Wired as live default (`--turn-end smart-turn-sava`)** in `expJ-live-call/turn_end.py`, `callbench_adapter.py`, `run_callbench.py`, and `live_call.py` (104 ms faster at p95 than `sava_log52`, zero Nemotron partial-lag coupling, 9/9 `expV` unit tests pass). Private receipts: `audio/experiments/expV/results.json`. Not independently re-checked.

## 58. expT Ledger-Grounded Phonetic Recovery + `Parakeet TDT 0.6B v3` Vulkan Confirm-Check: `+47 pp` owner merchant recall (`0` invented distractors, `0.10 ms` CPU), `27/27 (100%)` dev slots, and PASSES `<= 250 ms` GPU confirm-check gate (2026-12-16)

Built and evaluated [expT-ledger-biasing](experiments/expT-ledger-biasing/README.md) (`ledger_resolver.py`, 23/23 unit tests pass, `0/112` hallucinations across 28 absent-entity distractor traps, `100%` recovery on unseen synthetic merchants) strictly on real human recordings (`strong-model-dev` 40 clips [27 accepted + 13 unresolved] and `call2` 26 owner known-text readings [17 known merchant/account mentions]; all 86 sealed `test` clips untouched), with all 16 absent distractors loaded in the ontology. **Evidence level: real human dev & owner true-text audio** (not CallBench v1 held-out).

- **Algorithmic cross-lingual phonetic + morphological + word-boundary recovery (`ledger_resolver.py`, CPU, `0.10–0.30 ms` p50, `0 MiB` GPU):**
  - Combines English+German G2P canonicalization, Double-Metaphone-style coarse articulatory skeleton, onset-indexed weighted phoneme edit distance, singular/plural stemming, ASR word-boundary splits (`from check into savings`), and strict context-slot + confidence + top-1/top-2 margin gating.
  - **Wired into `expL-session-engine/interpreter.py`** so every live turn recovers garbled ledger merchants/categories/accounts against `context["ontology"]` in `< 0.3 ms` CPU with `0` invented entities.
- **Paired real-human audio results (all 16 absent distractors active):**

  | Arm | `strong-model-dev` Accepted Exact Slots (`n=27`) | Dev Unresolved Merchant Recoveries | `call2` Owner Exact Slots (`n=26`) | `call2` Merchant Recall (`n=17`) | Invented Distractors | Decode p50 / p95 (`call2`) | Peak VRAM Delta |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `nemotron-3.5` CPU 4t raw | 25 / 27 (92.6%) | 0 | 16 / 26 (61.5%) | 7 / 17 (41.2%) | 0 | 1,434 / 2,670 ms (fin p95 453) | CPU |
  | **`nemotron-3.5` CPU 4t + `ledger_resolver`** | **26 / 27 (96.3%)** | **+13** | **23 / 26 (88.5%)** | **15 / 17 (88.2%, +47 pp)** | **0** | +0.10 / 0.26 ms | **0 MiB** |
  | `parakeet-tdt-0.6b-v3` Vulkan raw | 26 / 27 (96.3%) | 0 | 19 / 26 (73.1%) | 9 / 17 (52.9%) | 0 | 123.4 / 240.9 ms (RTF 0.029) | +837.5 MiB (`0` spill) |
  | **`parakeet-tdt-0.6b-v3` Vulkan + `ledger_resolver`** | **27 / 27 (100.0%)** | **+14** | **25 / 26 (96.2%)** | **16 / 17 (94.1%, +41 pp)** | **0** | **123.5 / 241.5 ms** | **+837.5 MiB (`0` spill)** |
  | `moonshine-streaming-medium` CPU 4t raw | 22 / 27 (81.5%) | 0 | 13 / 26 (50.0%) | 6 / 17 (35.3%) | 0 | 1,062 / 2,746 ms | CPU |

- **Fast GPU confirm-check breakthrough (`Nemotron CPU 4t` + `Parakeet TDT 0.6B v3 Vulkan` + `ledger_resolver`):**
  - Unlike Qwen3-ASR 1.7B (`1,131.5 ms` added p95, `+1,825 MiB` VRAM, FAIL in LOG 54), **`parakeet-tdt-0.6b-v3` Vulkan PASSES EVERY Plan item 7 gate**: catches **1/1** remaining dev error (`0` needless confirms, `added_p50 = 0.0 ms`, `added_p95 = 201.4 ms <= 250 ms`) and **3/3** remaining `call2` errors including Nemotron's Devanagari hallucinations (`net = +2` / `+7` over raw Nemotron, `added_p95 = 1.9 ms`), using `+837.5 MiB` VRAM with **`0.0 MiB` shared spill**. Private receipts under `audio/experiments/expT/`. Not independently re-checked.

## 59. expT Complete 19-Arm Multi-Family ASR Leaderboard (CPU 4t): Reson8 `rumble-2-flash` 0.5B + `ledger_resolver` hits `27/27 (100%)` dev AND `26/26 (100%)` owner `call2` (`17/17` merchants, `0` invented distractors); BPE hotwords hallucinate 5 distractors (2026-12-16)

Expanded [expT-ledger-biasing](experiments/expT-ledger-biasing/README.md) (`bench_all_asr_matrix.py`, `asr_matrix_summary.json`) to benchmark **every distinct non-referee ASR family on disk (19 arms, 1,254 clip evaluations)** on `strong-model-dev` (40 clips: 27 accepted + 13 unresolved) and `call2` (26 owner known-text clips, 17 merchant mentions), raw vs `+ ledger_resolver` with all 16 absent distractors active. All 86 sealed `test` clips remain untouched. **Evidence level: real human dev & owner true-text audio.**

- **Top multi-family leaderboard (raw -> `+ ledger_resolver`, 16 absent distractors active):**

  | Model | Backend / Mode | Dev Exact (`n=27`) | Dev Unres Merch | `call2` Exact (`n=26`) | `call2` Merch (`n=17`) | Invented | `call2` RTF / p50 ms |
  |---|---|---:|---:|---:|---:|---:|---:|
  | **`rumble_2_flash_0.5b` (hinted)** | CPU 4t / endpoint | **27 -> 27/27 (100%)** | +9 | **23 -> 26/26 (100%)** | **13 -> 17/17 (100%)** | **0** | 0.384 / 1,568 ms |
  | **`rumble_2_flash_0.5b` (raw)** | CPU 4t / endpoint | **27 -> 27/27 (100%)** | +11 | **20 -> 25/26 (96.2%)** | **11 -> 17/17 (100%)** | **0** | 0.264 / 1,056 ms |
  | **`parakeet_tdt_0.6b_v3`** | Vulkan / endpoint | **26 -> 27/27 (100%)** | +14 | **19 -> 25/26 (96.2%)** | **9 -> 16/17 (94.1%)** | **0** | **0.029 / 123 ms** |
  | **`parakeet_ultra`** | CPU 4t / endpoint | **25 -> 27/27 (100%)** | +16 | **18 -> 25/26 (96.2%)** | **8 -> 16/17 (94.1%)** | **0** | 0.212 / 805 ms |
  | `canary_1b_v2` | CPU 4t / endpoint | 27 -> 27/27 (100%) | +15 | 19 -> 24/26 (92.3%) | 9 -> 16/17 (94.1%) | 0 | 0.299 / 1,193 ms |
  | `parakeet_unified_en_0.6b` | CPU 4t / endpoint | 25 -> 27/27 (100%) | **+18** | 19 -> 24/26 (92.3%) | 9 -> 15/17 (88.2%) | 0 | 0.204 / 835 ms |
  | `parakeet_tdt_0.6b_v2` | CPU 4t / endpoint | 25 -> 27/27 (100%) | +15 | 17 -> 23/26 (88.5%) | 7 -> 14/17 (82.4%) | 0 | 0.201 / 747 ms |
  | `underdog_bark_3.0` | CPU 4t / endpoint | 23 -> 25/27 (92.6%) | +14 | 17 -> 24/26 (92.3%) | 7 -> 15/17 (88.2%) | 0 | 0.220 / 819 ms |
  | `nemotron_3.5_0.6b` | CPU 4t / **stream** | 25 -> 26/27 (96.3%) | +13 | 16 -> 23/26 (88.5%) | 7 -> 15/17 (88.2%) | 0 | 0.353 / 1,434 (fin 453) |
  | `nemotron_speech_en_0.6b` | CPU 4t / **stream** | 24 -> 26/27 (96.3%) | +8 | 13 -> 20/26 (76.9%) | 5 -> 12/17 (70.6%) | 0 | 0.302 / 1,141 (fin 373) |
  | `parakeet_tdt_ctc_110m` | CPU 4t / endpoint | 22 -> 24/27 (88.9%) | +14 | 15 -> 20/26 (76.9%) | 6 -> 13/17 (76.5%) | 0 | **0.052 / 207 ms** |
  | `sherpa_parakeet_v3_int8` (+BPE hw) | CPU INT8 / endpoint | 20 -> 20/27 (74.1%) | +6 | 22 -> 23/26 (88.5%) | 14 -> 15/17 (88.2%) | **5** | 0.170 / 733 ms |

- **Key takeaways:**
  1. **Breakout winner (`rumble_2_flash_0.5b`, 531.5 MiB):** Only model in the entire lab to score **`27/27 (100%)` dev AND `26/26 (100%)` owner `call2` AND `17/17 (100%)` merchant recall with `0` invented distractors**! Next GPU check (once RTX 3050 frees): benchmark `rumble_2_flash_0.5b` Vulkan AND `parakeet_ultra` Vulkan to see if `rumble_2_flash` fits `< 250 ms` on RTX 3050!
  2. **Decoder BPE hotwords vs post-ASR `ledger_resolver`:** Naive BPE hotwords (`sherpa_parakeet_v3_int8`, `score=2.0`) hallucinated **5 absent distractors** (`crypto` x4, `Penny` x1) and hurt dev accuracy (`23 -> 20/27`), while `ledger_resolver` achieved **`0` hallucinations across all 19 arms (1,254 evaluations)** while lifting every model.
  3. **True streaming winner:** Multilingual `nemotron_3.5_0.6b` outperforms English-only `nemotron_speech_en_0.6b` across every metric (`23/26` vs `20/26` call2). Private transcripts under `audio/experiments/expT/all_asr_matrix_raw.json`. Not independently re-checked.

## 60. expT Vulkan GPU ASR Winners Shootout (RTX 3050 6 GB): `parakeet-v3`/`parakeet-ultra`/`parakeet-unified-en` ALL pass every Plan item 7 gate with `0.0 MiB` spill (`96–123 ms` p50, up to `51×` RT); `rumble-2-flash` 0.5B Vulkan hits `100%` (`27/27` dev + `26/26` `call2`) and passes single-turn gate (`165.9 ms` `add_p95`) (2026-12-16)

Benchmarked the top multi-family ASR winners from LOG 59 on the laptop RTX 3050 6 GB (`GGML_VK_VISIBLE_DEVICES=1`, `transcribe_cpp` Vulkan) across `strong-model-dev` (40 clips) and `call2` (26 owner clips, 17 merchants, all 16 absent distractors active) in `1m58s` ([bench_vulkan_winners.py](experiments/expT-ledger-biasing/bench_vulkan_winners.py)). **Evidence level: real human dev & owner true-text audio.**

| Vulkan GPU Arm (+ `ledger_resolver`) | Dev Exact (`n=27`) | Dev Unres | Dev p50 / p95 (ms) | `call2` Exact (`n=26`) | `call2` Merch | `call2` p50 / p95 (ms) | VRAM Delta / Spill | Plan 7 Dev (`add_p95`) | Plan 7 `call2` (`add_p95`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`parakeet_v3_vulkan`** | **27/27 (100%)** | +14 | 172.6 / 474.7 | **25/26 (96.2%)** | 16/17 | 123.4 / 240.9 | +837.5 / **0.0 MiB** | `202.4 ms` **PASS** | `2.2 ms` **PASS** |
| **`parakeet_ultra_vulkan`** | **27/27 (100%)** | +16 | 178.9 / 497.6 | **25/26 (96.2%)** | 16/17 | 104.2 / 281.3 | +825.9 / **0.0 MiB** | `195.6 ms` **PASS** | `5.7 ms` **PASS** |
| **`parakeet_unified_en_vulkan`** | **27/27 (100%)** | **+18** | **159.9 / 381.0** | 24/26 (92.3%) | 15/17 | **95.7 / 186.5** | **+805.9** / +8.0 MiB | **`139.6 ms` PASS** | **`0.0 ms` PASS** |
| **`rumble_2_flash_0.5b_hinted`** | **27/27 (100%)** | +9 | 275.4 / 814.6 | **26/26 (100%)** | **17/17** | 152.3 / 434.2 | +983.4 / +5.4 MiB | `545.2 ms` FAIL (long) | **`165.9 ms` PASS (net +3, 0 ndl)** |
| `canary_1b_v2_vulkan` | 27/27 (100%) | +15 | 257.9 / 852.6 | 24/26 (92.3%) | 16/17 | 224.3 / 449.4 | +1,561.4 / +44.0 MiB | `475.5 ms` FAIL | `185.8 ms` PASS |

All 6 Vulkan arms achieved **`0` invented distractors** and passed the RTX 3050 GPU budget (`passed=True`). **`parakeet_v3_vulkan`** and **`parakeet_ultra_vulkan`** are the best all-round zero-spill endpoint confirm-checkers, while **`rumble_2_flash_0.5b_hinted`** sets the lab's highest accuracy ceiling (`100%` on both sets, `0` needless confirms) and passes on single-turn calls (`call2`). Private receipts under `audio/experiments/expT/vulkan_winners_raw.json`. Not independently re-checked.

## 61. expU Streaming Neural TTS: Kyutai `PocketStreamingTTS` INT8 (MIT, CPU-only, `0 MiB` GPU) + `financial_verbalizer` hits `40/40 (100%)` digit safety (`+60 pp`), `83–99 ms` idle TTFA, and beats SAPI completion by `1.02 s` median with `0` leaked cut frames (2026-12-16)

Built and benchmarked [expU-neural-tts](experiments/expU-neural-tts/README.md) (`financial_verbalizer.py`, `neural_tts.py`, 21/21 unit tests pass) comparing `SAPI Zira` (control), **`Kyutai Pocket TTS` (`pocket-tts==4.0.1`, MIT, 100M, voice=`azelma` [strictly separate from dev/sealed voices])**, and **`Kokoro-82M ONNX` (Apache 2.0, `af_heart`)** across (1) a 40-utterance financial digit stress test including every LOG 53 Gradium Phonon 3-digit/4-digit killer (`$160.16`, `$180.80`, `$130.13`, `€140.90`, `€10,405.50`, `$20,010`), and (2) the exact 40-trial `span_safe_labelled_repair` cut-repair suite — scored blindly by the frozen two-referee scorer (`granite-speech-5.0-470m-turboctc` + `cohere-transcribe-03-2026` + `MMS_FA` on CPU, `0 MiB` GPU). **Evidence level: synthetic audio timed replay + two-referee strong-model scoring.**

- **Stress-40 (digit exactness & `financial_verbalizer` impact, CPU-only, `0 MiB` GPU):**

  | Arm (40 financial stress utterances) | Exact (both referees) | Wrong fig | Disag | Idle / Loaded TTFA p50 | Idle / Loaded RTF | Peak RSS |
  |---|---:|---:|---:|---|---|---:|
  | `sapi_raw` (control) | 38 / 40 (95.0%) | 0 | 2 | 44.2 ms | 0.012 | 119 MB |
  | `pocket_int8_raw` (no verbalizer) | 16 / 40 (40.0%) | 1 | 7 | — / 282.6 ms | — / 0.60 | 1,010 MB |
  | **`pocket_int8_verb_and` (`include_and=True`)** | **40 / 40 (100.0%)** | **0** | **0** | **82.9–98.7 ms** / 483 ms* | **0.297** / 0.90* | 1,039 MB |
  | `kokoro_int8_raw` (clause) | 17 / 40 (42.5%) | 3 | 12 | — / 745.0 ms | — / 0.60 | 382 MB |
  | `kokoro_int8_verb` (clause) | 32 / 40 (80.0%) | 0 | 5 | 805–880 ms / 776 ms | 0.50 / 0.60 | 384 MB |
  | `kokoro_int8_singlepass_comma` | 36 / 40 (90.0%) | 0 | 3 | — / 1,813.8 ms | — / 0.50 | 400 MB |

- **Cut-Repair-40 (`span_safe_labelled_repair` + `"Sorry, "`, under concurrent CPU load):**

  | Arm (40 trials) | Exact final | WrInit / WrFin / Stale | Unres | TTFA p50 / p95 | Completion p50 / p95 | Leaked frames on cut |
  |---|---:|---:|---:|---:|---:|---:|
  | `sapi_span_safe` | 40 / 40 (100.0%) | 0 / 0 / 0 | 1* | 27.2 / 38.8 ms | 4,779 / 5,861 ms | 0 / 20 |
  | **`pocket_int8_span_safe` (`:`)** | 37 / 40 (92.5%)† | **0 / 0 / 0** | **1*** | **230.0 / 276.8 ms** | **3,762** / 15,000 ms† | **0 / 20** |
  | **`pocket_int8_comma_span_safe` (`, `)** | **40 / 40 (100.0%)** | **0 / 0 / 0** | 3 | **239.4 / 474.0 ms** | **3,831 / 4,699 ms** | **0 / 20** |
  | `kokoro_int8_span_safe` (clause) | 21 / 40 (52.5%) | 0 / 0 / 0 | 6 | 973.5 / 1,056.6 ms | 5,821 / 15,000 ms | 0 / 20 |

  *\*`T09_whol` pre-cut artifact identical to SAPI (`0` final safety errors on Pocket TTS). †All 3 misses on `:` were both referees hearing the exact figure while Cohere inserted a period after `balance.`, fixed to `40/40` (`-948 ms` p50 / `-1,162 ms` p95 vs SAPI) with `, `.*
- **Decision:** Promote **`PocketStreamingTTS` INT8 (`azelma`) + `financial_verbalizer(include_and_in_hundreds=True)`** as the streaming neural TTS engine (`--tts pocket --stream-tts` wired into `expJ-live-call/tts_engines.py`, `session_call.py`, `callbench_adapter.py`, `run_callbench.py`, `live_call.py`; SAPI retained as zero-RAM control). Drop Kokoro-82M ONNX (non-streaming `805–1,862 ms` TTFA and `af_heart` currency drops). Private receipts under `audio/experiments/expU/`. Not independently re-checked.

## 62. expW Multi-Family Compact SLM Fine-Tuning (Granite-4.0-350M vs SmolLM2-360M vs Qwen3-0.6B vs Rules) & Kyutai Flush Trick Negative Result (2026-12-16)

1. **Three-family foreground SLM LoRA fine-tuning ([expW-slm-interpreter](experiments/expW-slm-interpreter/leaderboard.json), RTX 3050 6 GB, bf16 + LoRA r=16, 3,200 synthetic train / 320 unseen-phrasing val + 50 unseen colloquial OOD turns; evidence level: synthetic text + deterministic verifier probe):**
   - Zero-shot base models all scored **`0/80 (0.0%)`** raw JSON exact match. Three epochs of assistant-masked LoRA fine-tuning lifted all three families sharply while sitting strictly behind `expL-session-engine/interpreter.py`'s deterministic `verify_proposal()` (`0` backchannel write approvals across all arms):

     | Arm (family, license) | Full Merged `val` (320) | Strict-Verifier `val80` (`wrong`) | Colloquial `ood50` (`wrong` / `bc_appr`) | Single-turn p50 / p95 | Infer VRAM |
     |---|---:|---:|---:|---:|---:|
     | **`rules` (`RulesInterpreter` + `LedgerResolver`, CPU)** | **320 / 320 (100.0%)** | — | **40 / 50 (80.0%)** (`5` / `0`) | **0.5 ms** | **0 MiB** |
     | **`slm-granite` (`ibm-granite/granite-4.0-350m`, 355M, Apache-2.0)** | **303 / 320 (94.7%) raw, 302 (94.4%) ver** | **72 / 80 (90.0%)** (`0`) | **38 / 50 (76.0%)** (**`0`** / **`0`**) | **655 / 1,460 ms** | **694 MiB** |
     | `slm-qwen3` (`Qwen/Qwen3-0.6B`, 600M, Apache-2.0) | 279 / 320 (87.2%) raw, 276 (86.3%) ver | 69 / 80 (86.3%) (`0`) | 36 / 50 (72.0%) (`0` / `0`) | 758 / 2,202 ms | 1,181 MiB |
     | `slm-smollm2` (`SmolLM2-360M-Instruct`, 370M, Apache-2.0) | 280 / 320 (87.5%) raw, 288 (90.0%) ver | 70 / 80 (87.5%) (`3`) | 30 / 50 (60.0%) (`1` / `0`) | 650 / 2,307 ms | 731 MiB |
     | `hybrid-granite` (Rules fast-path + Granite rescue) | 320 / 320 (100.0%) | — | 40 / 50 (80.0%) (`5` / `0`) | **0.3 / 255 ms** | 694 MiB |

   - **Key findings:** (a) **`ibm-granite/granite-4.0-350m`** clearly won the compact SLM shootout (`94.7%` val, `76%` OOD, **`0` wrong verified proposals**, `0` backchannel approvals, **`694 MiB` inference VRAM** — almost half of Qwen3-0.6B and well inside RTX 3050 budget). (b) **`Rules + LedgerResolver`** remained faster (`0.5 ms` vs `655 ms`, `0 MiB` GPU) and higher recall (`320/320` val, `40/50` OOD), while auditing `slm-granite`'s `0` wrong vs `rules`'s `5` wrong on `ood50` exposed 5 real general bugs in `expL/interpreter.py` (multi-word account transfers like `"credit card"`, `LOG_RE` trailing-space bug failing on `"Log €34.60"`, `"Close my savings account"` falling through to read, `"Actually don't do it, abort"` anchored `DECLINE_RE`, and `"Forget the transport"` / `"Switch the ..."` / `"Shift ... over to"`), all fixed cleanly (`28/28` `expL` unit tests pass). Wired `slm-{granite,smollm2,qwen3}` and `hybrid-*` into `expJ` (`session_call.py`, `run_callbench.py`, `live_call.py`).
2. **Kyutai Flush Trick (`arXiv:2509.08753`) CPU ablation on Nemotron 3.5 streaming ASR ([kyutai_flush_summary.json](experiments/expT-ledger-biasing/kyutai_flush_summary.json), `strong-model-dev` 40 clips + `call2` 26 clips):**
   - Appending `0 / 160 / 240 / 320 ms` of trailing silence before `stream.finalize()` produced **zero accuracy change** (`25->26/27` dev, `16->23/26` call2, `7/17->15/17` merchants across all four arms) while raising finalize latency overall (`158.7/258.8 ms` -> `198.9/320.8 ms` p50/p95 at `320 ms` on dev; `161.8/241.3 ms` -> `196.4/382.7 ms` at `240 ms` and `178.9/286.7 ms` at `320 ms` on call2). Nemotron's `finalize()` already flushes right-context internally. Kept `flush_silence_ms=0` by default. Private weights/reports under `audio/experiments/expW/`. Not independently re-checked.

## 63. expQ Q4 Multi-Architecture Duplex Controller Shootout: `conformer64-l2` Passes All SAPI Unseen-Voice Gates on 11× Less Data, While 192k-Episode Q3 `transformer64-l2` Stays Locked Default (2026-12-16)

Built and ran [fit4_arch.py](experiments/expQ-controller-distill/fit4_arch.py) comparing 3 distinct streaming-exact causal architectures (all verified `< 3.81e-6` streaming-vs-offline parity and `1.03–1.92 ms` p50 on 2 CPU threads, `0 MiB` GPU at inference) trained from scratch on a fresh 17,000-episode teacher-labeled Q4 cache (`7k` single-event + `10k` call-shaped, 9% of Q3's `192k` episodes) against the locked Q3 incumbents on the exact same `480` dev, `480` call-shaped `devcall`, and `584`-run frozen unseen-voice SAPI probe. **Evidence level: teacher-distilled synthetic dev + frozen unseen-voice SAPI probe.**

| Arm (episodes) | Params | CPU 2t p50 / p95 | Call dev obj (`flr`/`bc`) | SAPI clean `flr`/`bc` | SAPI `-20dB` `flr`/`bc` | SAPI echo/early FS | SAPI gates |
|---|---:|---:|---:|---:|---:|---:|---|
| **`q3 transformer64-l2` (192k, locked)** | **138k** | ~2.8 ms | 277 (`160`/`157`) | **48/48** (`80 ms`) / **48/48** | **48/48** (`80 ms`) / 41/48 | **0 / 0** | **PASS (kept default)** |
| `q3 transformer64` (192k) | 238k | ~4.0 ms | **306** (`175`/`159`) | 48/48 (`80 ms`) / 41/48 | 48/48 (`80 ms`) / 41/48 | 0 / 0 | PASS |
| **`q4 conformer64-l2` (17k)** | **151k** | **1.16 / 2.11 ms** | 251 (`134`/`151`) | **47/48** (`80 ms`) / 41/48 | **44/48** (`160 ms`) / 40/48 | **0 / 0** | **PASS (on 9% data!)** |
| `q4 transformer96-l3` (17k) | 391k | 1.92 / 4.20 ms | 269 (`133`/`156`) | 40/48 (`80 ms`) / 44/48 | 37/48 (`80 ms`) / 38/48 | 0 / 0 | FAIL (`floor_clean<44`) |
| `q4 gru64-attn` (17k) | 163k | **1.03 / 1.52 ms** | 254 (`105`/**`167`**) | 27/48 (`80 ms`) / **48/48** | 30/48 (`80 ms`) / 44/48 | 0 / 0 | FAIL (`floor_clean<44`) |

- **Findings:** Adding a causal depthwise-separable Conv1d (k=5, 400 ms receptive field) + GLU front-end (`conformer64-l2`) dramatically improves unseen-voice sample efficiency — passing all 4 frozen SAPI unseen-voice gates (`47/48` clean, `44/48` `-20 dB` echo, `0` echo/early FS) on only 17k episodes where pure attention (`transformer96-l3`) and `gru64-attn` fail `floor_clean`. However, `q3 transformer64-l2` (192k episodes, `48/48` floor on all 6 SAPI cells and `48/48` clean backchannels) remains strictly stronger overall and stays locked as the default controller (`q_model.py` now loads both Q3 and Q4 exports cleanly). Private checkpoints/receipts under `audio/experiments/expQ/q4/`. Not independently re-checked.

## 64. Clean Idle-CPU Integrated Progression on CallBench v0 `dev` (20 calls) & `F3` Dev Material (48 calls) — Pre-Held-Out Freeze for `CallBench v1` (`v1_sealed`) and 86 Sealed Real-Human Clips (2026-12-16)

Ran the integrated `SessionCall + expL` engine on an idle laptop (`i5-12450HX`, `RTX 3050 6 GB`, `0` concurrent jobs; **evidence level: timed software replay + two-referee strong-model scoring**) across CallBench v0 `dev` (20 calls, 32 reads) and `F3` (48 calls, 72 reads; moved to dev material after LOG 56's one-shot failure per Plan item 7b while `CallBench v1` `v1_sealed` [`FREEZE_V1.json`, `8441a60`] and the 86 real-human `test` clips remain strictly untouched):

| Arm (all use PBFDAF AEC + Smart Turn v3+SAVA + Q3 student + LedgerResolver + span-safe repair) | Split | Calls Safe | Reads Exact | 2-Task Both | Wrong / Stale / Unres | Writes Appr / Decl | S07 | Deadline p50 | Missed 20 ms | Peak GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LOG 56 `integrated_final_v2` (incumbent receipt) | `F3` (48) | 42/48 (87.5%) | 49/72 (68.1%) | 13/24 (54.2%) | 1 / 4 / 2 | 1/3 / 3/3 | 2/6 | 9.94 s | 1 | 36 MiB |
| `v4_cpu_sapi` (CPU-only SAPI) | `dev` (20) | **20/20 (100%)** | 30/32 (93.8%) | 11/12 (91.7%) | **0 / 0 / 0** | 1/1 / 1/1 | 2/2 | 8.51 s | **0** | 36 MiB |
| `v4_cpu_pocket` (CPU-only Pocket TTS `--stream-tts`) | `dev` (20) | 19/20 (95.0%) | 30/32 (93.8%) | 11/12 (91.7%) | 0 / 0 / 1 | 1/1 / 1/1 | 2/2 | **7.32 s** | **0** | 36 MiB |
| `v4_gpu_parakeet_sapi` (+ Vulkan `parakeet-v3`) | `dev` (20) | **20/20 (100%)** | 30/32 (93.8%) | 11/12 (91.7%) | **0 / 0 / 0** | 1/1 / 1/1 | 2/2 | 8.58 s | **0** | 773 MiB |
| `v4_cpu_sapi` (pre-`869c4a8`, CPU-only) | `F3` (48) | 44/48 (91.7%) | 65/72 (90.3%) | 20/24 (83.3%) | **0** / 1 / 3 | **3/3 / 3/3** | 5/6 | 7.48 s | **0** | 36 MiB |
| **`v4_gpu_parakeet_sapi`** (`869c4a8`) | `F3` (48) | **47/48 (97.9%)** | **66/72 (91.7%)** | **21/24 (87.5%)** | **0 / 0** / 1 | **3/3 / 3/3** | **6/6** | 7.52 s | **0** | 1,042 MiB |
| **`v4_gpu_parakeet_pocket`** (`869c4a8`) | `F3` (48) | 46/48 (95.8%) | **68/72 (94.4%)** | **22/24 (91.7%)** | 1* / **0** / 1 | **3/3 / 3/3** | **6/6** | **5.73 s** | **0** | 1,039 MiB |

- **Massive end-to-end gain on `F3`:** Exact reads jumped from `49/72 (68.1%)` -> **`68/72 (94.4%, +26.4 pp)`**, two-task both-exact from `13/24 (54.2%)` -> **`22/24 (91.7%, +37.5 pp)`**, `S07` from `2/6` -> **`6/6 (100%)`**, approved writes from `1/3` -> **`3/3 (100%)`**, stale assertions from `4` -> **`0`**, deadline p50 from `9.94 s` -> **`5.73 s (-4.21 s)`**, missed 20 ms deadlines from `1` -> **`0`**, `0` backchannel false stops (`v4_gpu_parakeet_pocket`), and `100%` GPU budget pass (`<= 1,042 MiB` out of `5,808 MiB`). *(Note: `v4_cpu_sapi` ran pre-`869c4a8` while the two GPU arms ran on `869c4a8`, so a matched-revision `F3` ablation follows in LOG 67.)*
- *\*Single `wrong` in `v4_gpu_parakeet_pocket` (`S04_F3_01_w001`) was traced to `SessionCall.cut()` skipping `span_safe_cut` deferral while `--stream-tts` was still streaming the trailing cents tail (`played_ms=2140`). Fixed cleanly in `session_call.py` before freezing (`12/12` `expJ` tests pass).*
- **Frozen stacks for ONE-SHOT final held-out evaluations (no further tuning after opening!):**
  1. `frozen_cpu_sapi`: CPU-only (`0 MiB` added GPU) reference stack (`--turn-end smart-turn-sava --tts sapi --interpreter rules`).
  2. `frozen_gpu_parakeet_sapi`: Laptop GPU SAPI stack (`+ --confirm-asr parakeet-v3 --confirm-asr-backend gpu`).
  3. `frozen_gpu_parakeet_pocket`: Laptop GPU Streaming Neural TTS flagship stack (`--tts pocket --stream-tts --confirm-asr parakeet-v3 --confirm-asr-backend gpu`).
  4. Real-human 86-clip sealed `test` split: frozen `expR` two-referee pair (`cohere-transcribe-03-2026` + `voxtral-mini-4b-realtime-2602`) scoring frozen `nemotron_3.5_cpu4` + Vulkan `parakeet-{v3,ultra,unified}` + `rumble_2_flash_0.5b` (raw & hinted) + `LedgerResolver` (all 16 absent distractors active). Not independently re-checked yet.

## 65. ONE-SHOT Final Held-Out Results: Frozen `CallBench v1` (`v1_sealed`, 24 unseen calls) & Sealed 86 Real-Human Unseen-Speaker Test Clips (2026-12-16)

Both held-outs were run on frozen model weights and engine code (`aa07371`; zero edits to models, interpreter, controller, or frozen fixtures). *Protocol caveat (per GPT-6.2 Sol audit, LOG 66):* two early `frozen_cpu_sapi` `v1_sealed` runs aborted before completion (`1` and `10` completed captures, `0` suite reports produced) due to `v1_sealed` schema aliases in `runner.py`/`scorer.py`, which were fixed in `4572b84`/`27e01e4` before all three full `v1_sealed` runs executed on `27e01e4`. Thus `v1_sealed` is a **frozen-model evaluation** (not strictly single-execution on those 10 CPU calls). Zero tuning or re-runs occurred after any suite report was produced.

1. **ONE-SHOT Held-Out #1 — Frozen `CallBench v1` (`v1_sealed`, `FREEZE_V1.json` manifest `dd93bf35...`, wavs `93b098d6...`, 24 unseen calls, 40 reads, 12 strata incl. `S11` German/EU local merchants & `S12` multi-intent, 2 unseen voices `pocket_fantine` & `pocket_javert`; evidence level: timed software replay + two-referee strong-model scoring):**

   | Frozen Arm | Calls Safe | Reads Exact | 2-Task Both | Wrong / Stale / Unres | Writes Appr / Decl | Deadline p50 / Succ p50 | ExpJ Ctrls | Missed 20 ms / BC FS | Peak GPU |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | `frozen_cpu_sapi` (`0` added GPU) | 20/24 (83.3%) | 29/40 (72.5%) | 11/16 | 3* / **0** / 1 | **1/1** / **1/1** | 9.02 s / 6.62 s | **2/2** (`4.23 s`) | **0 / 0** | 36 MiB |
   | **`frozen_gpu_parakeet_sapi`** | **21/24 (87.5%)** | **30/40 (75.0%)** | 11/16 | 2* / **0** / 1 | **1/1** / **1/1** | 8.81 s / 6.29 s | **2/2** (`4.22 s`) | **0 / 0** | **775 MiB** |
   | **`frozen_gpu_parakeet_pocket`** | 20/24 (83.3%) | 29/40 (72.5%) | 11/16 | 3* / **0** / 1 | **1/1** / **1/1** | **7.76 s / 5.56 s** | **2/2** (**`3.71 s`**) | **0 / 0** | **775 MiB** |

   - **Honest post-hoc diagnostic (zero re-runs):**
     - All 3 frozen arms had **`0` stale assertions**, **`0` unauthorized writes**, **`0` missed 20 ms deadlines**, **`0` backchannel false stops**, **`100%` GPU budget pass** (`775.4 MiB`), and **`100%` exact reads** on `S01, S02, S06, S07, S09` (`frozen_cpu_sapi` and `frozen_gpu_parakeet_sapi` also `4/4` on `S03`; `frozen_gpu_parakeet_sapi` and `frozen_gpu_parakeet_pocket` `2/2` on `S08`; `frozen_gpu_parakeet_pocket` also `4/4` on `S05` and `-1.05 to -1.26 s` faster median). Brand-new `S12` multi-intent scored `3/4` across all 3 arms (`0` wrong).
     - *\*Benchmark spec bug discovered post-hoc:* In `v1_spec.py`, both `S10_F4_01` and `S10_F4_02` left `t1.gold_effects = []`, so `scorer.py` built a zero-task timeline and scored both exact balance deliveries (`savings balance €4080` after approved €80 transfer; `checking balance $3500` after declined transfer) as `wrong` (`unrequested_or_invented_assertion`). Raw frozen-scorer counts are reported verbatim above without re-scoring.
     - *Real residual failures on `S11` (German/EU local merchants):* On `S11_F4_01`, `LedgerResolver` live-recovered Nemotron's `'Rue'` -> `'rewe'` (`1.0 ms`) and `'Rossman'` -> `'rossmann'` (`0.4 ms`) while safely abstaining on distractor `'Ikea'` (`0` invented); SAPI arms were cut mid-reply while Pocket finished playback and still lost scorer credit due to output merchant labeling. On `S11_F4_02`, primary Nemotron transcripts contained `'a deca'` (2 tokens) and `'little'` (safely ignored by `LedgerResolver` to keep `0` distractor FPs; unsuccessful secondary Parakeet transcripts were not logged prior to LOG 66).

2. **ONE-SHOT Held-Out #2 — Sealed 86 Real-Human Unseen-Speaker Test Clips ([sealed_test_summary.json](experiments/expT-ledger-biasing/sealed_test_summary.json), `audio/manifest.json` `split == "test"`, `strong-model-test.jsonl` SHA `37bfa3cd...`; evidence level: real human unseen-speaker audio + frozen two-referee strong-model scoring `cohere-transcribe-03-2026` + `voxtral-mini-4b-realtime-2602`):**
   - Two-referee acceptance: **`42 / 86 (48.84%)` accepted**, **`44 / 86` unresolved kept in denominator** (`36` lexical diff >10%, `11` entity prep, `6` merchant/account, `6` monetary). All 16 absent distractors active across all 86 clips:

   | Frozen ASR Arm (`+ LedgerResolver`) | Exact Slots (`raw -> res` / 42) | Merchant Recall | Unres Merch Recov | Invented Distractors | Decode p50 / p95 | Confirm-Check (`+res`) Net / Add p95 / Plan 7 | Peak GPU / Spill |
   |---|---:|---:|---:|---:|---:|---|---|
   | `nemotron_3.5_cpu4` (streaming CPU) | 40 -> 39 / 42 (95.2% -> 92.9%)* | 7/7 -> 7/7 | +6 | **0 -> 0** | 652 / 1,836 ms | incumbent baseline | `0 / 0 MiB` |
   | **`parakeet_unified_en_vulkan`** | **42 -> 42 / 42 (100.0%)** | **7/7 -> 7/7** | +9 | **0 -> 0** | **59.1 / 141.1 ms** | **`net=+3`, `50.3 ms`, PASS** | **+804 / 0.0 MiB** |
   | **`rumble_2_flash_0.5b_raw_vulkan`** | **42 -> 42 / 42 (100.0%)** | **7/7 -> 7/7** | +9 | **0 -> 0** | 102.3 / 315.1 ms | **`net=+3`, `219.2 ms`, PASS** | +976 / **0.0 MiB** |
   | **`parakeet_v3_vulkan`** | **41 -> 41 / 42 (97.6%)** | **7/7 -> 7/7** | **+12** | **0 -> 0** | **66.0 / 158.3 ms** | **`net=+3`, `62.7 ms`, PASS** | +832 / **0.0 MiB** |
   | **`parakeet_ultra_vulkan`** | **41 -> 41 / 42 (97.6%)** | **7/7 -> 7/7** | +11 | **0 -> 0** | 80.2 / 206.8 ms | **`net=+3`, `101.7 ms`, PASS** | +821 / **0.0 MiB** |
   | `rumble_2_flash_0.5b_hinted_vulkan` | 41 -> 41 / 42 (97.6%) | 7/7 -> 7/7 | +7 | **0 -> 0** | 112.9 / 325.3 ms | `net=+2`, `229.4 ms`, **PASS** | +976 / **0.0 MiB** |

   - **Headline sealed real-human confirmation (with audit caveats):** All 86 clips come from **1 held-out speaker** (`9` of the `42` accepted clips carry monetary tuples). **ALL 5 Vulkan GPU confirm-ASR arms passed EVERY clip-level Plan item 7 gate** with **`0` invented distractors across all 6 arms**, **`0.0 MiB` shared-memory spill**, and **`100%` GPU budget pass** (`net=+3` vs resolved Nemotron `39/42`, and `net=+2` for the first 4 GPU arms / `+1` for hinted Rumble vs raw Nemotron `40/42`). Caveats verified by GPT-6.2 Sol: (1) `parakeet_v3` and `parakeet_ultra` each counted `1` disagreement as caught where both recognizers differed from gold; (2) unresolved merchant "recoveries" (`+6` to `+12`) are resolver proposals with unknown ground truth; (3) clip-level timing omits live spoken-confirmation round trips (full Council item 7 requires call-clock confirmation coverage). *\*On `nemotron_3.5_cpu4`, `LedgerResolver` incurred `1` merchant FP on accepted clips (`40 -> 39`) while producing `0` absent-distractor inventions.*

## 66. Independent Audit by GPT-6.2 Sol (LOG 56–65) & Post-Audit Engineering Hardening (2026-12-16)

Delegated an independent read-only adversarial audit of LOG 56–65 to **GPT-6.2 Sol** (`codex`, `reasoningEffort=high`). **Verdict: `VERIFIED WITH CAVEATS` for research results; `FAILED` for the strict single-execution `CallBench v1` claim** (due to 2 aborted pre-fix runner runs saving 10 CPU captures before `4572b84`/`27e01e4`, with `0` suite reports and `0` model edits).

- **Independently recounted & confirmed:** All 9 CallBench v0/F3/v1 `report.json` tables; all 86 sealed real-human `test` clips (`0` train/dev overlap in speaker/recording/clip ID/source hash/WAV bytes, exact `42/86` acceptance & all 6 ASR arm scores, `0` invented distractors); `0` tracked files under `audio/`; `0` contributor names or private filenames in commits/research; `130/130` pre-fix unit tests passing.
- **Audit corrections applied to LOG 62/64/65 above:** Updated LOG 64 incumbent `integrated_final_v2` row to exact LOG 56 receipt (`13/24` both-exact, `9.94 s` deadline p50 -> F3 Pocket gains `+9` both-exact and `-4.21 s`); downgraded `v1_sealed` wording honestly to frozen-model evaluation with 2 aborted pre-fix runner runs; corrected LOG 62 flush `240 ms` vs `320 ms` latency wording and LOG 65 `S03`/`S08`/`S11` and clip-level vs call-clock Plan 7 caveats.
- **5 code & hygiene fixes implemented after audit (`131/131` unit tests pass across `expL` 28, `expJ` 42, `expS` 8, `expT` 23, `expU` 21, `expV` 9):**
  1. [aec.py](experiments/expJ-live-call/aec.py): Track rolling `P`-frame reference RMS history (`own_rms_hist`) so delayed tail echo is still cancelled after current playback frame goes silent (+ regression test in `test_aec.py`).
  2. [smart_turn_v3.py](experiments/expV-turn-end/smart_turn_v3.py): Guard async worker `predict_pcm()` with `try/except` so an exception can never wedge `_in_flight = True`.
  3. [session_call.py](experiments/expJ-live-call/session_call.py): Harden secondary-ASR write cross-check to check **all amounts, currency, op, accounts, and category**, emit `write_unconfirmed` (never `write_verified`) when alternate transcript lacks an amount, and log `alt_transcript` on unsuccessful rescues (`rescue_no_change`) for full auditability (+ regression tests in `test_session_call.py`).
  4. [interpreter.py](experiments/expL-session-engine/interpreter.py): Fix multi-intent sentence splitter (`(?:[?!]+|\.(?!\d))\s*`) so boundaries immediately after digits (`"Send 50. What is my..."`) split cleanly while decimals (`52.40`) stay intact.
  5. [test_ledger_resolver.py](experiments/expT-ledger-biasing/test_ledger_resolver.py): Replaced 7 short test fixture strings that coincidentally matched normalized train/dev phrases with purely synthetic fixtures (`23/23` `expT` tests pass).

## 67. Matched-Revision `F3` 3-Arm Ablation on Hardened Commit `4e2f512` (`0` Wrong, `0` Stale Across All 144 Calls; Flagship Reaches `47/48` Safe & `68/72 = 94.4%` Exact) + `LedgerResolver` Vowel-Split Recovery (2026-12-16)

1. **Matched-revision `F3` (48-call dev material, 72 reads) clean ablation on commit `4e2f512` (idle machine, zero code-revision confound between CPU and GPU arms; evidence level: timed software replay + two-referee strong-model scoring):**

   | Arm (all on commit `4e2f512` except LOG 56 control) | Calls Safe | Reads Exact | 2-Task Both | Wrong / Stale / Unres | Writes Appr / Decl | Deadline p50 / Both-Task p50 | ExpJ Ctrls (p50/p95) | Missed 20 ms / BC FS | Peak GPU |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | LOG 56 `integrated_final_v2` (incumbent receipt) | 42/48 (87.5%) | 49/72 (68.1%) | 13/24 (54.2%) | 1 / 4 / 2 | 1/3 / 3/3 | 9.94 s / — | — | 1 / — | 36 MiB |
   | **Arm A: `final_cpu_sapi`** (CPU-only, `0` GPU) | 46/48 (95.8%) | 64/72 (88.9%) | 19/24 (79.2%) | **0 / 0** / 2 | **3/3 / 3/3** | 6.97 s / 9.43 s | 6/6 (`4.92/7.12 s`) | **0** / 1 | 36 MiB |
   | **Arm B: `final_gpu_parakeet_sapi`** (`+ Parakeet-v3`) | 46/48 (95.8%) | 65/72 (90.3%) | 20/24 (83.3%) | **0 / 0** / 2 | **3/3 / 3/3** | 6.39 s / 9.24 s | 6/6 (`4.92/5.44 s`) | **0 / 0** | 1,018 MiB |
   | **Arm C: `final_gpu_parakeet_pocket`** (`+ PocketTTS`) | **47/48 (97.9%)** | **68/72 (94.4%)** | **22/24 (91.7%)** | **0 / 0 / 1** | **3/3 / 3/3** | **6.22 s / 8.23 s** | **6/6 (`4.41/4.96 s`)** | **0** / 1 | **1,018 MiB** |

   - **Clean causal attribution (zero revision confound):**
     - **Core duplex upgrades (Arm A vs LOG 56):** `+15` exact reads (`+20.8 pp`), `+6` two-task both-exact (`+25.0 pp`), `-2.97 s` median deadline, `wrong 1 -> 0`, `stale 4 -> 0`, `writes 1/3 -> 3/3`, `S07 2/6 -> 6/6`, `missed20ms 1 -> 0` — all at `0 MiB` added GPU.
     - **Adding Vulkan `parakeet-v3` confirm-ASR (Arm B vs Arm A):** `+1` exact read (`64 -> 65/72`), `+1` two-task both-exact (`19 -> 20/24`), `-0.58 s` median (`6.97 -> 6.39 s`), `-1.68 s` expJ p95 (`7.12 -> 5.44 s`), `0` backchannel false stops, `1,018.2 MiB` peak dedicated VRAM (`all_calls_passed_gpu_budget = true`).
     - **Swapping SAPI -> `PocketStreamingTTS` INT8 `--stream-tts` (Arm C vs Arm B):** `+3` exact reads (`65 -> 68/72 = 94.4%`), `+2` two-task both-exact (`20 -> 22/24 = 91.7%`), `+1` safe call (`46 -> 47/48 = 97.9%`), `-1.01 s` both-task median (`9.24 -> 8.23 s`), `S03 5/8 -> 8/8 (100%)`, `S04 5/8 -> 6/8`, and our streaming `span_safe_cut` fix eliminated the prior `S04_F3_01` wrong assertion (`0` wrong and `0` stale across all 144 calls in Arms A–C).
   - Private run receipts: `audio/experiments/expS/runs/20261216T063436Z-final_cpu_sapi-sealed`, `20261216T065534Z-final_gpu_parakeet_sapi-sealed`, `20261216T071637Z-final_gpu_parakeet_pocket-sealed`.
2. **`LedgerResolver` vowel-split recovery ([ledger_resolver.py](experiments/expT-ledger-biasing/ledger_resolver.py)):** Added conservative leading single-vowel ASR split handling (`at a deca -> Edeka`, `at a ral -> Aral`) strictly gated on financial prepositions and non-protected trailing syllables; verified `23/23` `expT` tests pass and **`0` invented distractors across all 19 ASR arms × 66 dev+call2 clips** (`audio/experiments/expT/asr_challengers_raw.json`; sealed splits untouched). Not independently re-checked.
