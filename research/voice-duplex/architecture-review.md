# Architecture review: is the modular cascade the right bet? (2026-11-26)

Scope: challenge the "speculative reflex cascade" (LOG 3, `architecture.html`) and the live-query / draft-card direction (LOG 5-16) against [plan.md](../../plan.md), using the latest open full-duplex models and ElevenLabs' published call architecture. Sources are primary (arXiv, model cards, READMEs, vendor docs). Figures marked † were read from a model-extracted summary of a truncated page and must be checked against the paper before quoting. Nothing in this file was measured by us; every claim about our system points to `LOG.md`.

## 1. Verdict

The cascade survives, but not for the reason the log gives, and not in its current form.

- **The field has converged on a foreground/background split, not on "cascade vs fused".** ElevenLabs (cascade with a learned turn-taking model), NVIDIA's frontend-backend system (fused duplex frontend plus a ReAct backend) and MOSS-Live (foreground interaction model plus background reasoning model) all separate a fast listener/talker from slow reasoning and tools. plan.md asks for exactly that, plus several concurrent tasks, which none of them document.
- **Where we are weakest is exactly where everyone else uses a learned model: the ears.** Our measured barge-in (6 of 24 missed, ~1 s to stop, LOG 2) and mid-sentence pauses (4 of 4 triggered early answers, LOG 2) are handled by plain-code rules. ElevenLabs runs a "proprietary turn-taking model" on prosody signals from its recogniser; the duplex models learn it end to end. The hand-written conductor is the part of the cascade most likely to be wrong.
- **Where the cascade clearly wins is money and hardware.** No open full-duplex model fits the 6 GB laptop GPU (§3), and the best open one with tools gets tool arguments right well under the rate a finance assistant needs. Deterministic code answering a typed card, with numbers spoken as written, has no equivalent in any duplex system found.
- **Biggest measured bottleneck is not architectural.** On the reading recording, code handles 14 of 17 with large-v3-turbo + names and 5 of 17 with Whistle (LOG 17). Recogniser choice moves outcomes more than any conductor change measured so far.

Recommended direction: **keep the cascade for content, grounding and tools; replace the rule conductor with a small learned interaction model that also hears the playback; run the reasoning side as a task manager with its own ids.** The tests in §5 decide each part, and several of them can kill it.

## 2. What the competition actually does

### 2.1 ElevenLabs Agents (commercial reference for a cascade)

| Aspect | What ElevenLabs states | Source |
|---|---|---|
| Overall | "Our conversation pipeline uses an advanced cascaded architecture rather than a fused one" | [interaction-models blog](https://elevenlabs.io/blog/interaction-models) (Jul 2026, updated Nov 2026) |
| Parts | Fine-tuned STT (Scribe v2 Realtime), any LLM or custom LLM, low-latency TTS (Eleven v4 Turbo / v3 Conversational / Flash v2.5), "a proprietary turn-taking model that handles conversation timing" | [overview docs](https://elevenlabs.io/docs/eleven-agents/overview), [expressive mode](https://elevenlabs.io/docs/eleven-agents/customization/voice/expressive-mode) |
| Turn-taking input | Uses "real-time signals from Scribe v2 Realtime", including prosody (pitch, pacing) | expressive mode docs |
| Speculative LLM start | "Speculative turn starts the language model's reply before the agent is sure the caller has finished, which cuts latency but can also raise LLM costs" | [what-is-turn-taking blog](https://elevenlabs.io/blog/what-is-turn-taking) (Oct 2026) |
| Early TTS | Starts speaking "after receiving enough words and a comma from the language model" | [conversation flow docs](https://elevenlabs.io/docs/eleven-agents/customization/conversation-flow) |
| Knobs | `turn_eagerness` eager / normal / patient; `turn_timeout` 1-30 s; `soft_timeout_config` (filler "Hhmmmm...yeah." after 0.5-8 s, optionally LLM-written from the last 4 messages) | conversation flow docs |
| Backchannels | Ignore terms ("okay", "mm-hmm") "pass through without triggering a full interruption" | what-is-turn-taking blog |
| Barge-in | Kill signal "in under 200 ms" (claimed, no method) | what-is-turn-taking blog |
| Tools | Webhook, client, MCP, system tools; client tools can be fire-and-forget; per-tool interruption modes `allow`, `disable_during_tool`, `disable_during_tool_and_turn`; tool-call sounds; "pre-tool speech" only by prompting | [tools docs](https://elevenlabs.io/docs/eleven-agents/customization/tools) |
| Realtime models | `eleven_realtime_v1_mini` / `_max`; ElevenLabs classes these as "Advanced Cascaded", not fused; they take over LLM, TTS and ASR choice | [realtime models docs](https://elevenlabs.io/docs/eleven-agents/customization/realtime-models), [cascaded-vs-fused blog](https://elevenlabs.io/blog/cascaded-vs-fused-models) (Mar 2026) |
| Numbers | STT ~150 ms, TTS < 75 ms, 142 ms median request-to-audible TTS, end to end "under a second depending on configuration" | interaction-models blog; all vendor claims, no method, no false-interruption rates |

Their own case against fused models: fused systems give "limited ability to enforce guardrails, swap individual components, or inspect intermediate outputs" and lock you to "lighter-weight cores". Their admitted cost of a cascade: it "loses prosodic cues", which they recover by having the recogniser expose prosody to the turn model.

What this means for us:
- Our design already has most of it (speculative start, filler, backchannel rule, early TTS). The real differences are: (1) **their turn decision is a learned model on recogniser-internal prosody; ours is Smart Turn plus code**; (2) they expose eagerness as a product knob, we hard-code thresholds; (3) per-tool interruption policy is a first-class setting, which maps directly onto plan.md's "interrupting speech must not cancel unrelated work".
- Not documented by ElevenLabs: what happens to the LLM context when the user interrupts (truncation to what was heard), concurrent long-running tasks, and grounding of spoken numbers. These are where Moneo can be better, and this review found no matched public evaluation of all three.

### 2.2 Open full-duplex models (state on 2026-11-26)

| System | Size / hardware | Interaction quality | Reasoning / tools | Fits our laptop? |
|---|---|---|---|---|
| NVIDIA NemotronLabs VoiceChat ([arXiv 2609.21967](https://arxiv.org/abs/2609.21967), [HF](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)) | 11B (600M FastConformer + Nemotron-Nano-9B-v2 + 977M TTS); one H100 80 GB, 4 streams at p95 118 ms per 160 ms chunk | FDB 1.0 pause TOR 15.3 synthetic / 25.5 CANDOR (best open); smooth-turn 448 ms, interruption 480 ms; FDB 1.5 backchannel resume 93% | VoiceBench 55.1; FDB 3 tool selection F1 82.5, argument accuracy 42.2†; "barge-in is currently unavailable while a tool is executing"; ≤ 5 tools per session; 2 min audio context | No |
| NVIDIA frontend-backend tool calls ([arXiv 2609.19334](https://arxiv.org/abs/2609.19334)) | Duplex frontend (Parakeet 600M + Nemotron-Nano-9B) delegates to a LangGraph backend (Qwen 7B to 235B) | Filler at 0.72-0.8 s; but median turn latency 2.80-3.14 s on tool turns; FDB 1 pause TOR got worse (53.2 → 68.2) | FDB 3 with 235B backend: tool acc 71.7, arg acc 55.2, pass@1 48.0 (GPT-realtime-mini 77.4 / 58.2 / 51.0); weak on 6-8-call chains | No (GPU server) |
| OpenMOSS MOSS-Live ([GitHub](https://github.com/OpenMOSS/MOSS-Live), Nov 2026) | Size, weights, licence not stated in README | FDB 1 CANDOR response 1.14 s (self-reported) | Foreground/background with shared state; FDB 3 tool success 51.0%, tool-turn latency 2.36 s vs 1.61 s for GPT Realtime 2.1 (self-reported) | Unverified; appears hosted |
| NVIDIA PersonaPlex 7B ([HF](https://huggingface.co/nvidia/personaplex-7b-v1), Jan 2026) | Moshi-derived 7B; tested on A100 80 GB, Linux | FDB smooth-turn 0.170, interruption 0.240 (units unstated), interruption TOR 0.95, pause TOR 0.358 | No tools | No |
| Kyutai Moshi ([GitHub](https://github.com/kyutai-labs/moshi)) | 7B; 24 GB in PyTorch, int4/int8 on MLX (Mac), q8 in Rust | ~200 ms on an L4 | Weak task quality (VoiceBench ~30, LOG 1), no tools | Not on 6 GB; maybe CPU+q8, untested |
| MiniCPM-o 4.5 ([HF](https://huggingface.co/openbmb/MiniCPM-o-4_5)) | 9B; llama.cpp-omni duplex needs 12 GB GPU or M4 Max 24 GB; int4 ~11 GB | Full-duplex live streaming | General omni model, Apache-2.0 | No (2x our VRAM) |
| RUBATO ([arXiv 2610.14299](https://arxiv.org/abs/2610.14299), Meta, Oct 2026) | Gemma-4 E4B base; trained on 16 H200 | Separate clocks for real-time and thinking streams; overlapped-interruption handling 40-45% (baseline fails) | Spoken GSM8K ~49-53%; 6.5x shorter time-to-answer; tools are future work | Research only |
| DuplexCascade ([arXiv 2603.09180](https://arxiv.org/abs/2603.09180)) | Qwen2-7B LoRA with control tokens on micro-turns | FDB turn-taking avg 0.858 (MiniCPM-Duplex 0.598, Freeze-Omni 0.489) | VoiceBench 65.4, below its own plain cascade (69.7) | Not with ASR+TTS on 6 GB |
| SoulX-Duplug ([arXiv 2603.14877](https://arxiv.org/abs/2603.14877)) | Qwen3-0.6B state module on a half-duplex stack, external ASR | ~240-250 ms decisions | Only predicts turn state | **Plausibly yes** (0.6B); untested |

Benchmarks to reuse: [DuplexAct](https://arxiv.org/abs/2610.17738) (Oct 2026; 4,691 instances, 2,531 from real recordings; 14 end-to-end systems including GPT-Realtime-2.1 and Gemini 3.1 Flash Live; **no cascade evaluated**), Full-Duplex-Bench v1/1.5/3, EchoChain.

Notable from DuplexAct†: GPT-Realtime-2.1 backchannels immediately 0.2% of the time, open Raon-SpeechChat 31%. Closed products barely backchannel; ours is designed to. That is a preference question, not a given (test T7).

## 3. Challenges to the current design

Each item names the claim, the counter-evidence, and the test that settles it.

1. **"Nothing open beats GPT-Live on a laptop, so the answer is a cascade of tiny parts" (LOG 1).** True on hardware, but the conclusion skips a third option: a small learned interaction model inside the cascade (SoulX-Duplug 0.6B, DuplexCascade-style control tokens on a distilled small LM). That is what ElevenLabs runs commercially. → T1, T2.
2. **"The conductor is plain code" (`architecture.html`).** Our only measured interaction numbers come from that code and they are the worst numbers in the log: 6/24 interruptions missed, median stop 1,074-1,170 ms, ducking did not help (LOG 2, v2). Fused duplex models report 240-480 ms interruption latency with ~95-100% takeover. Code is not winning here. → T1.
3. **"First reaction 509 ms beats GPT-Live's 0.8 s" (LOG 2).** That is an acknowledgement, not an answer; p90 is 1.7 s; it is 26 simulated calls with a stand-in model and no tools; GPT-Live was never run side by side. ElevenLabs claims ~142 ms request-to-audio for its TTS stage alone. Acknowledgement-first may also feel worse than a slightly later real answer. → T5, T7.
4. **"Prosody does not matter much because Smart Turn reads audio."** Smart Turn decides end-of-turn only. Backchannel-vs-interruption and pause-vs-end from audio are untested (LOG 2 "Not tested"), and all 4 mid-sentence pauses produced early answers. ElevenLabs' stated reason for exposing recogniser prosody is exactly this gap. → T2.
5. **"Starting work early is the big latency lever."** Measured gain from starting the thinking model at the first pause is ~270 ms (LOG 2); model time to first sentence dominates. ElevenLabs flags cost. The real lever measured so far is the code fast path (0.3-0.9 s turns, LOG 10/15) and recogniser quality. Speculation should be justified by a cost-per-ms-saved number, not assumed. → T6.
6. **"Fused models cannot do money."** Mostly supported (Nemotron argument accuracy 42%†, frontend-backend arg acc 55%), but the frontend-backend design repeats backend results with "prefill-and-repeat", which could make spoken numbers exact. Our grounding advantage is untested against that. → T4.
7. **Parallel tasks and interruptions already have a public benchmark.** Joi-Bench-Task intervenes during tool execution and spoken delivery and scores obligations that remain after a request changes. The open question for Moneo is whether revision-aware subtotal reuse improves time to a correct spoken amount while preserving unrelated obligations. Compare against the same backend with endpoint-only dispatch. [Joi-Bench-Task](https://arxiv.org/abs/2611.12118) ? T3.
8. **"Tiny is better."** plan.md says no fixed size targets. The evidence agrees: Qwen3-ASR 0.6B with names beats Whistle 17 MB by 7 code-right outcomes of 17 (LOG 17). The "tiny models in tens of ms" framing in `architecture.html` should become "smallest model that passes the test".
9. **Evaluation is synthetic where it matters most.** Barge-in uses a synthetic room and synthetic voices; router test is easy (CV 72% vs test 86%); real speakers: one. Any architecture choice made now on interaction behaviour rests on simulated data. → T1 needs E2's real-microphone harness first.

## 4. Competing architectures

| # | Architecture | Best evidence for | Best evidence against | Laptop? |
|---|---|---|---|---|
| A | **Current rule cascade**: tiny STT + Smart Turn + TF-IDF router + plain-code conductor + fast-path code + cloud reasoner | Exact money, 0 wrong answers on real recordings after fixes (LOG 16-17), swappable, cheap | Ears: 25% missed interruptions, ~1 s stop; pauses; rules re-tuned per speaker | Yes |
| B | **Learned-interaction cascade** (ElevenLabs-style): same content path, but a small learned model takes recogniser features + prosody + playback state and emits listen / backchannel / duck / stop / take-turn | ElevenLabs ships it; SoulX-Duplug and DuplexCascade show learned control beats rules and fused models on turn-taking; our 1.5K-weight probe on Whistle features already got 92.7% turn accuracy (LOG 2) | Needs labelled duplex data with playback; no published false-interruption numbers from ElevenLabs | Likely (0.6B or smaller head) |
| C | **Fused duplex frontend + background agents** (NVIDIA frontend-backend, MOSS-Live) | Learned timing, natural overlap, delegates real work | 9-11B GPU frontend; tool-turn latency 2.4-3.1 s; pause handling got worse with delegation; no barge-in during tools (Nemotron) | No; remote GPU only, conflicts with plan.md's local layer |
| D | **Fused end-to-end with tools** (Nemotron VoiceChat alone) | Single model, 448 ms turns | Arg accuracy 42%†, 2 min context, ≤ 5 tools, numbers voiced by a generative model | No |
| E | **Closed realtime S2S + Moneo tools** (GPT-Live, today's call) | Works today; good timing | Per-minute cost, cloud, rephrases results, waits for end of turn (LOG 1); no credits on this laptop (LOG 12) | No |
| F | **Hosted cascade (ElevenLabs) + Moneo as custom LLM** | Production turn-taking, STT, TTS; Moneo keeps the LLM and tools ("your server runs the LLM") | Cloud audio, cost, no control over ears; still needs our grounding | No; useful as a benchmark (T5) |
| G | **Multi-clock thinking model** (RUBATO) | Thinks while talking without stalling | Research; H200 training; no tools | No |

The decision is not A versus C. It is **A versus B for the interaction layer**, and **whether the reasoning side is a single turn-based call or a task manager** (independent of A/B/C).

## 5. Falsifiable tests

Every test runs on the same data as the others, scores per speaker, and reports resource use (peak RAM, CPU %, VRAM) next to quality. "Kill" means the named claim is dropped or the named part replaced.

| ID | Question | Setup | Pass bar | Kill condition | Needs |
|---|---|---|---|---|---|
| T1 | Does a learned listener beat the rule conductor? | Same 72-event simulation (LOG 2) plus E2's real-microphone set (≥ 3 speakers, 40 interruptions, 40 backchannels, 40 echo-only). Compare: (a) policy c from LOG 2; (b) small head on recogniser features + playback reference (implicit AEC style); (c) SoulX-Duplug 0.6B as a drop-in | Best learned option catches ≥ 90% of interruptions within 400 ms with ≤ 10% false stops (E2 bar), on a laptop CPU/3050 | If (a) is within 5 points on every metric, keep code. If (b) and (c) both miss the bar, the cascade's ears are the blocker and C must be priced | E2 harness, `moneo-qa` |
| T2 | Does prosody fix mid-sentence pauses? | 40 real utterances with a ≥ 0.5 s internal pause, 40 without. Smart Turn alone vs Smart Turn + text completeness (router "incomplete") vs a learned model with prosody features | Early answers ≤ 1 in 20 paused utterances, median first sound still ≤ 600 ms | If no variant gets below 4 in 20 without pushing first sound above 1 s, adopt an eagerness knob and a patient default instead of chasing speed | Recordings from reading-script part 2 |
| T3 | Can the system run two tasks and survive barge-in? | Scripted calls: task 1 (slow, e.g. a multi-step budget question on the reasoner) running, user asks task 2 (fast path), then interrupts speech about task 2, then asks status of task 1, then cancels task 1 | 0 unrelated tasks cancelled by barge-in; ≥ 95% of results spoken with the right task named; status answers correct; cancel takes effect ≤ 1 s | If the turn-based `/api/chat` cannot do this without a rewrite, the task manager becomes the next build, ahead of ears | Moneo test backend, reasoner with tools |
| T4 | Is number grounding still a cascade advantage? | 100 money questions with known answers. Our path (code + number guard) vs a generative voice reading backend text (GPT-Live today; Nemotron frontend-backend on a rented GPU if affordable); transcribe the audio and compare digit sequences | Our wrong-number rate < 1% and at least 3x lower than the best alternative | If an alternative is ≤ 0.5% wrong when it repeats backend text, drop "grounding" as a reason to keep the cascade and decide on latency/cost alone | Audio round-trip scorer (LOG 9 step 6) |
| T5 | Is our latency actually competitive? | Same 30 scripted requests on: our local engine, today's GPT-Live call, and an ElevenLabs agent with Moneo's chat route as custom LLM (made-up data only). Measure first sound, first correct number, stop time on barge-in | Ours ≤ ElevenLabs' median time to first correct number, and within 200 ms on first sound | If ElevenLabs + Moneo beats ours by > 500 ms on time to correct number at similar wrong-number rate, the local engine is a cost/privacy feature, not a quality one, and the roadmap should say so | ElevenLabs trial, `moneo-qa` data; owner approval for any paid or cloud call |
| T6 | Is speculation worth its cost? | Log every speculative reasoner call and prefetch for 50 calls | ≥ 300 ms median gain in time to answer per 1.5x tokens spent, and 0 speculative side effects | If gain < 150 ms, start the reasoner only at end of turn and keep only read-only prefetch | Real tools on the reasoner |
| T7 | Do users want acknowledgements and backchannels? | Paired clips: ack-first ("let me check…" at 0.5 s, answer at 2.2 s) vs answer-only at 1.5 s; with and without our backchannels while the user talks. ~12 listeners, blind | Ack-first preferred ≥ 60% when the answer arrives > 1.5 s later | If not preferred, drop the phrase bank and acknowledgement path and spend the effort on time-to-answer | Clip generator, listeners |
| T8 | Is the recogniser the binding constraint? | Real-recording scoreboard (work package A) with each recogniser behind the same editors and conductor | Already partly answered: reference transcript 14/17 vs Whistle 5/17 (LOG 17) | If a recogniser swap moves code-right more than any conductor or editor change across 5 speakers, recogniser work stays first in the queue | Work package A |
| T9 | Can a fused model run locally at all? | Moshi q8 (Rust/Candle) or MiniCPM-o int4 via llama.cpp on this laptop, CPU offload | Real-time factor < 1 with ≤ 300 ms turn latency | Expected to fail; if it fails, architectures C/D/G are server-only and are judged by T4/T5 only | A few hours of setup |

Order: T8 and T1 first (they move the most and reuse existing harnesses), T3 in parallel (design work, plan.md's least-covered goal), then T4/T5 when there is budget, T7 before polishing the phrase bank.

## 6. Changes this implies for the docs

- `architecture.html` "Conductor: plain code" should become "interaction model (rules now, learned candidate under T1)".
- LOG 1's conclusion should mention learned interaction layers inside cascades (ElevenLabs, SoulX-Duplug, DuplexCascade) as the third option it skipped.
- The roadmap needs a task-manager package for plan.md's concurrent sessions (T3); no current work package covers it.
- Quote "509 ms" only as time to acknowledgement, with p90 and "simulated, no tools".

## 7. Not checked

- FLM-Audio, Lychee-FD, Raon-SpeechChat sizes and licences; MOSS-Live weights, size and licence; Kyutai STT/TTS (delayed-streams-modeling) as a cascade part.
- ElevenLabs' context handling on interruption and its real false-interruption rates (not published).
- Figures marked † (DuplexAct per-model numbers, RUBATO table values) beyond the abstracts.
