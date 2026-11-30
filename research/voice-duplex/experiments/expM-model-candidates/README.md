# ExpM · Model and mechanism candidates (checked 2026-11-29)

Every slot is open. This page records what each candidate's own card or abstract says, what that could change in our engine, and the cheapest experiment that would decide. All numbers are author-reported on their own setups unless a subdirectory below reports a local run. Six arXiv entries were read at the abstract level only.

Local runs: [streaming-asr/](streaming-asr/) (streaming recognizers on train and dev recordings) and [turn-taking/](turn-taking/) (turn-end and backchannel detectors on the expF boundary timelines and synthetic overlaps).

## Recognition

| Candidate | What the source says | Why it matters here | Decisive local test |
|---|---|---|---|
| Parakeet Unified EN 0.6B (NVIDIA) | FastConformer-RNNT, buffered streaming (left context recomputed), 160 ms–2.08 s latency; WER 5.91 offline, 6.52 at 0.56 s, 8.44 at 0.16 s | Offline export was 1.5× faster than Whisper base on our corpus (LOG 29). Encoder states are reusable by heads | Chunked streaming on the corpus; stability and time to a stable amount |
| Nemotron Labs Unified ASR 0.6B | Same family, initialized from TDT v3, 25 languages, offline 4.68 / 0.16 s 7.87 (English) | Multilingual owner requirement; NeMo/Linux only | Needs a CPU or ONNX export before a Windows test |
| Parakeet Redux | 1.58-bit ternary TDT v3 encoder, 178 MB, 113× real time on 8 EPYC cores; WER 6.55 vs 6.26; offline only; VAD head on the subsampler | Cheapest high-quality offline pass; DEVL-style final verification candidate | Final-pass WER and amount agreement versus int8 Parakeet on dev, CPU time |
| Parakeet Ultra | Post-trained TDT v3, WER 5.80; GPU numbers only | Accuracy ceiling for the Parakeet family | Same dev comparison on the 6 GB GPU |
| Phonon 2.5 English (Fermion) | TDT v3 derivative, WER 4.82, CPU engine, word timings | Highest card accuracy among small local models | Dev accuracy proxy and CPU speed |
| TranscribePsy | TDT v3 pruned to 254M and distilled; GGUF/Core ML; streaming in progress | Evidence that pruning plus distillation keeps quality | Later: EU variants for non-English owners |
| Earlybird 29M | Predictive streaming: trained on mid-word cuts, emits each word ~90 ms before it ends plus a guess of the next two, calibrated confidence | Prediction plus confidence is exactly what speculative dispatch needs | Run if weights load; time to a correct amount and confidence calibration on amounts |
| SpeedASR 65M | Offline Zipformer transducer, 7.38 leaderboard WER; Linux CUDA stack | Small, but no streaming and hard to run here | Deprioritized |
| Rumble-2-Flash | Qwen3-ASR 0.6B fine-tune, digits/filler/verbatim switches, WER 6.60 | Filler retention may preserve correction cues ("no, actually") | Filler on/off on correction clips; amount and cue recovery |
| Marimba | Typed decision heads on frozen Qwen3-ASR 0.6B features: term presence (layer heads), turn end (layer 18), speaker change (layer 12) | Validates the shared-encoder, many-heads design we are testing in expK | Turn-end readout versus SAVA on the boundary timelines |

## Turn taking, isolation, codec, synthesis

| Candidate | What the source says | Decisive local test |
|---|---|---|
| SAVA (Inworld) | 25.5M Mamba-2/attention, 40 ms frames, speech and turn-end probabilities, 3.8 ms/frame on M3 CPU, Apache-2.0 | 600 ms within- versus between-request gaps that both silence gates failed (LOG 30) |
| Pipecat backchannel detector | 0.7–1M conv+GRU, 40 ms chunks, conditioned on assistant playback timing; 82–83% interruptions caught within 700 ms on held-out replays, 0.3 ms CPU | Backchannels versus floor-takes over playback; feeds expL's `barge` switch |
| RightNow Duplex v0 controller (checked 2026-11-30) | 38.7M student encoder distilled from Step-Audio R1.1 plus an 89M causal controller over mic and clean assistant-output channels, 80 ms frames, Apache-2.0 with training and data-generation code. Authors: backchannel ignored 871/989, interruption caught 507/566, START too weak to use | Local run in [turn-taking/](turn-taking/) Part 3: no echo false stops at any level; no turn-end discrimination; real time on the laptop: 40–52 ms per 80 ms step on 4 CPU threads, 24 ms on the RTX 3050 |
| Speech model asked "has the caller finished?" (RightNow) | At 240 ms of silence, Step-Audio R1.1 (33B) gets the audio with a yes/no prompt; one prefill, about 0.15 s. Authors: 98/100 clean turns against 96 for a fixed 640 ms silence | Text form with a local LM on streaming partials, on the expF and continuous fixtures |
| Qwen-Audio-3.1-Live (Alibaba, 2026-11-30 announcement) | Hosted full-duplex model with interleaved user and assistant streams, barge-in and false-stop correction, tool calls during speech, and a pluggable backend agent. No weights, sizes, latency or benchmarks; model page 404 | Whole-call comparator alongside GPT-Realtime-2.1 and Gemini Live once API access exists |
| Voice Isolator (Inworld) | 58M causal band-split model, 63 ms algorithmic latency, 48 kHz, no echo reference input | Real-call noise; must be paired with echo cancellation |
| Liquid Codec | 74M causal codec, 12.5 Hz, 12 tokens/frame, encode RTF 0.003 on one M4 thread | Native duplex streams later; not on the critical path now |
| Small CPU TTS benchmark (2026-11-27) | 26 models on a 16-vCPU EPYC: Phonon 31m 82 ms first audio, WER 1.6%, UTMOS 4.43; PiVo-1.4M 5 ms, WER 2.4%, UTMOS 4.36; kale-tts-1-nano 133 ms, WER 1.6% | Figure-span-aware interruption and money intelligibility with Phonon 31m and PiVo against SAPI in expJ |

## Mechanisms from the duplex literature

| Source | Mechanism | Where it lands |
|---|---|---|
| SADAIR | Separate floor, generation, playback and task tracks; per-render-block grant check; revision fence with per-dispatch attempt IDs; suspend-and-resume on false interruptions | Implemented in expL's fence and gate. Suspend-and-resume is next |
| Heartbeat Thinking | New input starts new reasoning calls; in-flight work runs on; a shared record of completed results feeds later calls | expL keeps late results for resume; a shared record across tasks is next |
| Duopra | Front end decides whether and what to request; backend decides how; one self-contained request schema for tools and delegation | `protocol.Request` (text plus optional slots) |
| Decode Early, Verify Late | Drafts during speech, one verification pass at the endpoint; finals 95–100% identical to offline | Streaming partials plus a Redux/Parakeet offline verify pass |
| Speculative Listening | Draft the next chunk assuming silence, keep a runner-up branch, verify on arrival | Model-internal; relevant if we adopt a native duplex model |
| An LLM Is All You Need; DuplexCascade | Turn control as tokens in the text stream, constrained by a state machine | Lexical turn control alternative to acoustic detectors |
| Joi-Bench-Task | Timed interventions during execution and delivery; agents omit ≥23% of information after interruptions | expL's no-redeliver control reproduces this failure (58% missed) |
| MOSS-Live | Foreground interaction model plus background model sharing task state; no code released | Architecture reference only |

## Newer and alternative candidates from an independent search

Verified at the primary source unless marked. None has been run locally.

| Candidate | Date | Mechanism and author-reported result | Fit |
|---|---|---|---|
| [Qwen-Audio-Agent](https://arxiv.org/abs/2609.25195) | 2026-09-21 | Frontend delegates via a `spawn_thinking` call; runtime separates speech interruption from task cancellation and completion from delivery. 91.0% task success versus 72.4% direct tools, 80.6% all-delegated (in-house, 134 cases) | Closest published design to expL; no code |
| [Frontend-backend tool calls for full-duplex models](https://arxiv.org/abs/2609.19334) | 2026-09-16 | Delegation token plus streaming ASR to a text backend; 92–97% tool-call recall | Same split, model-internal |
| [turn-1-mini](https://github.com/P99Lab/turn-1-mini) | Oct 2026 | 6.1M causal encoder with end-of-turn and interruption heads, 160 ms steps; dev-set interruption recall 0.986 at 0.041 FPR, 562 ms | CPU-plausible; license not stated; not playback-conditioned |
| [VoxTurn](https://arxiv.org/abs/2610.21150) | 2026-10-15 | Speech LLM scores turn options in one pass; 11.5% English false cut-offs at a 300 ms budget | 0.8B, release link not found |
| [Window likelihood for interruptions and backchannels](https://arxiv.org/abs/2610.35581) | 2026-10-26 | Training objective integrating over stop decisions | Training reference only |
| [LocalVQE](https://github.com/localai-org/LocalVQE) | undated | Streaming AEC plus noise suppression with far-end reference; 203K-parameter hybrid at 18.6× real time on 4 Ryzen threads; Apache-2.0, GGUF weights | Echo cancellation slot for expJ live calls; double-talk unverified |
| [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | 2026-06-04 | Cache-aware FastConformer-RNNT, 80–1120 ms chunks; a community ONNX port claims 3.8× real time on CPU (unverified) | Cache-aware alternative to buffered Parakeet; weights are local |
| [Stateful inference for streaming ASR](https://arxiv.org/abs/2608.22101) | 2026-08-22 | Carry recognizer state across turns; 15–21% lower utterance-onset WER | Cheap test on our turn starts |
| [Compact on-device streaming ASR](https://arxiv.org/html/2604.14493v1) | 2026-04 (date from listing) | int4 Nemotron Speech, 8.20% streaming WER at 0.56 s, under 1 GB, faster than real time on CPU | Quantization route for the streaming slot |
| [APEX-Voice](https://arxiv.org/abs/2609.34973) | 2026-09-28 | 120 stateful voice workflows; no agent above 25% Pass@1 | Benchmark reference |

The search found no assistant-playback-conditioned turn detector beyond the Pipecat backchannel model's timing inputs, and nothing new in Oct–Nov for small incrementally decoded TTS.
