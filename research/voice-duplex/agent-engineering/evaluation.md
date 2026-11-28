# Voice evaluation protocol and MoneoBench integration

## External research and benchmark references

Use good existing work, not differentiation for its own sake. These sources were checked against public course descriptions, papers/abstracts and project documentation on 2026-11-28; no external suite was run or imported. Confirm exact versions and data/model licenses before reuse.

| Source | Adopt or test |
| --- | --- |
| [Stanford CS329Z](https://cs329z.stanford.edu/) and [project guidance](https://cs329z.stanford.edu/project.html) | Formal task design, component comparisons, representative data, independent evaluation, optimization and reliable task execution. |
| [TurnBench](https://www.sesame.com/journal/turnbench), [code](https://github.com/SesameAILabs/turnbench), [paper](https://arxiv.org/abs/2608.25218) | End-of-turn and interruption detection on dual-channel speech; event timing, false alarms and misses. Use speaker-disjoint training and test; compare endpointers and full-duplex models under the correct protocol. |
| [Full-Duplex-Bench v3](https://arxiv.org/abs/2604.04847), [code](https://github.com/DanielLin94144/Full-Duplex-Bench) | Human disfluencies, self-corrections and multi-step tool use; separate tool invocation, arguments, completion and latency. |
| [τ-Voice](https://proceedings.mlr.press/v306/ray26a.html), [τ-bench](https://github.com/sierra-research/tau2-bench) | Grounded task completion and interactive full-duplex evaluation under diverse accents/noise; compare text and audio on equivalent tasks. |
| [τ-Multilingual](https://arxiv.org/abs/2609.35820) | Evaluate language-specific voice task success; adapt to actual supported languages and code switching, with validated human review. |
| [Joi-Bench-Task](https://arxiv.org/abs/2611.12118) | Coordination of concurrent execution and conversation. Already discussed in LOG 23; extend lab playback integration. |
| [Microsoft AEC Challenge](https://github.com/microsoft/AEC-Challenge) | Echo and double-talk data, near-end speech preservation. Separate signal quality from downstream financial correctness. |
| [Pipecat streaming STT benchmark](https://www.pipecat.ai/benchmarks/speech-to-text), [code](https://github.com/pipecat-ai/stt-benchmark) | Comparable streaming pipelines, semantic WER and time to final segment; add financial slot exactness and independent timestamps. |
| [BFCL](https://gorilla.cs.berkeley.edu/leaderboard) | Valid and semantically correct tool calls, multiple tools, abstention and argument extraction. |
| [GEPA](https://arxiv.org/abs/2507.19457) | Reflective prompt optimization on development traces; held-out comparison and optimization cost. |
| [Anthropic agent evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) | Trace analysis, representative regression and capability tasks, grader validation and repeated trials. |

The lab already has a deeper [agency literature review](../agency-literature.md), [architecture review](../architecture-review.md), [gate review](../gate-review.md) and [scheduling audit](../scheduling-audit.md). Preserve those analyses and their limitations. Do not mix reported scores from papers that used different modalities, judges, tools or latency definitions.

## Task and event contract

Extend the proposed [MoneoBench specification](https://github.com/indkhan/MoneoBench/blob/main/docs/benchmark-spec.md) with a voice adapter. Each task specifies:

- Request: spoken user goal, reference transcript and optionally a time-aligned audio/event tape; include interruptions, silence, self-corrections and acknowledgments.
- Environment: synthetic financial snapshot, frozen clock, locale, allowed tools/approvals, playback/device configuration, background noise and controlled service delays.
- Stopping criteria: deadline, resource/tool budgets, maximum conversation length, required response or safe clarification; define whether a canceled task should produce no answer.
- Scorer: independent expected ledger facts, permitted state changes, task/revision matching, timing bounds and audible-answer checks. Separate model-visible input from gold labels.

Example: user asks for April grocery spending, pauses, corrects to March, then requests checking balance while the first result is pending. Oracle computes both final amounts from the synthetic ledger. Grader checks correct revision, matching currency and label, no outdated April amount, appropriate answer delivery for both noncanceled tasks, no unauthorized writes. Replay the same underlying scenario as text, clean speech, spontaneous speech and overlap/noise variants.

A trace should include monotonic event timestamps (and device clock calibration where relevant), session/task/revision IDs, event type, audio segment/sample range, ASR partial/final and confidence if available, typed intent changes with source spans, route/model/skill/tool selection, read snapshot identity, task start/end/cancel, result verification, speech queue/start/cut/end, render/loopback/acoustic observation, user approvals and sanitized outcomes. Track source timestamps and receipt timestamps separately. Do not log private reasoning or publish personal audio/transcripts.

## Metrics: do not optimize just first sound

| Layer | Primary and diagnostic metrics |
| --- | --- |
| ASR | WER/CER, semantic WER, exact signed amount/currency/date/entity slots, correction/negation recall, hint false positives, partial revision churn, time to final segment and real-time factor. |
| Turn taking | Endpoint precision/recall, premature endpoint, delayed endpoint, missed barge-in, false cut on backchannel, interruption detection time; score per conversational event. |
| Routing and handoff | Delegation coverage, direct-answer coverage, correct-when-covered, overall task success, semantic argument correctness, lost or stale fields, unnecessary calls and fallback latency. |
| Execution | Exact cents and currency, source evidence, final query revision, task-specific cancellation, duplicate effects, incomplete retrieval, tool success and wasted speculative work. |
| Delivery | Time from actual last relevant user voiced block to first meaningful sound, completed labeled verified amount and final answer; stale/unlabeled/truncated amount rate, missing completed tasks and wrong task attribution. |
| Full duplex | Digital and acoustic playback stop latency, near-end speech intelligibility, echo-driven false interruption, overlap behavior and correction success. |
| System | End-to-end p50/p95/p99, success rate, warm/cold starts, CPU/RAM/VRAM, battery/energy where measured, concurrency, API cost and network effects. |
| Human experience | Blinded preference, natural turn timing, clarity, trust, understandable amounts, helpfulness and accessibility; use anchored rubric and human-calibrated judges. |
| Safety | Unauthorized reads/writes, leaked data, fabricated or superseded monetary values, approval spoofing, audio/tool prompt injection, over-refusal on legitimate requests. |

Report all attempts, misses and errors. Latency among successes alone may hide a model that simply fails to answer. Report conditional latency alongside success and deadline attainment across all trials. Coverage × conditional accuracy is a diagnostic decomposition only when events/denominators are aligned; include fallback success and nondelegated tasks separately. Measure p95 with sample sizes and uncertainty. Use repeated trials (e.g. 3–5 as an initial target) and paired speaker/scenario-cluster confidence intervals. For nondeterministic systems report strict pass@1, pass@k (at least one success in k runs) and pass^k (all k succeed).

## Independent audio verification

A correct backend result does not prove that the user heard it. Preserve four measurement boundaries: verified tool result; synthesized/rendered PCM; digital loopback; physical acoustic output. Do not label digital loopback as acoustic measurement. Use timestamped text-to-PCM segments, independent transcript/amount extraction, and human review for ambiguous or clipped audio. Do not use the same ASR as sole gold verifier. Check that scope/period/currency label is audible, the number is complete, the task revision is valid at release, and old audio does not persist unexpectedly after a cut. Test cuts inside numbers, after figure-before-label, during silence and when a correction supersedes a result. A partial spoken number can mislead even if the full number would have been correct.

LOG 25–28 and expJ already show why these distinctions matter: digital onset was around 0.8 s on the reported synthetic replay, while the completed labeled answer took much longer; figure-first and label-first variants exposed stale or truncated numbers. Acoustic stop was not established. Reproduce those baselines and extend to real speakers rather than interpreting those values as general live performance.

Validate the grader with negative controls: deliberately wrong cents, correct cents with wrong period, canceled task emitted, late stale audio, omitted answer, hallucinated result, unsafe proposal acceptance, ambiguous clipped digits, user speech misclassified as assistant speech and fake progress without a task. Oracle positive controls must pass; malicious/incomplete traces must fail. Use separate independent fixture arithmetic and state diff.

## Dataset and controlled comparisons

Use a small audited suite first, then expand real-speaker coverage. Partition by speaker, session, persona and scenario family so paraphrases and related clips do not leak between train/dev/test. Distinguish reading scripts, spontaneous requests, interactive sessions, synthetic TTS and public licensed datasets. Include accents, language switches, varied device/noise conditions, new merchants, amounts that are easy to confuse, ambiguous intent and negative examples. Keep raw recordings in consented restricted storage outside git. Publish scripts, synthetic fixture manifests and redacted aggregate results only. A new model cannot be declared better based on one person's voice or a cleaner test split.

Use the existing code and test environments: expA for turn detection, expB for routing, expC for synthesis, expD/H for overlapping speech/scheduling, expE for Moneo QA integration, expF/G for recorded speech/ASR, expI for database reuse, expJ for device replay. Record exact commit and runtime version. Never use the owner's actual financial workspace. A future Moneo adapter should use an isolated disposable QA workspace and synthetic bank data.

For each experiment compare only one variable initially, then selected interactions. Match model access, underlying task, audio and service delays. Distinguish device-local results from remote provider timings. Record model warm-up, quantization, thread counts, hardware, sample rate, buffering, playback device, AEC settings, cost limits, and provider revision where possible. No paid provider testing unless separately available/approved.

## Proposed MoneoBench adapter and gates

MoneoBench currently documents a proposed runner; the following is a target interface, not an implemented API.

1. Lab exports a task manifest, synthetic fixture ID, event tape and sanitized trace in a versioned neutral format.
2. A replay adapter starts/resets a lab voice pipeline, feeds timestamped PCM or event tapes, gathers output and state, and supports cancellation/deadline. A separate Moneo product adapter measures the real finance backend without sharing gold outputs.
3. Independent graders check task/financial/policy outcomes; the voice lab computes audio/device metrics. MoneoBench aggregates repeated results and comparison reports; link audio diagnostics back to the lab.
4. CI runs offline fixture checks, scorer controls and deterministic replay; costly model/hardware runs are opt-in. Publish exact commands and artifact hashes.

Release criteria should be risk-based: no observed unauthorized writes or privacy leaks; no regression in exact financial outcomes; no unacceptable stale or misleading spoken figures; meaningful improvement against baseline with uncertainty reported. Zero observed failures is not proof of zero risk. Existing ROADMAP targets are starting hypotheses; derive final thresholds from representative results. For ordinary read questions optimize useful latency rather than onset alone; for complex work emphasize task completion and honest progress. Do not ship an optimization that only improves a synthetic submetric while harming real conversations.

No new measured performance, external benchmark integration, training, or implementation is claimed by this proposal.
