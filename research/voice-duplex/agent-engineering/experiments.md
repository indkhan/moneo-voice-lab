# Proposed experiments and implementation backlog

These are hypotheses, not findings from new runs. Reuse the existing A–J and end-to-end scripts where possible; the IDs below are planning labels, not new completed experiments. Each experiment must record code commit, fixture/speaker split, model/runtime versions, hardware, config, failure examples, and measured limitations in LOG.md. Do not tune on the held-out test set.

## Priority 0: establish trustworthy baselines

- [ ] V0: implement a common task/trace exporter and independent voice scorer compatible with MoneoBench; preserve existing baseline results and reproducibility commands.
- [ ] V1: fulfill the existing roadmap's real-speaker set target (at least five speakers and 150 labeled requests initially, with held-out speakers and scenario families). Add consent, data-retention rules, multilingual and code-switch cases, quiet and noisy conditions, interrupted and overlapping speech. Do not claim demographic or language coverage beyond the actual sample.
- [ ] V2: paired audio replay with headphones and speaker/mic loopback; establish actual digital and acoustic measurement separately. expJ has measured digital output, but physical microphone correlation and human speech under echo remain unverified. Validate graders with wrong and stale amounts, partial numbers, and missing/canceled results.

## Priority 1: highest-value agent-engineering comparisons

| ID | Hypothesis / experiment | Baseline and variants | Measurements |
| --- | --- | --- | --- |
| V3 Streaming context | Compact typed state reduces repeated processing without losing meaning. | Full/recent transcript vs typed state + relevant recent words vs retrieval-assisted context; branch/task scoped; same backend. | Slot exactness, correction handling, reference resolution, context tokens, p95 update latency, private data sent. |
| V4 Contextual ASR | Selective vocabulary may improve financial entity recognition without biasing unrelated utterances. | No hints, all names (existing LOG 17), relevant hints, constrained second pass, fallback recognizer. | WER/CER, amount/currency/entity exactness, false hint insertion, downstream task success, CPU/RAM/latency. |
| V5 Learned intent editor | A small trained extractor improves coverage without increasing false financial answers. | Existing rules, token classifier, small constrained local generator, teacher-distilled model. | Direct/hand-off/correct/wrong rates, conditional accuracy, revision correctness, unknown intent abstention, update latency. |
| V6 Dynamic routing | More expensive models should be invoked only when necessary. | Fixed rules, learned router, uncertainty/evidence escalation, fixed strong-model reference. | Coverage × conditional success, misroutes, fallback success, time to verified answer, local resources and API cost. |
| V7 Structured handoff | Task-specific typed intent and evidence outperform a raw transcript or prose handoff. | Current handoff, transcript-only, typed card + evidence spans + revision + permissions. | Handoff rate, argument correctness, lost corrections, task completion, token size, stale result exposure. |
| V8 Tool discovery and skills | Fewer relevant capabilities reduce small-model confusion. | All allowed tools, shortlist, progressive discovery; monolithic prompt vs on-demand finance skills. | Tool/argument accuracy, relevant tool recall, calls, context cost, overhead, safety and successful recovery. |
| V9 Verification and spoken release | Verification at the final playback boundary catches stale or truncated amounts. | Existing release gate and phrasing, typed speech segment metadata, revision-aware gate, number-span cut/recovery policy. | Verified audible amount and scope, stale/misleading or truncated figures, interruption response, time to complete labeled amount. |

Run V3, V4 and V5 on identical recorded utterances so improvements can be attributed to context, recognizer or editor rather than all three. V6 and V7 should use the same backend and same simulated service delays before live comparisons. V8 is primarily a backend/agent experiment but must measure total voice latency. V9 extends LOG 25–28 rather than claiming that the phrasing issue is new. Do not delay genuine interruption merely to finish saying an amount: compare safe immediate cut plus explicit correction/restart, and ensure no stale partial value is treated as a completed answer.

## Priority 2: orchestration and full-duplex interaction

| ID | Hypothesis / experiment | Baseline and variants | Measurements |
| --- | --- | --- | --- |
| V10 Speculation and safe reuse | Earlier verified work improves useful latency only when savings exceed wasted work. | Endpoint-only, guarded whole-query speculation, subtotal reuse (expH/I); add predictive tool preloading and adaptive compute caps. | Paired correct-answer latency, p95, wasted work, memory/CPU, canceled/stale results, wrong final intent. |
| V11 Multi-agent concurrency | Task-isolated workers improve difficult multi-request calls without mixing contexts. | Single reasoning worker, serialized specialists, bounded parallel workers and structured merge. | Task-specific success, cancellation correctness, omissions, duplicate execution, starvation, merge accuracy, speech delivery. |
| V12 Turn policy | Joint acoustic/linguistic decisions can outperform silence-only detection. | VAD+silence, Smart Turn or current detector, contextual classifier with playback reference; reevaluate during silence. | Endpoint precision/recall, false interruption vs acknowledgment, missed interruptions, delay, speech overlap, per-speaker scores. |
| V13 Echo cancellation | Playback reference reduces false interruptions and improves words under double-talk. | Headphones/no AEC, speaker/no AEC, WebRTC AEC or other licensed candidate, AEC + learned turn policy. | Echo attenuation, near-end speech preservation, false stops, actual acoustic stop latency, downstream amount accuracy. |
| V14 Conversational response policy | Acknowledgment, progress and result scheduling can improve naturalness without fake status. | Silence, fixed backchannels, learned backchannels, task-aware scheduling; simple vs complex answers. | Listener preference, inappropriate overlap, missed updates, verbosity, exact result fidelity and time to meaningful answer. |
| V15 Local versus remote voice stack | A compound local design may trade off differently from native audio agents. | Same task set through text oracle, local modular pipeline, cloud cascade and native audio baseline when available. | End-to-end success, p50/p95 first audio and verified amount, resource/cost, privacy and network sensitivity. |

AEC evaluation needs consented or synthetic double-talk and real hardware; success in replay alone is insufficient. Reuse [TurnBench](https://turnbench.sesame.com/) for turn timing, [Microsoft AEC Challenge](https://github.com/microsoft/AEC-Challenge) for echo comparisons, [Full-Duplex-Bench v3](https://arxiv.org/abs/2604.04847) for disfluent tool use and [Joi-Bench-Task](https://arxiv.org/abs/2611.12118) for coordination. These external suites are separate tracks; finance-specific tasks still need independent gold state and audio verification.

## Priority 3: optimization and learning

- [ ] V16 Optimize prompts: manual prompts vs few-shot demonstrations vs GEPA/DSPy/MIPROv2 using validated structured metrics and development-only traces. Keep a fixed test set and report optimization compute/cost; compare latency after deployment. Do not introduce a heavy framework in the production runtime just to use an offline optimizer.
- [ ] V17 Distill routing and intent extraction: teacher labels vs human/rule labels, small classifier vs quantized tiny generative model; measure on unseen speakers and scenario families. Target existing roadmap's proposed 20 ms CPU update criterion as an experimental goal, not an achieved result.
- [ ] V18 Data flywheel: compare random synthetic generation, failure-targeted examples and human-reviewed real utterances at matched labeling/training budgets; report accuracy gains, false saves/answers and subgroup coverage. Add negative examples, distractors, ambiguity, unfamiliar accents and changes of mind.
- [ ] V19 Learn turn/backchannel policies: rule threshold search vs supervised head vs learned policy under fixed audio and task conditions. Test held-out natural conversations and avoid optimizing a single latency metric at the cost of false interruptions.
- [ ] V20 Memory bridge: no long-term memory vs permission-scoped retrieval, working state and confirmed facts from Moneo; evaluate multi-session recall, temporal changes, corrections, forgetting, latency and inappropriate personalization. Follow product memory policy; do not persist a speculative transcript as a fact.
- [ ] V21 Advanced training: evaluate LoRA/QLoRA, distillation and, only if necessary, preference/RL approaches. Require licensed data, reproducible baseline and measured reason to justify training. No goal to train a new voice foundation model.

## Execution order

Start V0–V2 first. V3–V5 can run in parallel against the same labeled data once the shared scorer works. Then V6–V9, followed by V10–V15 and selected optimization experiments. Use paired ablations first, then a small factorial experiment (for example context budget × router model × tool exposure). Do not run every combination blindly.

For each run, predefine one primary endpoint and constraints; compare alternatives using identical fixtures, frozen time, permissions and hardware conditions. Publish negative results, confidence intervals and Pareto trade-offs. A new technique enters Moneo only if it improves the relevant task distribution while preserving financial correctness, approval boundaries, and acceptable responsiveness. No paid provider runs or private recordings are assumed available.

See [evaluation.md](evaluation.md) for shared metrics and integration.
