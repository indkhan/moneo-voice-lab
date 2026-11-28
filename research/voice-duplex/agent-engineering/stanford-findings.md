# Stanford CS329Z findings applied to Voice Lab

Sources: [Stanford CS329Z official syllabus](https://cs329z.stanford.edu/), [lecture playlist supplied by the owner](https://youtube.com/playlist?list=PLPRcF5HR02_U), [LLMs for Agent Builders lecture](https://www.youtube.com/watch?v=Vr1NzH8bT44), and [course project guidance](https://cs329z.stanford.edu/project.html). The course schedule is subject to change; use topic titles rather than fixed lecture numbers. The mapping below is based on the published course material and prior research discussion, not a claim that every video was watched or every lecture experiment reproduced. The speech-specific extensions are proposals for Voice Lab, not Stanford recommendations.

## 1. Foundations and compound systems

The course teaches decomposition, component choice, data and evaluation as central engineering problems. Compare monolithic models, fixed pipelines and adaptive agent systems.

Voice Lab already follows a compound design: speech recognition, turn and interruption detection, typed editor/router, deterministic finance backend, optional stronger reasoning model, and speech synthesis. Compare this with a native audio agent under equivalent task access where possible. Keep the small local conversational layer and use deterministic code when sufficient. A native audio baseline may require paid access; do not assume that budget is available.

## 2. LLMs for builders and context engineering

Structured I/O, constrained decoding, context management, inference and model selection matter as much as model size.

The lab's typed question card and draft are a strong starting point. Separate the live ASR hypothesis, confirmed words, versioned intent, relevant financial entities, recent spoken context and task-scoped backend evidence. Repeatedly sending a full transcript is a baseline, not a requirement. Compare compact typed state plus recent words to token-budgeted history and targeted retrieval. Preserve branch identity, negation, explicit corrections, speaker provenance and ambiguity. Use constrained outputs for slot edits and routing; never confuse syntactic validity with correctness.

For speech recognition, the lab has already measured name hints in LOG 17. Extend that to relevance-selected, permission-scoped vocabulary and context-aware second-pass repair, rather than proposing hints as a new idea. Treat raw recognizer words and evidence as authoritative for amounts; do not silently replace uncertain numbers. Test distractor names and code switching. [Effective context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) is a useful general reference.

## 3. RAG, tool use and function calling

The course covers grounding, retrieval, hybrid search, tool interfaces, error recovery and sandboxes. These ideas can reduce tool and context load without reducing capability.

For voice, retrieve relevant account/merchant/category vocabulary, confirmed memories and skill instructions as needed. Evaluate keyword, fuzzy, semantic and hybrid methods on held-out phrasings. Compare all allowed tool schemas with a small initial set and progressive discovery. Prepare read-only tools when speech suggests intent, but execute only within a safe speculative gate; reuse results only when final parameters, scope, snapshot and revision match. The lab's early-read and SQLite reuse experiments already test part of this idea. See LOG 18, 22 and 24.

Design tool responses around exact amounts, currencies, dates, scope, completeness and provenance; keep verbose diagnostics out of the conversational fast path. Correct tools, arguments and results matter more than whether the front end sounded confident. Approval and scope enforcement belong to the runtime, not to prompts or model confidence.

## 4. Frameworks, design patterns and skills

The course teaches DSPy modules/signatures/optimizers, workflows versus agents, routing, parallelization, ReAct, planning and reflection. Use these as patterns, not a mandate to adopt a framework.

The existing rule editor, fast path and backend delegation are baselines. Compare deterministic commands, constrained small-model slot edits, direct tool use, and bounded reasoning loops. Package domain-specific instructions (loans, spending, investments, affordability, recurring payments, receipts) as small skills retrieved on demand. Keep core safety instructions always active. Benchmark skills against monolithic prompts and account for the overhead of discovering them.

Use planning or reflection only when needed; they can add latency to ordinary requests. Distinguish early conversational acknowledgment from a verified financial result. Any progress message should correspond to an actual task state.

## 5. Memory, multi-agent orchestration and handoffs

Short-term working state and long-term user memory serve different purposes. Cross-agent memory and task-state transfer must be explicit. The course discusses delegation, coordination, error propagation and whether a single agent is sufficient.

Maintain a small call-level working state: active referents, last verified answer, unresolved ambiguity, and task revisions. Give each concurrent request separate context and permission scope. Delegate structured intent, relevant transcript evidence, current revision, task ID, approved access and expected output, not only a prose summary. Return verified facts plus evidence IDs and limitations to the talker. A backend worker must not directly emit audio or accept a financial change.

Distinguish stopping speech, canceling a named task, updating a request, completing backend execution and delivering an answer. This builds on existing scheduler replay (expH), query reuse (expI), playback (expJ), and the [agency literature](../agency-literature.md). Long-term preferences and facts belong to the product memory system; test the bridge with Moneo PR #313 rather than building competing persistence. Do not let stale memory override a current correction.

## 6. Optimization: prompts, weights and inference

The course presents GEPA, MIPROv2, other prompt optimizers, test-time scaling, LoRA/QLoRA, distillation and preference-based methods. Compare cheap approaches first.

- Optimize constrained router, intent extraction and delegation prompts on development data with feedback from deterministic graders. Compare hand-authored and few-shot baselines before GEPA. GEPA is reflective prompt search, not speech encoder training or a guarantee of improved latency.
- Distill verified routing decisions and typed slot edits from stronger teacher models into a small local token classifier or constrained generative model. Use exact transcript spans for financial values and validate all generated labels against a schema and human-reviewed reference. The teacher may be wrong: discard unsupported examples.
- Benchmark prompt optimization, classifier training, LoRA or quantization separately. Keep inference budget fixed for quality comparisons; report optimization cost, model size, CPU/GPU usage and warm/cold latency. Consider RL only if data and simpler baselines justify it, not as a default.
- Learn adaptive endpoint/backchannel policies from labeled conversational traces if fixed thresholds plateau. GEPA can optimize text policies; threshold search and supervised acoustic heads need appropriate non-LLM optimizers.

References: [DSPy paper](https://arxiv.org/abs/2310.03714), [GEPA paper](https://arxiv.org/abs/2507.19457), [DSPy documentation](https://dspy.ai/).

## 7. Agent data, data selection and the evaluation flywheel

The course emphasizes demonstrations, execution traces, feedback, informative examples, quality of annotations and evaluation separation.

The Voice Lab log already illustrates why this matters: clean generated cases looked very strong, but first real-speaker tests exposed substantial coverage gaps. Use a speaker-disjoint real test set, diverse accents, spontaneous speech and correction sequences. Select examples that explain failures: an incorrect amount, ambiguous account, premature endpoint, missed handoff, stale audio or missing answer. Distinguish transcription error, extraction error, backend failure and delivery failure.

A safe data flywheel: consented/synthetic interaction → redacted structured trace → independent error label → reviewed regression case → development-only optimization → frozen evaluation → decision. Never publish identifiable audio, raw personal transcripts or bank data. Do not train on held-out speakers or paraphrases of test scenarios. The existing roadmap's real-recording work package is the prerequisite, not a competing effort.

## 8. Evaluation, safety and personal agents

The evaluation course material formalizes tasks as request, environment, stopping criteria and scorer; it distinguishes programmatic, human and model graders and repeated-run reliability (pass@k vs all-success pass^k). The safety material emphasizes permissions, injection, privacy and human oversight. Apply those concepts at the actual audio boundary and the ledger boundary, not only at the transcript or backend.

Benchmark the agent's task success, meaningful response latency, correctness of what the listener actually hears, cancellation, permissions and uncertainty. Deterministic graders should own exact amounts, revision and state checks. Human or calibrated model judges can assess conversational flow and explanation quality. Voice input, captions, TTS text, and external tool output are untrusted data rather than authority.

For proactive agents, investigate whether a pending task result should be delivered now, summarized, deferred until the user yields, or discarded after cancellation. Do not introduce unsolicited financial actions or extra reminders merely because a model can generate them.

Read the [evaluation protocol](evaluation.md) and [experiment backlog](experiments.md) for practical comparisons.
