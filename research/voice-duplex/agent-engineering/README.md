# Agent engineering for Moneo Voice Lab

Research and experiment proposal, 2026-11-28. This supplements the existing [project plan](../../../plan.md), [roadmap](../ROADMAP.md), [research log](../LOG.md), [literature review](../agency-literature.md) and [experiments A–J](../experiments/README.md). It does not replace their results, claim a new architecture is superior, or change the current voice implementation.

## Objective

Learn from the Stanford CS329Z Engineering AI Agents lecture series and strong external research, then test the ideas in the lab's actual workload: low-latency, laptop-capable, full-duplex financial conversations with interruptions, corrections, parallel reasoning, exact answers, and explicit approval for writes.

The lab already implements or investigates compound systems, routing, typed request editing, early safe reads, query reuse, concurrent scheduling and audio playback verification. The proposed work builds on that evidence rather than recreating those experiments. The most valuable additions are better streaming context, structured handoffs, measured model/skill/tool selection, optimization and a representative data flywheel.

## Documents

- [Stanford course findings](stanford-findings.md): course concepts, application to existing code and research, and recommended reading.
- [Experiment backlog](experiments.md): baselines, proposed variants, metrics, priorities and acceptance criteria.
- [Voice evaluation and MoneoBench integration](evaluation.md): external benchmarks, shared task/trace contracts, audio timing, safety scoring, datasets and release gates.

## Repository boundaries

- [Voice Lab](https://github.com/indkhan/moneo-voice-lab): experimental implementations, research logs, model comparisons, local recording/replay tools.
- [MoneoBench](https://github.com/indkhan/MoneoBench): shared benchmark task specifications, portable adapters, independent graders and controlled comparison reports. See [architecture experiment issue #1](https://github.com/indkhan/MoneoBench/issues/1). The benchmark repository is currently a specification, not a runnable harness.
- [Moneo](https://github.com/indkhan/Moneo): product integration of validated improvements, financial calculations, scopes, and approval boundaries. Its [memory PR #313](https://github.com/indkhan/Moneo/pull/313) is related but separate.

Keep voice-specific diagnostics and hardware experiments here; move reusable task contracts and scoring to MoneoBench once its foundation is implemented. Avoid duplicating datasets and graders across repositories. Cross-link exact run and commit IDs.

Start with evaluation and data quality, then run small isolated comparisons. Do not assume that a larger model, additional worker, speculative query, or new framework improves the complete experience.
