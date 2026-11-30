# Branching voice research

Karpathy's AutoResearch gives an agent a small editable training program, a fixed evaluator, a baseline, and a five-minute training budget. It records the commit, validation bits per byte, memory, and whether to keep, discard or diagnose each run. A dedicated branch accumulates improvements. Its untracked results table and repeated validation decisions suit a single search session. A second researcher needs to recover unsuccessful trials too, and one repeatedly optimized development score cannot establish speaker generalization. [AutoResearch program at the reviewed revision](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

## What now runs locally

[Experiment O](../experiments/expO-private-adapter/) implements a bounded version for acoustic specialization. A single command fits both variants on the same private train partition, runs the frozen and playback-reference controls, and computes paired gains, losses, new wrong releases and clean regressions. Each stage has its own wall-clock ceiling. A timeout or exception creates a failed receipt. An interrupted host can leave a started receipt. Re-running creates a fresh ID and preserves earlier attempts. There is no automatic merge or holdout evaluation.

Use the experiment's documented Python environment from the repository root.

```powershell
$python = "research/voice-duplex/experiments/expJ-live-call/.venv/Scripts/python.exe"
$cycle = "research/voice-duplex/experiments/expO-private-adapter/cycle.py"
& $python $cycle
# Repeat evaluation using the first cycle's fit and link the two receipts.
& $python $cycle --fit <fit-id> --parent <first-cycle-id>
```

The cycle prints its ID and aggregate feedback. The private receipt under `audio/experiments/expO/cycles/<id>/receipt.json` records its parent, fit, timings, git revision, source digests, data and model identity. A scorer replay reuses a named fit. A training replication omits `--fit`. Siblings can use the same parent. In a shared checkout, keep the measured code stable for the duration of a cycle. Run timing comparisons without simultaneous jobs. Each run has its own output directory.

## How another researcher builds on a result

1. Pick a caller failure from the log and link the earlier experiment it challenges. Work on `main` from the revision containing its fixture, scorer and baseline. Use a Git branch only for a throwaway side experiment, and merge what survives. Write down the intervention, competing explanation, selection budget, success criterion and unit of replication before scoring.
2. Run the incumbent and candidate on identical inputs. A code revision records the proposed method. A run receipt records what actually ran. Two branches can change different methods and still compare to the same frozen baseline. A changed evaluator or dataset starts a new comparison with a fresh matched baseline.
3. Keep per-recording artifacts and local run identities under `audio/`. Share the code commit, aggregate counts, public fixture or protocol, controls, and the link to the parent finding in a short experiment report. Include failed and timed-out branches. Attaching the report to a PR makes it available without sharing the private training material.
4. For an important result, independently recompute paired outcomes and challenge the mechanism. Examples in this round include the flat-join control for graph execution and the encoder round-trip check for specialization. Keep a negative finding available to the next branch. Engineering reuse requires the relevant call evidence and an independent speaker/scenario evaluation. A rerun of a synthetic challenge checks repeatability.

The useful graph here has different kinds of edges. A code branch descends from a commit. A model fit consumes a specific corpus and produces private weights. A scoring run consumes those weights and a fixture. A rival interpretation can challenge the conclusion while reusing all of those inputs. Git, local receipts and linked reports cover these needs at the current scale. W3C PROV distinguishes activities, entities and derivations; DVC's pipeline model makes stage dependencies explicit. A future need to rebuild many expensive stages selectively would justify trying a dependency-aware runner. [W3C PROV-DM](https://www.w3.org/TR/prov-dm/) · [DVC pipeline dependencies](https://doc.dvc.org/user-guide/pipelines/defining-pipelines) · [OpenLineage run and dataset model](https://openlineage.io/docs/spec/object-model/)

## What belongs in a call

Call-time dependencies have deadlines, revisions and a single playback lane. A training run can be retried after failure. A spoken amount can already have reached the caller when a task is revised. Preserve separate task, execution-attempt and playback identities and recheck revision and ledger version at delivery.

[Experiment N](../experiments/expN-session-dependencies/) uses the existing foreground to compare an explicit graph, a flat version-aware join and restart controls. It exercises changed requests, late results, a new ledger snapshot, cancellation, interruption and an unrelated task. Under its one-stage workload, flat and graph implementations produced identical outcomes. The opportunity was reuse of still-valid reads. A future graph trial needs a workload with nested dependencies or partial failure and a comparator that has the same cache and retry policy. Durable checkpointing also needs an explicit rule for which external effects can safely run twice. [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
