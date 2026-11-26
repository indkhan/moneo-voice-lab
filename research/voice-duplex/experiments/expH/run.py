"""Run the ExpH policy comparison, verify invariants, or inspect one event tape."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from math import ceil
from pathlib import Path
from statistics import median

from replay import AMOUNT_PLAYBACK_MS, POLICIES, READ_TOOLS, Replay, synthetic_read
from scenarios import ADD, FOCUSED, FOCUSED_PROFILE, PROFILES, SEED, UNKNOWN, WORKLOAD, mixed_tapes


RESULTS = Path(__file__).with_name("results.json")


def run(scenario, policy, profile, seed=SEED, trace=False):
    return Replay(
        scenario.events, policy, profile.slots, profile.cancel_ms,
        lambda key: profile.duration(key, seed), trace,
    ).run()


def release_violation(events, answer, at_ms):
    """Evaluate publication against the input tape, independently of worker state."""
    speaking = False
    latest_version = None
    for event in sorted(events, key=lambda event: event.at_ms):
        if event.at_ms > at_ms:
            break
        if event.kind in {"speech_start", "speech_end"}:
            speaking = event.kind == "speech_start"
        elif event.task == answer.task:
            if event.kind in {"partial", "final"}:
                if latest_version is None or event.version > latest_version:
                    latest_version = event.version
            elif event.kind == "cancel" and latest_version is not None:
                return "cancelled_at_release"
    if latest_version != answer.version:
        return "superseded_at_release"
    if speaking:
        return "during_user_speech"
    return None


def score(scenario, replay):
    targets = {(target.task, target.version): target for target in scenario.targets}
    latencies = {}
    credited_jobs = set()
    violations = Counter()
    for at_ms, answer in replay.deliveries:
        identity = (answer.task, answer.version)
        target = targets.get(identity)
        relevant_epochs = [event.version for event in scenario.events
                           if event.kind == "source" and event.at_ms <= at_ms]
        epoch = max(relevant_epochs, default=1)
        if target is None:
            violations["unexpected_task_or_revision"] += 1
        elif at_ms < target.final_ms:
            violations["before_final"] += 1
        elif answer.intent != target.intent:
            violations["wrong_intent"] += 1
        elif answer.key != target.intent.read_key(epoch) or answer.cents != synthetic_read(answer.key):
            violations["wrong_read_or_snapshot"] += 1
        elif reason := release_violation(scenario.events, answer, at_ms):
            violations[reason] += 1
        elif identity in latencies:
            violations["duplicate_amount"] += 1
        else:
            latencies[identity] = at_ms - target.final_ms
            credited_jobs.add(answer.job_id)

    read_work = {job.id: job.stopped_ms - job.started_ms for job in replay.jobs}
    counts = {
        "answers_expected": len(targets),
        "answers_correct": len(latencies),
        "answers_missing": len(targets) - len(latencies),
        "invalid_amounts": sum(violations.values()),
        "amounts_dropped_at_gate": replay.gate_drops,
        "read_jobs": len(replay.jobs),
        "speculative_jobs": sum(job.speculative for job in replay.jobs),
        "read_jobs_cancel_requested": sum(job.cancel_requested for job in replay.jobs),
        "read_jobs_aborted": sum(not job.completed for job in replay.jobs),
        "reads_completed_after_cancel_request": sum(job.completed and job.cancel_requested
                                                   for job in replay.jobs),
        "worker_ms": sum(read_work.values()),
        "unused_worker_ms": sum(work for job_id, work in read_work.items() if job_id not in credited_jobs),
        "episodes_with_parallel_reads": int(replay.peak_workers > 1),
        "outside_read_path_intents": replay.blocked_intents,
        "clarifications": len(replay.clarifications),
    }
    return counts, violations, latencies


def percentiles(values):
    if not values:
        return None
    return {"p50": median(values), "p95": sorted(values)[ceil(0.95 * len(values)) - 1]}


def summarize(paired_rows):
    counts = Counter()
    violations = Counter()
    latencies = []
    deltas = []
    for (episode_counts, episode_violations, episode_latencies), baseline in paired_rows:
        counts.update(episode_counts)
        violations.update(episode_violations)
        latencies.extend(episode_latencies.values())
        deltas.extend(latency - baseline[identity] for identity, latency in episode_latencies.items()
                      if identity in baseline)
    unused_pct = 100 * counts["unused_worker_ms"] / counts["worker_ms"] if counts["worker_ms"] else 0
    return {
        **counts,
        "violation_reasons": dict(violations),
        "unused_worker_pct": round(unused_pct, 2),
        "answer_ms_from_final": percentiles(latencies),
        "matched_baseline_answers": len(deltas),
        "paired_delta_ms_vs_final_only": percentiles(deltas),
        "matched_faster": sum(delta < 0 for delta in deltas),
        "matched_slower": sum(delta > 0 for delta in deltas),
    }


def verify(condition, message):
    if not condition:
        raise AssertionError(message)


def focused_results():
    expected_faults = {
        "wrong_upstream_final": "wrong_intent",
        "correction_at_amount": "unexpected_task_or_revision",
        "same_read_revision_at_amount": "unexpected_task_or_revision",
        "cancel_at_amount": "unexpected_task_or_revision",
        "source_change_at_amount": "wrong_read_or_snapshot",
    }
    results = {}
    for scenario in FOCUSED:
        results[scenario.name] = {}
        for policy in POLICIES:
            replay = run(scenario, policy, FOCUSED_PROFILE, trace=True)
            counts, violations, latencies = score(scenario, replay)
            verify(all(job.key.tool in READ_TOOLS for job in replay.jobs), "Unauthorized work was dispatched")
            probe = (scenario.name, policy.name)
            negative_control = policy.name == "unchecked_delivery" and scenario.name in expected_faults
            if scenario.name == "wrong_upstream_final" or negative_control:
                verify(violations == {expected_faults[scenario.name]: 1}, probe)
            else:
                verify(counts["invalid_amounts"] == counts["answers_missing"] == 0, probe)
            if scenario.name == "shared_read_cancel":
                verify(counts["read_jobs"] == 1 and replay.cancelled_tasks == ["a"], probe)
            elif scenario.name in {"shared_read_delivery", "same_read_revision_at_amount"}:
                verify(counts["read_jobs"] == 1, probe)
            elif scenario.name == "owner_scope":
                verify(counts["read_jobs"] == 2, probe)
            elif scenario.name == "targeted_barge_and_cancel":
                verify(replay.statuses == [("b", "queued" if policy.serial else "working")], probe)
                verify(replay.cancelled_tasks == ["a"], probe)
            elif scenario.name == "playback_only_barge":
                verify(counts["read_jobs"] == 2 and counts["read_jobs_cancel_requested"] == 0, probe)
                verify(any(row["kind"] == "stop_playback" for row in replay.trace), probe)
            elif scenario.name == "ambiguous_command":
                verify(replay.clarifications == ["cancel", "status", "final"], probe)
            elif scenario.name == "read_becomes_write":
                verify(counts["outside_read_path_intents"] == 2, probe)
            results[scenario.name][policy.name] = {
                **counts,
                "violation_reasons": dict(violations),
                "answers_ms_from_final": {f"{task}.v{version}": latency
                                          for (task, version), latency in latencies.items()},
                "statuses": [list(status) for status in replay.statuses],
            }

    guarded = next(policy for policy in POLICIES if policy.name == "guarded")
    for name, delayed_ms, reason in (
        ("correction_after_amount", 651, "superseded_at_release"),
        ("playback_only_barge", 650, "during_user_speech"),
    ):
        scenario = next(tape for tape in FOCUSED if tape.name == name)
        replay = run(scenario, guarded, FOCUSED_PROFILE)
        replay.deliveries[0] = (delayed_ms, replay.deliveries[0][1])
        counts, violations, _ = score(scenario, replay)
        verify(violations == {reason: 1} and counts["answers_missing"] == 1, name)

    for intent in (ADD, UNKNOWN):
        try:
            synthetic_read(intent.read_key(source_revision=1))
        except PermissionError:
            continue
        raise AssertionError("Worker accepted a tool outside the read allowlist")
    return results


def mixed_results(tapes, profile):
    aggregate = {policy.name: [] for policy in POLICIES if policy.check_at_delivery}
    by_scenario = {name: {policy: [] for policy in aggregate} for name in WORKLOAD}
    for scenario, seed in tapes:
        scores = {policy.name: score(scenario, run(scenario, policy, profile, seed))
                  for policy in POLICIES if policy.check_at_delivery}
        baseline = scores["final_only"][2]
        for policy, scored in scores.items():
            counts = scored[0]
            verify(counts["invalid_amounts"] == counts["answers_missing"] == 0,
                   (scenario.name, profile.name, policy, seed))
            paired = (scored, baseline)
            aggregate[policy].append(paired)
            by_scenario[scenario.name][policy].append(paired)
    return {
        "aggregate": {policy: summarize(rows) for policy, rows in aggregate.items()},
        "by_scenario": {scenario: {policy: summarize(rows) for policy, rows in policies.items()}
                        for scenario, policies in by_scenario.items()},
    }


def experiment():
    tapes = list(mixed_tapes())
    return {
        "seed": SEED,
        "episodes_per_profile": len(tapes),
        "focused_scenarios": len(FOCUSED),
        "amount_playback_ms": AMOUNT_PLAYBACK_MS,
        "workload": WORKLOAD,
        "policies": [asdict(policy) for policy in POLICIES],
        "focused_profile": asdict(FOCUSED_PROFILE),
        "profiles": [asdict(profile) for profile in PROFILES],
        "focused": focused_results(),
        "mixed": {profile.name: mixed_results(tapes, profile) for profile in PROFILES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="Run and replace results.json")
    action.add_argument("--check", action="store_true", help="Run again and compare with results.json")
    action.add_argument("--trace", choices=[scenario.name for scenario in FOCUSED],
                        help="Print the event-by-event trace for a focused scenario")
    parser.add_argument("--policy", choices=[policy.name for policy in POLICIES], default="guarded")
    args = parser.parse_args()
    if args.trace:
        scenario = next(scenario for scenario in FOCUSED if scenario.name == args.trace)
        policy = next(policy for policy in POLICIES if policy.name == args.policy)
        replay = run(scenario, policy, FOCUSED_PROFILE, trace=True)
        print(json.dumps(replay.trace, indent=2, default=asdict))
        return

    results = experiment()
    rendered = json.dumps(results, indent=2, sort_keys=True) + "\n"
    if args.write:
        RESULTS.write_bytes(rendered.encode("utf-8"))
    elif args.check:
        if RESULTS.read_text(encoding="utf-8") != rendered:
            raise SystemExit("Replay does not match results.json")
        print(f"Reproduced {len(FOCUSED)} focused tapes and {results['episodes_per_profile']} "
              f"episodes across each of {len(PROFILES)} profiles.")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
