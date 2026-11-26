"""Run from any directory with Python 3.10+ and its standard SQLite module."""

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import sqlite3
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from workload import build_ledger, expected_answer, make_traces


POLICIES = ("endpoint", "whole", "components")
SELECT = ("SELECT COALESCE(SUM(-cents), 0) FROM ledger WHERE owner=? AND month=? "
          "AND account=? AND category=? AND batch<=? AND cents<0")
clock = time.perf_counter_ns
MS = 1_000_000


def units(card, policy):
    parts = card.parts()
    return tuple((p,) for p in parts) if policy == "components" else (parts,)


@dataclass
class Read:
    values: tuple
    start: int
    finish: int
    vm_ticks: int


def run_sql(conn, key):
    start = clock()
    ticks = 0

    def progress():
        nonlocal ticks
        ticks += 1
        return 0

    # Same scalar aggregate per period in every policy. UNION ALL packs an ordered
    # full comparison into one SQLite statement without an extra Python round trip.
    args = []
    for scope, month in key:
        args.extend((scope.owner, month, scope.account, scope.category, scope.snapshot))
    conn.set_progress_handler(progress, 1000)
    try:
        values = tuple(row[0] for row in conn.execute(" UNION ALL ".join([SELECT] * len(key)), args))
    finally:
        conn.set_progress_handler(None, 0)
    return Read(values, start, clock(), ticks)


def replay(db, trace, policy, oracle):
    # No worker receives the trace, final answer, or future revisions.
    conn = sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA cache_size=-16384")
    conn.execute("SELECT rootpage FROM sqlite_schema WHERE name='period'").fetchone()
    expected = expected_answer(trace.events[-1][1], oracle)
    cache, jobs, observed = {}, [], []
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        executor.submit(clock).result()  # Equal pre-started worker budget.
        cpu_start = time.process_time_ns()
        start = clock()
        for revision, (offset, card) in enumerate(trace.events):
            target = start + offset * MS
            while (remaining := target - clock()) > 0:
                time.sleep(remaining / 1e9)
            event_time = clock()
            wanted = units(card, policy)
            observed.append((event_time, wanted))
            final = revision == len(trace.events) - 1
            if policy == "endpoint" and not final:
                continue
            for key, future in list(cache.items()):
                if key not in wanted and future.cancel():
                    del cache[key]
            for key in wanted:
                if key not in cache:
                    future = executor.submit(run_sql, conn, key)
                    cache[key] = future
                    jobs.append((key, revision, future))

        # Only the endpoint gate can deliver. Rebind cached values to the final
        # ordered scopes and render the final view even if no new SQL was needed.
        values = tuple(v for key in wanted for v in cache[key].result().values)
        answer = (values[0] - values[1],) if card.view == "difference" else values
        correct = answer == expected
        verified = clock()
        executor.shutdown(wait=True)  # Count obsolete in-flight work through drain.
        cpu = time.process_time_ns() - cpu_start
    finally:
        executor.shutdown(wait=True)
        conn.close()

    completed = [(key, rev, f.result()) for key, rev, f in jobs if not f.cancelled()]
    # Classify against the last revision actually delivered when a query completed.
    stale_finished = 0
    for key, _, read in completed:
        then_wanted = next(keys for at, keys in reversed(observed) if at <= read.finish)
        stale_finished += key not in then_wanted
    discarded = [r for key, _, r in completed if key not in wanted]
    final_reused = sum(key in wanted and rev < revision for key, rev, _ in completed)
    return dict(trace=trace.name, family=trace.family, policy=policy, correct=int(correct),
                expected_cents="|".join(map(str, expected)), delivered_cents="|".join(map(str, answer)),
                # Anchor the primary metric to the common scheduled endpoint, so a
                # delayed event delivery cannot make a busy policy look quicker.
                ready_ms=round((verified - target) / MS, 4) if correct else None,
                endpoint_lag_ms=round((event_time - target) / MS, 4),
                process_cpu_ms=round(cpu / MS, 4), statements=len(completed),
                period_reads=sum(len(key) for key, _, _ in completed),
                vm_kticks=sum(r.vm_ticks for _, _, r in completed),
                cancelled_before_start=len(jobs) - len(completed),
                obsolete_at_finish=stale_finished, unused_at_final=len(discarded),
                unused_sql_ms=round(sum(r.finish - r.start for r in discarded) / MS, 4),
                final_units_from_earlier_revision=final_reused)


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def summarize(rows):
    ready = [r["ready_ms"] for r in rows if r["correct"]]
    return dict(replays=len(rows), verified=len(ready), wrong=len(rows) - len(ready),
                p50_ms=round(statistics.median(ready), 3) if ready else None,
                p95_ms=p95(ready) if ready else None,
                p95_endpoint_lag_ms=p95([r["endpoint_lag_ms"] for r in rows]),
                mean_cpu_ms=round(statistics.mean(r["process_cpu_ms"] for r in rows), 3),
                **{k: sum(r[k] for r in rows) for k in
                   ("statements", "period_reads", "vm_kticks", "cancelled_before_start",
                    "obsolete_at_finish", "unused_at_final", "final_units_from_earlier_revision")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=240000, help="postings before batch 2")
    parser.add_argument("--cases", type=int, default=5, help="held-out traces per family")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if min(args.rows, args.cases, args.repeats) < 1:
        parser.error("rows, cases and repeats must be positive")
    traces = make_traces("heldout", args.cases)
    dev = make_traces("dev", 1)
    encoded = json.dumps([asdict(t) for t in traces], sort_keys=True).encode()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp).resolve() / "synthetic.sqlite"
        oracle = build_ledger(db, args.rows)
        db_hash = hashlib.sha256(db.read_bytes()).hexdigest()
        for t in dev:
            for p in POLICIES:
                if not replay(db, t, p, oracle)["correct"]:
                    raise RuntimeError(f"Development check failed for {t.name} with {p}")
        # Rotate first position across repetitions of each trace. Shuffle trace
        # order each pass, independently of which card or correction is final.
        for rep in range(args.repeats):
            order = list(enumerate(traces))
            random.Random(745 + rep).shuffle(order)
            for i, trace in order:
                shift = (rep + i) % len(POLICIES)
                for policy in POLICIES[shift:] + POLICIES[:shift]:
                    rows.append(dict(rep=rep, **replay(db, trace, policy, oracle)))

    summary = dict(python=sys.version.split()[0], sqlite=sqlite3.sqlite_version,
                   platform=platform.platform(), processor=platform.processor(),
                   batch1_rows=args.rows, batch2_rows=576, traces=len(traces),
                   repeats=args.repeats, trace_sha256=hashlib.sha256(encoded).hexdigest(),
                   database_sha256=db_hash, dev_replays=len(dev) * len(POLICIES),
                   policies={p: summarize([r for r in rows if r["policy"] == p]) for p in POLICIES},
                   families={f: {p: summarize([r for r in rows if r["policy"] == p and r["family"] == f])
                                 for p in POLICIES} for f in sorted({t.family for t in traces})})
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.out / "runs.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary["policies"], indent=2))
    if any(not r["correct"] for r in rows):
        raise SystemExit("Incorrect endpoint answer(s), see runs.csv")


if __name__ == "__main__":
    main()
