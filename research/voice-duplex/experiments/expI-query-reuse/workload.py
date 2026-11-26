"""Deterministic typed-card traces, an append-only EUR ledger and a Python oracle."""

import random
import sqlite3
from collections import Counter
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Scope:
    owner: int
    account: int
    category: int
    snapshot: int = 1


@dataclass(frozen=True)
class Card:
    scope: Scope
    months: tuple[int, ...]
    view: str = "totals"

    def parts(self):
        return tuple((self.scope, month) for month in self.months)


@dataclass(frozen=True)
class Trace:
    name: str
    family: str
    # Time since first card in milliseconds. The last event is the endpoint.
    events: tuple[tuple[int, Card], ...]


FAMILIES = (
    "single_stable", "pair_stable", "first_month_at_endpoint",
    "second_month_at_endpoint", "category_at_endpoint", "account_at_endpoint",
    "snapshot_at_endpoint", "view_at_endpoint", "extend_at_endpoint",
    "two_early_edits", "rapid_revert", "endpoint_only",
)


def make_traces(split, count):
    rng = random.Random({"dev": 1847, "heldout": 99731}[split])
    owners = (0,) if split == "dev" else (1, 2, 3)
    traces = []
    for case in range(count):
        for family in FAMILIES:
            scope = Scope(rng.choice(owners), rng.randrange(3), rng.randrange(4))
            first, second, third, fourth = rng.sample(range(12), 4)
            base = Card(scope, (first, second))
            end = rng.choice((18, 28, 45)) + rng.randrange(5)
            if family == "single_stable":
                base = replace(base, months=(first,))
            final = base
            middle = []
            if family == "first_month_at_endpoint":
                final = replace(base, months=(third, second))
            elif family == "second_month_at_endpoint":
                final = replace(base, months=(first, third))
            elif family == "category_at_endpoint":
                final = replace(base, scope=replace(scope, category=(scope.category + 1) % 4))
            elif family == "account_at_endpoint":
                final = replace(base, scope=replace(scope, account=(scope.account + 1) % 3))
            elif family == "snapshot_at_endpoint":
                final = replace(base, scope=replace(scope, snapshot=2))
            elif family == "view_at_endpoint":
                final = replace(base, view="difference")
            elif family == "extend_at_endpoint":
                final, base = base, replace(base, months=(first,))
            elif family == "two_early_edits":
                middle = [(end // 2, replace(base, months=(third, second))),
                          (end - 2, replace(base, months=(third, fourth)))]
                final = middle[-1][1]
            elif family == "rapid_revert":
                middle = [(end - 1, replace(base, months=(first, third)))]
            events = [] if family == "endpoint_only" else [(0, base), *middle]
            events.append((end, final))
            traces.append(Trace(f"{split}-{case:02}-{family}", family, tuple(events)))
    rng.shuffle(traces)
    return traces


def build_ledger(path, rows):
    # A snapshot includes all postings through its batch. Every scope has a batch-2
    # spend so a stale snapshot can never accidentally equal the current total.
    rng = random.Random(312079)
    totals = Counter()

    def postings():
        for i in range(rows):
            yield (rng.randrange(4), rng.randrange(3), rng.randrange(4), rng.randrange(12),
                   1, rng.choice((-1, -1, -1, 1)) * rng.randint(1, 50_000))
        for owner in range(4):
            for account in range(3):
                for category in range(4):
                    for month in range(12):
                        yield owner, account, category, month, 2, -rng.randint(1, 2_000)

    def counted():
        for owner, account, category, month, batch, cents in postings():
            if cents < 0:
                for snapshot in range(batch, 3):
                    totals[Scope(owner, account, category, snapshot), month] -= cents
            yield owner, account, category, month, batch, cents

    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE ledger (owner INT, account INT, category INT, month INT,"
                     " batch INT, cents INT)")
        conn.executemany("INSERT INTO ledger VALUES (?,?,?,?,?,?)", counted())
        conn.execute("CREATE INDEX period ON ledger(owner, month)")
        conn.commit()
    finally:
        conn.close()
    return totals


def expected_answer(card, oracle):
    amounts = tuple(oracle[card.scope, month] for month in card.months)
    if card.view == "difference":
        return (amounts[0] - amounts[1],)
    return amounts
