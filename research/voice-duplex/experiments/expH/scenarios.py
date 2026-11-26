"""Synthetic event tapes and independently labelled answer targets."""

from dataclasses import dataclass, replace
from hashlib import blake2s
from random import Random

from replay import Event, Intent


@dataclass(frozen=True)
class Target:
    task: str
    version: int
    intent: Intent
    final_ms: int


@dataclass(frozen=True)
class Scenario:
    name: str
    events: tuple[Event, ...]
    targets: tuple[Target, ...]

    def with_tempo(self, percent):
        return Scenario(
            self.name,
            tuple(replace(event, at_ms=event.at_ms * percent // 100) for event in self.events),
            tuple(replace(target, final_ms=target.final_ms * percent // 100)
                  for target in self.targets),
        )


GROCERIES = Intent("groceries")
DINING = Intent("dining")
TRAVEL = Intent("travel")
LAST_MONTH = replace(GROCERIES, period="last_month")
BRIEF = replace(GROCERIES, view="brief")
OTHER_OWNER = replace(GROCERIES, owner="owner-b")
ADD = replace(GROCERIES, tool="transaction_propose")
UNKNOWN = replace(GROCERIES, tool="unregistered_tool")


def revision_storm():
    candidates = (GROCERIES, DINING, TRAVEL, LAST_MONTH)
    events = tuple(Event(100 + 370 * index, "partial", "a", index + 1, candidates[index % 4])
                   for index in range(12))
    final = Event(4_300, "final", "a", 13, Intent("transport"))
    return Scenario("revision_storm", (*events, final), (Target("a", 13, final.intent, 4_300),))


FOCUSED = (
    Scenario("steady", (
        Event(150, "partial", "a", 1, GROCERIES),
        Event(350, "partial", "a", 2, GROCERIES),
        Event(900, "final", "a", 2, GROCERIES),
    ), (Target("a", 2, GROCERIES, 900),)),
    Scenario("late_correction", (
        Event(100, "partial", "a", 1, GROCERIES),
        Event(740, "partial", "a", 2, LAST_MONTH),
        Event(920, "final", "a", 2, LAST_MONTH),
        Event(960, "final", "a", 1, GROCERIES),
        Event(1_010, "final", "a", 2, LAST_MONTH),
    ), (Target("a", 2, LAST_MONTH, 920),)),
    Scenario("return_to_prior_read", (
        Event(50, "partial", "a", 1, GROCERIES),
        Event(450, "partial", "a", 2, DINING),
        Event(850, "partial", "a", 3, GROCERIES),
        Event(1_150, "final", "a", 3, GROCERIES),
    ), (Target("a", 3, GROCERIES, 1_150),)),
    Scenario("reply_style_revision", (
        Event(100, "partial", "a", 1, GROCERIES),
        Event(390, "partial", "a", 2, BRIEF),
        Event(950, "final", "a", 2, BRIEF),
    ), (Target("a", 2, BRIEF, 950),)),
    Scenario("incomplete_revision", (
        Event(100, "partial", "a", 1, GROCERIES),
        Event(410, "partial", "a", 2),
        Event(500, "final", "a", 1, GROCERIES),
        Event(700, "partial", "a", 3, LAST_MONTH),
        Event(940, "final", "a", 3, LAST_MONTH),
    ), (Target("a", 3, LAST_MONTH, 940),)),
    Scenario("confirmed_priority", (
        Event(30, "partial", "a", 1, GROCERIES),
        Event(55, "partial", "c", 1, DINING),
        Event(370, "final", "b", 1, TRAVEL),
        Event(820, "final", "a", 1, GROCERIES),
        Event(900, "final", "c", 1, DINING),
    ), (Target("a", 1, GROCERIES, 820), Target("b", 1, TRAVEL, 370),
        Target("c", 1, DINING, 900))),
    Scenario("shared_read_cancel", (
        Event(50, "partial", "a", 1, GROCERIES),
        Event(80, "partial", "b", 1, BRIEF),
        Event(360, "cancel", "a"),
        Event(380, "status", "b"),
        Event(400, "final", "a", 2, DINING),
        Event(600, "final", "b", 1, BRIEF),
    ), (Target("b", 1, BRIEF, 600),)),
    Scenario("shared_read_delivery", (
        Event(110, "final", "a", 1, GROCERIES),
        Event(140, "final", "b", 1, BRIEF),
    ), (Target("a", 1, GROCERIES, 110), Target("b", 1, BRIEF, 140))),
    Scenario("owner_scope", (
        Event(110, "final", "a", 1, GROCERIES),
        Event(140, "final", "b", 1, OTHER_OWNER),
    ), (Target("a", 1, GROCERIES, 110), Target("b", 1, OTHER_OWNER, 140))),
    Scenario("targeted_barge_and_cancel", (
        Event(100, "final", "a", 1, GROCERIES),
        Event(120, "final", "b", 1, DINING),
        Event(290, "status", "b"),
        Event(600, "speech_start"),
        Event(640, "cancel", "a"),
        Event(700, "speech_end"),
    ), (Target("b", 1, DINING, 120),)),
    Scenario("playback_only_barge", (
        Event(100, "final", "a", 1, GROCERIES),
        Event(310, "final", "b", 1, DINING),
        Event(600, "speech_start"),
        Event(610, "status", "b"),
        Event(700, "speech_end"),
    ), (Target("a", 1, GROCERIES, 100), Target("b", 1, DINING, 310))),
    Scenario("ambiguous_command", (
        Event(100, "final", "a", 1, GROCERIES),
        Event(120, "final", "b", 1, DINING),
        Event(300, "cancel"),
        Event(310, "status"),
        Event(320, "final", version=2, intent=LAST_MONTH),
    ), (Target("a", 1, GROCERIES, 100), Target("b", 1, DINING, 120))),
    Scenario("correction_at_amount", (
        Event(100, "final", "a", 1, GROCERIES),
        Event(640, "final", "a", 2, LAST_MONTH),
    ), (Target("a", 2, LAST_MONTH, 640),)),
    Scenario("same_read_revision_at_amount", (
        Event(100, "final", "a", 1, GROCERIES),
        Event(640, "final", "a", 2, BRIEF),
    ), (Target("a", 2, BRIEF, 640),)),
    Scenario("cancel_at_amount", (
        Event(100, "final", "a", 1, GROCERIES),
        Event(640, "cancel", "a"),
    ), ()),
    Scenario("correction_after_amount", (
        Event(100, "final", "a", 1, GROCERIES),
        Event(650, "final", "a", 2, LAST_MONTH),
    ), (Target("a", 1, GROCERIES, 100), Target("a", 2, LAST_MONTH, 650))),
    Scenario("source_change_at_amount", (
        Event(100, "final", "a", 1, GROCERIES),
        Event(640, "source", version=2),
    ), (Target("a", 1, GROCERIES, 100),)),
    Scenario("source_change_at_completion", (
        Event(100, "final", "a", 1, GROCERIES),
        Event(520, "source", version=2),
        Event(550, "source", version=1),
    ), (Target("a", 1, GROCERIES, 100),)),
    Scenario("read_becomes_write", (
        Event(70, "partial", "a", 1, GROCERIES),
        Event(570, "partial", "a", 2, ADD),
        Event(720, "final", "a", 2, ADD),
        Event(820, "final", "b", 1, UNKNOWN),
    ), ()),
    Scenario("wrong_upstream_final", (
        Event(120, "partial", "a", 1, GROCERIES),
        Event(760, "final", "a", 1, GROCERIES),
    ), (Target("a", 1, LAST_MONTH, 760),)),
    revision_storm(),
)


@dataclass(frozen=True)
class Profile:
    name: str
    slots: int
    cancel_ms: int
    read_ms: tuple[int, int]

    def duration(self, key, seed):
        # Common random numbers by episode and read key, independent of dispatch order.
        sample = int.from_bytes(blake2s(repr((seed, key)).encode(), digest_size=4).digest(), "big")
        low, high = self.read_ms
        return low + sample % (high - low + 1)


FOCUSED_PROFILE = Profile("focused", 2, 180, (420, 420))
PROFILES = (
    Profile("default", 2, 180, (340, 900)),
    Profile("fast_reads", 2, 180, (25, 90)),
    Profile("one_worker", 1, 180, (340, 900)),
    Profile("slow_cancel", 2, 800, (340, 900)),
)

# Counts define an intentionally constructed workload and are not prevalence estimates.
WORKLOAD = {
    "steady": 72,
    "late_correction": 36,
    "return_to_prior_read": 24,
    "reply_style_revision": 16,
    "incomplete_revision": 16,
    "confirmed_priority": 32,
    "shared_read_cancel": 12,
    "shared_read_delivery": 8,
    "owner_scope": 8,
    "ambiguous_command": 8,
    "read_becomes_write": 8,
    "source_change_at_completion": 16,
}
SEED = 20261126


def mixed_tapes():
    rng = Random(SEED)
    for scenario in FOCUSED:
        for _ in range(WORKLOAD.get(scenario.name, 0)):
            yield scenario.with_tempo(rng.randint(80, 125)), rng.getrandbits(32)
