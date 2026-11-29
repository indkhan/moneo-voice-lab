"""Generic contract between the foreground voice engine and any reasoning backend.

The foreground never imports a backend's types. A backend receives a
self-contained request (natural-language text plus optional structured slots),
streams events tagged with the attempt that produced them, and accepts
cancellation and, if it advertises the capability, in-place revision.
Every event carries the task revision it answers so the engine can fence it.
"""

from dataclasses import dataclass, field
from typing import Callable, Protocol


@dataclass(frozen=True)
class Request:
    task_id: str
    revision: int
    attempt_id: str
    kind: str                      # "read", "investigate", "chat"
    text: str                      # self-contained description for an arbitrary backend
    slots: tuple = ()              # optional structured arguments as ((key, value), ...)

    def slot(self, key, default=None):
        return dict(self.slots).get(key, default)


@dataclass(frozen=True)
class BackendEvent:
    kind: str                      # "progress", "result", "error", "ledger"
    attempt_id: str = ""
    task_id: str = ""
    revision: int = 0
    payload: dict = field(default_factory=dict, hash=False, compare=False)


class Backend(Protocol):
    capabilities: frozenset        # e.g. {"cancel", "revise"}

    def connect(self, emit: Callable[[BackendEvent], None]) -> None: ...
    def submit(self, request: Request) -> None: ...
    def cancel(self, attempt_id: str) -> None: ...
    def revise(self, attempt_id: str, request: Request) -> bool: ...
