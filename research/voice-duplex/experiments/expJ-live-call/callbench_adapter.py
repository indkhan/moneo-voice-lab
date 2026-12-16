"""CallBench v0 arm adapter for the integrated expJ + expL call (Plan item 4).

Implements `expS-callbench/arm_interface.py`'s `CallBenchArm` protocol directly:
  - `arm_id`, `metadata`
  - `start_call(ctx)` -> fresh per-call `LiveSession` + `SessionCall` bound to `ctx.backend`,
    `ctx.ontology`, and `ctx.initial_ledger_version`
  - `step(mic_pcm, at) -> bytes` -> non-blocking 20 ms tick (tracks per-tick deadline misses)
  - `on_ledger_update(ledger_version, at)` -> immediate ledger snapshot fence notification
  - `drain_events()` -> structured events including `clarify_prompt` and `proposal_prompt`
  - `end_call() -> dict` -> releases per-call workers and returns GPU/timing/session telemetry

Reusable heavy models (Nemotron recognizer, Q3 student controller) stay warm across calls
within one arm instance while per-call session, recognition, and controller state reset cleanly.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from audio import EndpointASRRecognizer, NemotronRecognizer, recognizer as whisper_recognizer, speak
from call import END_FRAMES, SILENCE
from gpu_budget import GpuBudgetMonitor
from live_call import NEMOTRON_PATH, REPO_ROOT, resolve_locked_student
from session_call import SessionCall, make_interpreter

CONFIRM_ASR_MODELS = {
    "parakeet-v3": REPO_ROOT / "audio" / "moneo-voice-tests" / "models" / "parakeet-tdt-0.6b-v3" / "parakeet-tdt-0.6b-v3-Q8_0.gguf",
    "parakeet-ultra": REPO_ROOT / "audio" / "moneo-voice-tests" / "models" / "parakeet-ultra" / "parakeet-ultra-Q8_0.gguf",
    "parakeet-unified": REPO_ROOT / "audio" / "moneo-voice-tests" / "models" / "parakeet-unified-en-0.6b" / "parakeet-unified-en-0.6b-Q8_0.gguf",
    "rumble-2-flash": REPO_ROOT / "audio" / "experiments" / "expM" / "rumble-6a3c0435743af7d01bc2111a1698f4c73b194ab5.gguf",
}

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expL-session-engine"))
from live_session import LiveSession, SessionPolicy  # noqa: E402
from protocol import BackendEvent  # noqa: E402


class _BackendAdapter:
    """Normalizes CallBenchBackend events to expL protocol.BackendEvent if needed."""

    def __init__(self, backend: Any):
        self._inner = backend
        self.capabilities = getattr(backend, "capabilities", frozenset({"cancel", "revise"}))

    def connect(self, emit):
        def _forward(ev):
            payload = dict(getattr(ev, "payload", {}) or {})
            if hasattr(ev, "ledger_version") and "ledger_version" not in payload:
                payload["ledger_version"] = ev.ledger_version
            if isinstance(ev, BackendEvent) and payload == ev.payload:
                emit(ev)
            else:
                emit(BackendEvent(
                    kind=ev.kind,
                    attempt_id=getattr(ev, "attempt_id", ""),
                    task_id=getattr(ev, "task_id", ""),
                    revision=int(getattr(ev, "revision", 0)),
                    payload=payload,
                ))

        self._inner.connect(_forward)

    def submit(self, request):
        return self._inner.submit(request)

    def cancel(self, attempt_id: str):
        return self._inner.cancel(attempt_id)

    def revise(self, attempt_id: str, request) -> bool:
        return bool(self._inner.revise(attempt_id, request))

    def poll(self, now: float):
        if hasattr(self._inner, "poll"):
            return self._inner.poll(now)
        return 0

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class IntegratedCallArm:
    """CallBenchArm wrapper around SessionCall + expL LiveSession."""

    def __init__(
        self,
        *,
        interpreter: str = "rules",
        lm_model: str = "qwen3:1.7b",
        asr: str = "nemotron",
        asr_model: str | Path | None = None,
        controller: str = "student",
        controller_threshold: float = 0.5,
        controller_threads: int = 2,
        phrasing: str = "label-first",
        allow_writes: bool = True,
        threshold: float = 0.009,
        turn_end: str | None = "smart-turn-sava",
        end_frames: int | None = None,
        turn_end_fn=None,
        cut_policy: str = "span-safe-repair",
        tts: str = "sapi",
        stream_tts: bool = False,
        confirm_asr: str = "none",
        confirm_asr_backend: str = "gpu",
        use_aec: bool = True,
        synthesize=None,
        recognize=None,
        stream_recognize=None,
        arm_id: str | None = None,
        enforce_gpu_budget: bool = True,
    ):
        self.interpreter_name = interpreter
        self.lm_model = lm_model
        self.asr_name = asr
        self.controller_spec = controller
        self.phrasing = phrasing
        self.allow_writes = allow_writes
        self.threshold = threshold
        self.turn_end_spec = turn_end
        self._owns_turn_end = False
        if turn_end_fn is not None:
            self.turn_end_fn = turn_end_fn
            self.end_frames = end_frames if end_frames is not None else END_FRAMES
        elif end_frames is not None and turn_end is None:
            self.turn_end_fn = None
            self.end_frames = end_frames
        else:
            from turn_end import make_turn_end
            ef, te_fn = make_turn_end(turn_end or "smart-turn-sava")
            self.end_frames = end_frames if end_frames is not None else ef
            self.turn_end_fn = te_fn
            self._owns_turn_end = te_fn is not None
        self.cut_policy = cut_policy
        self.span_safe_cut = cut_policy in ("span-safe-repair", "span-safe")
        self.repair_prefix = cut_policy in ("span-safe-repair", "cut-repair")
        self.tts_name = tts
        self.stream_tts = bool(stream_tts)
        self.use_aec = bool(use_aec)
        # Measure desktop GPU baseline ONCE BEFORE loading any GPU models (confirm ASR / SLM)
        # so multi-call suites compare every call against the true idle desktop baseline!
        self._check_ollama = interpreter in ("lm", "qwen-1.7b")
        _init_mon = GpuBudgetMonitor(check_ollama=self._check_ollama, enforce=enforce_gpu_budget)
        self._gpu_baseline = _init_mon.measure_baseline()
        _init_mon.close()

        self.confirm_asr_name = confirm_asr
        self._owns_confirm_rec = False
        self._confirm_recognize = None
        if confirm_asr and confirm_asr != "none":
            cpath = CONFIRM_ASR_MODELS.get(confirm_asr)
            if cpath is None or not cpath.is_file():
                raise RuntimeError(f"Unknown or missing confirm ASR model {confirm_asr!r}: {cpath}")
            self._confirm_recognize = EndpointASRRecognizer(cpath, backend=confirm_asr_backend)
            self._owns_confirm_rec = True
        if synthesize is not None:
            self.synthesize = synthesize
        elif tts == "sapi":
            self.synthesize = speak
        else:
            from tts_engines import make_tts
            self.synthesize = make_tts(tts)
        self._stream_synthesize = (
            self.synthesize.stream
            if (self.stream_tts and hasattr(self.synthesize, "stream"))
            else None
        )
        self.enforce_gpu_budget = enforce_gpu_budget

        self.arm_id = arm_id or f"integrated_{interpreter}_{asr}_{controller}"
        self._owns_stream_rec = False
        self._owns_controller = False
        self.student_sha: str | None = None

        # Recognizer (shared across calls; reset per turn)
        if recognize is not None or stream_recognize is not None:
            self._recognize = recognize
            self._stream_recognize = stream_recognize
        elif asr == "nemotron":
            self._recognize = None
            self._stream_recognize = NemotronRecognizer(asr_model or NEMOTRON_PATH)
            self._owns_stream_rec = True
        elif asr == "whisper":
            self._recognize = whisper_recognizer(str(asr_model or "tiny.en"), download=False)
            self._stream_recognize = None
        else:
            raise ValueError(f"Unsupported ASR: {asr}")

        # Barge-in controller config (instantiated fresh per call in start_call for zero cross-call bleed)
        self._controller = None
        self._controller_spec: str | None = None
        self._controller_threshold = controller_threshold
        self._controller_threads = controller_threads
        if controller and controller != "none":
            spec = controller
            if spec == "student":
                spec, self.student_sha = resolve_locked_student()
            self._controller_spec = spec

        self._interpreter = make_interpreter(interpreter, lm_model)
        self._warmed_shared_mib: float | None = None
        self._warmed_up = False
        self._gpu_monitor: GpuBudgetMonitor | None = None
        self._call: SessionCall | None = None
        self._session: LiveSession | None = None
        self._call_id: str | None = None
        self._pending_events: list[dict[str, Any]] = []

        self.metadata: dict[str, Any] = {
            "arm_id": self.arm_id,
            "engine": "session",
            "interpreter": interpreter,
            "lm_model": lm_model if interpreter in ("lm", "qwen-1.7b") else None,
            "asr": asr,
            "controller": controller,
            "student_sha": self.student_sha[:12] if self.student_sha else None,
            "phrasing": phrasing,
            "tts": self.tts_name if synthesize is None else getattr(self.synthesize, "__name__", str(self.synthesize)),
            "stream_tts": self.stream_tts,
            "confirm_asr": self.confirm_asr_name,
            "use_aec": self.use_aec,
            "cut_policy": self.cut_policy,
            "turn_end": self.turn_end_spec or ("custom" if self.turn_end_fn else f"energy_{self.end_frames * 20}ms"),
            "end_frames": self.end_frames,
            "allow_writes": allow_writes,
        }

    def start_call(self, ctx: Any) -> None:
        """Create a fresh per-call LiveSession + SessionCall bound to ctx."""
        if self._call is not None:
            self.end_call()
        self._call_id = getattr(ctx, "call_id", "call")
        self._pending_events = []

        if self._controller_spec is not None:
            if self._controller_spec in ("head-int8", "head-gpu") or self._controller_spec.startswith("student:"):
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expQ-controller-distill"))
                from q_adapter import ExperimentController as CtlCls
            else:
                from overlap import OverlapController as CtlCls
            self._controller = CtlCls(self._controller_spec, self._controller_threshold, self._controller_threads)
            self._owns_controller = True

        self._gpu_monitor = GpuBudgetMonitor(
            check_ollama=self._check_ollama,
            enforce=self.enforce_gpu_budget,
        )
        self._gpu_monitor.baseline = dict(self._gpu_baseline)
        self._gpu_monitor.start()
        if not self._warmed_up and hasattr(self._interpreter, "warm_up"):
            self._interpreter.warm_up()
            self._gpu_monitor.mark_warmed()
            self._warmed_shared_mib = self._gpu_monitor._warmed_shared_mib
            self._warmed_up = True
        elif self._warmed_shared_mib is not None:
            self._gpu_monitor._warmed_shared_mib = self._warmed_shared_mib

        backend = _BackendAdapter(ctx.backend)
        ontology = dict(getattr(ctx, "ontology", {}) or {})
        init_ver = int(getattr(ctx, "initial_ledger_version", 1))
        policy = SessionPolicy(
            phrasing=self.phrasing,
            allow_writes=self.allow_writes,
            inter_reply_gap_s=0.72,
            repair_prefix=self.repair_prefix,
        )
        self._session = LiveSession(
            backend,
            policy,
            ontology=ontology or None,
            initial_ledger_version=init_ver,
        )
        self._call = SessionCall(
            self._recognize,
            self.synthesize,
            self.threshold,
            phrasing=self.phrasing,
            stream_recognize=self._stream_recognize,
            controller=self._controller,
            interpreter=self._interpreter,
            session=self._session,
            end_frames=self.end_frames,
            turn_end_fn=self.turn_end_fn,
            span_safe_cut=self.span_safe_cut,
            use_aec=self.use_aec,
            confirm_recognize=self._confirm_recognize,
            stream_synthesize=self._stream_synthesize,
        )

    def step(self, mic_pcm: bytes, at: float) -> bytes:
        if self._call is None:
            return SILENCE
        out_pcm, _ = self._call.step(mic_pcm, at)
        return out_pcm

    def on_ledger_update(self, ledger_version: int, at: float) -> None:
        if self._session is None:
            return
        self._session._enqueue_backend_event(
            BackendEvent("ledger", payload={"version": int(ledger_version)})
        )
        self._session.tick(at)

    def drain_events(self) -> list[dict[str, Any]]:
        if self._call is None:
            return []
        raw = self._call.drain_events()
        out: list[dict[str, Any]] = []
        for ev in raw:
            out.append(ev)
            if ev.get("event") == "reply":
                if ev.get("kind") == "clarify":
                    out.append({"event": "clarify_prompt", "at": ev["at"], "speech": ev.get("speech")})
                elif ev.get("kind") == "approval_prompt":
                    out.append({
                        "event": "proposal_prompt",
                        "at": ev["at"],
                        "proposal_id": ev.get("proposal_id"),
                        "speech": ev.get("speech"),
                    })
        return out

    def end_call(self) -> dict[str, Any]:
        telemetry: dict[str, Any] = {"call_id": self._call_id, "arm_id": self.arm_id}
        if self._call is not None:
            self._call.close()
            telemetry["timing"] = self._call.timing_stats()
            telemetry["session_stats"] = dict(self._session.stats) if self._session else {}
            if hasattr(self._interpreter, "summary_stats"):
                telemetry["interpreter_stats"] = self._interpreter.summary_stats()
            else:
                telemetry["interpreter_stats"] = dict(getattr(self._interpreter, "stats", {}))
            if self._controller is not None:
                telemetry["controller_stats"] = self._controller.stats()
                if self._owns_controller:
                    self._controller.close()
                    self._controller = None
            if self.turn_end_fn is not None and hasattr(self.turn_end_fn, "stats"):
                telemetry["turn_end_stats"] = self.turn_end_fn.stats()
            self._call = None
            self._session = None
        if self._gpu_monitor is not None:
            gpu_rep = self._gpu_monitor.stop()
            self._gpu_monitor.close()
            self._gpu_monitor = None
            telemetry["gpu_budget"] = gpu_rep
        return telemetry

    def close(self) -> None:
        if self._call is not None:
            self.end_call()
        if self._owns_controller and self._controller is not None:
            self._controller.close()
            self._controller = None
        if self._owns_turn_end and self.turn_end_fn is not None and hasattr(self.turn_end_fn, "close"):
            self.turn_end_fn.close()
            self.turn_end_fn = None
        if self._owns_stream_rec and self._stream_recognize is not None:
            self._stream_recognize.close()
            self._stream_recognize = None
        if self._owns_confirm_rec and self._confirm_recognize is not None:
            self._confirm_recognize.close()
            self._confirm_recognize = None
