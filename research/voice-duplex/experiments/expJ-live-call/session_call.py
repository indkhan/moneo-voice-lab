"""The integrated call: expJ audio and turn taking driving expL sessions (council plan item 4).

Differences from `call.Call` (kept unchanged as the legacy baseline arm):
- Speech, tasks and delivery have separate lifecycles. A barge-in stops playback only. Recognition of
  earlier utterances and backend tasks keep running (plan.md; LOG 31: cancelling lost 66% of tasks).
- Each final transcript goes through an interpreter (`rules` control, `lm` proposer + verifier, or
  `legacy-regex` historical reference) on a dedicated non-blocking worker thread into an expL
  `LiveSession` over a `protocol.Backend`. Several requests can be in flight; corrections revise
  the right task; results finish out of order; writes require explicit current-revision approval.
- Speech is planned by the session. Every plan passes the revision and ledger fence before playback
  starts and on every frame while it plays; a stale reply is cut at once and the current one queued.
- A reply cut before its figure was heard is redelivered (labelled, so the caller knows which task).
- Recognition, interpretation, and synthesis run on separate workers so the 20 ms audio loop never blocks.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
from time import perf_counter

import numpy as np

from aec import NLMSAcousticEchoCanceller
from call import END_FRAMES, FRAME_MS, SILENCE, Call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expL-session-engine"))
from interpreter import LMInterpreter, LegacyRegexInterpreter, RulesInterpreter, amounts, apply  # noqa: E402
from ledger_backend import LedgerBackend, SyntheticLedger  # noqa: E402
from live_session import LiveSession, SessionPolicy  # noqa: E402

# A cut counts as having delivered the figure only when almost the whole reply played.
# Label-first replies end with the figure, so this is conservative: a doubtful cut is redelivered.
FIGURE_HEARD_FRACTION = 0.97


class Transcript:
    def __init__(self, transcript: str, stt_ms: float):
        self.transcript, self.stt_ms = transcript, stt_ms


def make_session(
    delays=None,
    default_delay_ms: float = 200.0,
    ledger=None,
    policy: SessionPolicy | None = None,
    emit=None,
    *,
    deliver_cancelled: bool = False,
    phrasing: str = "label-first",
    allow_writes: bool = True,
):
    backend = LedgerBackend(
        ledger or SyntheticLedger.default(),
        default_delay_ms=default_delay_ms,
        delays=delays,
        deliver_cancelled=deliver_cancelled,
        now_fn=lambda: 0.0,
    )
    pol = policy or SessionPolicy(phrasing=phrasing, allow_writes=allow_writes, inter_reply_gap_s=0.72)
    return LiveSession(backend, pol, emit_event=emit)


def make_interpreter(name: str, model: str | None = None):
    if name in ("rules", "tagger-rules"):
        return RulesInterpreter()
    if name in ("lm", "qwen-1.7b"):
        return LMInterpreter(model or "qwen3:1.7b")
    if name == "legacy-regex":
        return LegacyRegexInterpreter()
    if name.startswith("slm-") or name.startswith("hybrid-"):
        expw_dir = Path(__file__).resolve().parents[1] / "expW-slm-interpreter"
        if str(expw_dir) not in sys.path:
            sys.path.insert(0, str(expw_dir))
        from slm_proposer import SLM_DIRS, FineTunedSLMInterpreter, HybridSLMInterpreter

        key = name.split("-", 1)[1]
        model_dir = Path(model) if (model and Path(model).is_dir()) else SLM_DIRS.get(key)
        if model_dir is None:
            raise ValueError(f"Unknown SLM key {key!r} (expected one of {sorted(SLM_DIRS)} or a local dir)")
        if name.startswith("hybrid-"):
            return HybridSLMInterpreter(model_dir=model_dir)
        return FineTunedSLMInterpreter(model_dir=model_dir, name=name)
    raise ValueError(f"Unknown interpreter: {name}")


class SessionCall(Call):
    def __init__(
        self,
        recognize,
        synthesize,
        threshold: float = 0.009,
        *,
        phrasing: str = "label-first",
        stream_recognize=None,
        controller=None,
        interpreter=None,
        session: LiveSession | None = None,
        end_frames: int = END_FRAMES,
        turn_end_fn=None,
        span_safe_cut: bool = True,
        use_aec: bool = True,
        confirm_recognize=None,
        stream_synthesize=None,
    ):
        aec = NLMSAcousticEchoCanceller() if use_aec else None
        super().__init__(
            recognize,
            synthesize,
            threshold,
            phrasing,
            stream_recognize=stream_recognize,
            controller=controller,
            end_frames=end_frames,
            turn_end_fn=turn_end_fn,
            cancel_pending=False,
            aec=aec,
        )
        self.span_safe_cut = bool(span_safe_cut)
        self.confirm_recognize = confirm_recognize
        self.stream_synthesize = stream_synthesize
        self._deferred_cut: dict | None = None
        self._last_fragment: tuple[str, float, dict] | None = None
        self._last_out_frame: bytes = SILENCE
        self._tts_stream: dict | None = None  # active incremental TTS stream state
        self.interpreter = interpreter or RulesInterpreter()
        self.session = session or make_session(phrasing=phrasing, emit=self._session_event)
        if session is not None and session._emit_event is None:
            session._emit_event = self._session_event
        self.interpret_worker = ThreadPoolExecutor(max_workers=1)
        self.voice = ThreadPoolExecutor(max_workers=1)
        self.recognitions = deque()         # (turn, cancelled, future), collected in utterance order
        self.pending_transcripts = deque()  # (turn, Transcript), interpreted strictly FIFO
        self.interpret_job = None           # (turn, Transcript, future)
        self.tts_job = None                 # (plan, future)
        self.speaking = None                # the plan whose audio is currently playing
        self.now = 0.0
        self._step_ms: list[float] = []
        self.missed_deadlines = 0

    def close(self):
        super().close()
        self.interpret_worker.shutdown(wait=True, cancel_futures=True)
        self.voice.shutdown(wait=True, cancel_futures=True)

    def _session_event(self, event: str, at: float, fields: dict):
        self.events.put({"event": "session_" + event, "at": at, "turn": self.turn, **fields})

    # Recognition only; the session decides what to say.
    def speak_reply(self, transcript: str, stt_ms: float, cancelled):
        if cancelled.is_set() or not transcript:
            return None
        return Transcript(transcript, stt_ms)

    def cut(self, at: float, **fields):
        """No-cancel barge-in: stop playback only. Pending recognitions and tasks continue.

        Under `span_safe_cut=True` (Plan item 5), if a barge-in lands inside the post-currency
        cents tail of a nonzero-cent result (`0.45 <= played/total < 0.97`, remaining <= 1.4 s),
        let only the trailing cents words finish while immediately starting full-duplex caller
        recording — preventing truncated wrong integers like "52 euros" for 52.40.
        """
        played = self.offset
        total = len(self.playback)
        plan = self.speaking
        if (
            self.span_safe_cut
            and plan is not None
            and plan.kind == "result"
            and total > 0
        ):
            cents = int(plan.meta.get("amount_cents") or 0)
            played_ms = played / len(SILENCE) * FRAME_MS
            frac = played / total
            rem_ms = (total - played) / len(SILENCE) * FRAME_MS
            streaming_tail = self._tts_stream is not None and played_ms >= 1000.0
            buffered_tail = self._tts_stream is None and 0.40 <= frac < FIGURE_HEARD_FRACTION and rem_ms <= 1800.0
            if (cents % 100) != 0 and (streaming_tail or buffered_tail):
                self._deferred_cut = {"at": at, "fields": dict(fields), "speech_id": plan.speech_id}
                self.emit(
                    "span_safe_defer", at,
                    speech_id=plan.speech_id, task_id=plan.task_id,
                    played_ms=played // len(SILENCE) * FRAME_MS,
                    remaining_ms=round(rem_ms, 1),
                    **fields,
                )
                self.session.on_barge_in(at)
                return

        self._deferred_cut = None
        self._cancel_active_tts_stream()
        self.emit("barge_in", at, played_ms=played // len(SILENCE) * FRAME_MS, **fields)
        self.playback = b""
        self.offset = 0
        self.playing_since = None
        self.speaking = None
        if plan is not None:
            heard = total > 0 and played / total >= FIGURE_HEARD_FRACTION
            self.session.on_speech_cut(plan, "barge", at, figure_heard=heard)
            self.emit(
                "speech_cut", at,
                speech_id=plan.speech_id, kind=plan.kind, task_id=plan.task_id,
                figure_heard=heard,
            )
        self.session.on_barge_in(at)

    def _caller_active(self) -> bool:
        return self.utterance is not None or self.streak > 0

    def _is_incomplete_fragment(self, action: dict) -> bool:
        k = action.get("kind")
        if k == "abstain" and action.get("reason") in ("not_understood", "unknown_category"):
            return True
        if k == "clarify" and action.get("clarify_kind") == "slot":
            return True
        return False

    def _cancel_active_tts_stream(self) -> None:
        if self._tts_stream is not None:
            self._tts_stream["cancel"].set()
            self._tts_stream = None

    def _run_interpret(self, transcript: str, context: dict, prev_fragment: tuple[str, float, dict] | None = None, turn_pcm: bytes | None = None):
        start = perf_counter()
        confirm_used = None
        action = self.interpreter.interpret(transcript, context) if transcript else {"kind": "abstain", "reason": "no_transcript"}
        stitched_from = None

        # Selective secondary ASR rescue/confirm-check (e.g. Parakeet TDT v3 Vulkan, ~120 ms):
        # 1) Rescue empty/garbled/abstained turns (e.g. "Firmed", "no_transcript", "Actually look at instead.")
        # 2) Cross-verify high-stakes financial write amounts so misheard digits trigger safe confirmation.
        if self.confirm_recognize is not None and turn_pcm:
            needs_rescue = (
                action.get("kind") == "abstain"
                and action.get("reason") in (
                    "no_transcript", "not_understood", "unknown_category", "mixed_read_write",
                    "transfer_destination_unclear", "transfer_source_unclear",
                )
            ) or (
                action.get("kind") == "clarify"
                and not action.get("pending_changes")
                and action.get("clarify_kind") != "slot"
            )
            has_write = action.get("kind") == "write_request" or (
                action.get("kind") == "compound"
                and any(s.get("kind") == "write_request" for s in (action.get("actions") or ()))
            )
            if needs_rescue:
                t_c = perf_counter()
                alt_tx = (self.confirm_recognize(turn_pcm) or "").strip()
                c_ms = round((perf_counter() - t_c) * 1_000, 1)
                if alt_tx and alt_tx.lower() != (transcript or "").lower():
                    alt_act = self.interpreter.interpret(alt_tx, context)
                    improved = (
                        alt_act.get("kind") not in ("abstain", "clarify")
                        or (
                            action.get("kind") == "clarify"
                            and alt_act.get("kind") == "clarify"
                            and bool(alt_act.get("pending_changes"))
                        )
                    )
                    if improved:
                        action = alt_act
                        transcript = alt_tx
                        confirm_used = {"mode": "rescue", "ms": c_ms, "transcript": alt_tx}
                    else:
                        confirm_used = {"mode": "rescue_no_change", "ms": c_ms, "alt_transcript": alt_tx}
                else:
                    confirm_used = {"mode": "rescue_no_change", "ms": c_ms, "alt_transcript": alt_tx}
            elif has_write:
                t_c = perf_counter()
                alt_tx = (self.confirm_recognize(turn_pcm) or "").strip()
                c_ms = round((perf_counter() - t_c) * 1_000, 1)
                m1 = amounts(transcript)
                m2 = amounts(alt_tx) if alt_tx else []
                if not alt_tx or not m2:
                    confirm_used = {"mode": "write_unconfirmed", "ms": c_ms, "alt_transcript": alt_tx}
                else:
                    amt_mismatch = (len(m1) != len(m2)) or any(
                        a1 != a2 or (c1 and c2 and c1 != c2)
                        for (a1, c1), (a2, c2) in zip(m1, m2)
                    )
                    slot_mismatch = False
                    if not amt_mismatch:
                        alt_act = self.interpreter.interpret(alt_tx, context)
                        w1 = action if action.get("kind") == "write_request" else next(
                            (s for s in (action.get("actions") or ()) if s.get("kind") == "write_request"), None
                        )
                        w2 = alt_act if alt_act.get("kind") == "write_request" else next(
                            (s for s in (alt_act.get("actions") or ()) if s.get("kind") == "write_request"), None
                        )
                        if w1 and w2:
                            for k in ("op", "from_account", "to_account", "currency", "category"):
                                if w1.get(k) and w2.get(k) and w1.get(k) != w2.get(k):
                                    slot_mismatch = True
                                    break
                    if amt_mismatch or slot_mismatch:
                        # Disagreement on amount, currency, or account -> ask explicit confirmation!
                        action = {
                            "kind": "abstain",
                            "reason": "confirm_asr_write_mismatch",
                            "speech": "Sorry, I heard conflicting details for that change. Could you repeat the exact amount and accounts?",
                        }
                        confirm_used = {"mode": "write_mismatch", "ms": c_ms, "alt_transcript": alt_tx}
                    else:
                        confirm_used = {"mode": "write_verified", "ms": c_ms, "alt_transcript": alt_tx}

        if prev_fragment is not None:
            prev_text, _prev_at, _prev_act = prev_fragment
            # If the follow-up alone failed/abstained (e.g. caller paused mid-clause: "What is my" ...
            # "checking balance?" or "How much did I spend on" ... "transport in October?"), stitch
            # with the immediately preceding incomplete fragment and re-interpret cleanly.
            if action.get("kind") in ("abstain", "backchannel") and transcript:
                combined = f"{prev_text.rstrip('.?!, ')} {transcript.lstrip()}".strip()
                alt = self.interpreter.interpret(combined, context)
                if alt.get("kind") not in ("abstain", "backchannel", "clarify"):
                    action = alt
                    stitched_from = combined
        return action, round((perf_counter() - start) * 1_000, 1), stitched_from, transcript, confirm_used

    def _collect_recognitions(self, at: float):
        if self.pending is not None:
            self.recognitions.append((self.turn, *self.pending))
            self.pending = None
        while self.recognitions and self.recognitions[0][2].done():
            turn, _, future = self.recognitions.popleft()
            try:
                result = future.result()
            except Exception as error:
                self.emit("recognition_error", at, detail=str(error))
                continue
            if result is None:
                if self.confirm_recognize is not None and self.last_turn_audio.get(turn):
                    self.pending_transcripts.append((turn, Transcript("", 0.0)))
                else:
                    self.emit("no_transcript", at)
                continue
            self.pending_transcripts.append((turn, result))

        # Apply finished interpretation before starting the next so each sees fresh session context.
        while True:
            if self.interpret_job is not None:
                if not self.interpret_job[2].done():
                    break
                turn, result, future = self.interpret_job
                self.interpret_job = None
                try:
                    action, interpret_ms, stitched_from, final_tx, confirm_used = future.result()
                except Exception as error:
                    self.emit("interpret_error", at, detail=str(error))
                else:
                    if not final_tx and action.get("reason") == "no_transcript":
                        self.emit("no_transcript", at)
                        continue
                    if stitched_from is not None:
                        # Clear stale slot clarification or abstain prompt queued from the early fragment
                        self.session.pending_clarification = None
                        self.session.immediate = [
                            p for p in self.session.immediate if p.kind not in ("abstain", "clarify")
                        ]
                        self._last_fragment = None
                    elif action.get("kind") in ("read_spending", "read_balance", "correct", "replace", "write_request", "compound"):
                        # If a valid financial continuation arrives before an earlier abstain prompt played, drop the stale abstain
                        if self._last_fragment is not None and (at - self._last_fragment[1]) <= 3.0:
                            self.session.immediate = [
                                p for p in self.session.immediate if p.kind != "abstain"
                            ]
                        self._last_fragment = None
                    elif self._is_incomplete_fragment(action):
                        self._last_fragment = (final_tx, at, action)
                    else:
                        self._last_fragment = None
                    apply(self.session, action, at, turn)
                    ev_fields = dict(
                        transcript=final_tx, stt_ms=result.stt_ms,
                        interpret_ms=interpret_ms, action=action,
                        interpreter=self.interpreter.name,
                    )
                    if stitched_from is not None:
                        ev_fields["stitched_transcript"] = stitched_from
                    if confirm_used is not None:
                        ev_fields["confirm_asr"] = confirm_used
                    self.emit("interpreted", at, **ev_fields)
            if self.interpret_job is None and self.pending_transcripts:
                turn, result = self.pending_transcripts.popleft()
                ctx = self.session.context()
                frag = None
                if self._last_fragment is not None and (at - self._last_fragment[1]) <= 3.0:
                    frag = self._last_fragment
                turn_pcm = self.last_turn_audio.get(turn)
                fut = self.interpret_worker.submit(self._run_interpret, result.transcript, ctx, frag, turn_pcm)
                self.interpret_job = (turn, result, fut)
                if fut.done():
                    continue
            break

    def _start_playback(self, plan, pcm: bytes, at: float, tts_ms: float):
        self.speaking = plan
        self.playback = pcm
        self.offset = 0
        self.playing_since = at
        if self.controller is not None:
            self.controller.start_reply()
        self.overlap_roll.clear()
        self.overlap_onset = None
        self.streak = 0
        self.emit(
            "reply", at,
            speech_id=plan.speech_id, kind=plan.kind, task_id=plan.task_id,
            revision=plan.revision, ledger_version=plan.ledger_version,
            speech=plan.text, tts_ms=tts_ms,
            **{
                k: v for k, v in plan.meta.items()
                if k in ("tool", "category", "month", "period", "account", "amount_cents", "currency", "proposal_id")
            },
        )
        self.emit("output_start", at)

    def _synthesize(self, text: str):
        start = perf_counter()
        pcm = self.synthesize(text)
        return pcm, round((perf_counter() - start) * 1_000, 1)

    def timing_stats(self) -> dict:
        if not self._step_ms:
            return {"steps": 0, "step_ms_p50": None, "step_ms_p95": None, "step_ms_max": None, "missed_deadlines": 0}
        arr = np.asarray(self._step_ms, dtype=np.float64)
        return {
            "steps": len(self._step_ms),
            "step_ms_p50": round(float(np.percentile(arr, 50)), 3),
            "step_ms_p95": round(float(np.percentile(arr, 95)), 3),
            "step_ms_max": round(float(np.max(arr)), 3),
            "missed_deadlines": self.missed_deadlines,
        }

    def listen_over_reply(self, pcm, at, active):
        super().listen_over_reply(pcm, at, active)
        # Continuation rescue: if the assistant is only speaking an abstain/slot-clarify prompt
        # right after an incomplete fragment (e.g. premature mid-clause cut on "What is my..."),
        # let sustained caller continuation (>= 5 voiced frames = 100 ms) barge in immediately
        # so continuations like "checking balance?" or "in October." are never dropped as talked_through.
        if (
            self.utterance is None
            and self.speaking is not None
            and self.speaking.kind in ("abstain", "clarify")
            and self._last_fragment is not None
            and (at - self._last_fragment[1]) <= 2.5
            and self.streak >= 5
        ):
            self._force_overlap_barge_in(at, active, reason="fragment_continuation")

    def step(self, pcm: bytes, at: float):
        t0 = perf_counter()
        self.now = at
        clean_pcm = self.aec.process_frame(pcm, self._last_out_frame) if self.aec is not None else pcm
        self.listen(pcm, at, clean_pcm=clean_pcm)
        self._collect_recognitions(at)
        self.session.tick(at)

        # Fence while playing: a reply whose task was revised or whose ledger moved stops at once.
        if self.speaking is not None and (self.playback or self._tts_stream is not None) and not self.session.is_speech_valid(self.speaking):
            plan = self.speaking
            self._deferred_cut = None
            self._cancel_active_tts_stream()
            self.emit("fenced_cut", at, speech_id=plan.speech_id, task_id=plan.task_id, revision=plan.revision)
            self.emit(
                "speech_cut", at,
                speech_id=plan.speech_id, kind=plan.kind, task_id=plan.task_id,
                figure_heard=False, reason="fence",
            )
            self.session.on_speech_cut(plan, "fence", at)
            self.playback, self.offset, self.speaking, self.playing_since = b"", 0, None, None

        # Pull newly synthesized chunks from active streaming TTS (non-blocking)
        if self._tts_stream is not None:
            st = self._tts_stream
            pulled = b""
            with st["lock"]:
                if self.speaking is not None or len(st["buf"]) >= len(SILENCE):
                    if st["buf"]:
                        pulled = bytes(st["buf"])
                        st["buf"].clear()
                err = st["error"]
                done = st["done"]
                ttfa_ms = st["ttfa_ms"]
            if err is not None:
                self.emit("tts_error", at, detail=str(err))
                self._tts_stream = None
            elif self.speaking is None and pulled:
                plan = st["plan"]
                if self.session.is_speech_valid(plan):
                    self._start_playback(plan, pulled, at, ttfa_ms or 0.0)
                else:
                    self.emit("fenced_before_playback", at, speech_id=plan.speech_id, task_id=plan.task_id)
                    self._cancel_active_tts_stream()
            elif self.speaking is not None and pulled:
                self.playback += pulled
            if done and self._tts_stream is st:
                self._tts_stream = None

        # Wait while caller audio is still finalizing in ASR or being interpreted so we never start
        # speaking an answer that the caller's just-finished utterance is about to revise or clarify.
        recognizing = bool(self.recognitions) or self.pending is not None
        interpreting = self.interpret_job is not None or bool(self.pending_transcripts)
        idle = not self.playback and self._tts_stream is None and not self._caller_active() and not recognizing and not interpreting
        if idle and self.tts_job is None:
            plan = self.session.next_speech(at)
            if plan is not None:
                if self.stream_synthesize is not None:
                    cancel_ev = threading.Event()
                    st = {
                        "plan": plan,
                        "buf": bytearray(),
                        "lock": threading.Lock(),
                        "done": False,
                        "error": None,
                        "cancel": cancel_ev,
                        "ttfa_ms": None,
                    }

                    def _pump(text=plan.text, state=st):
                        t_s = perf_counter()
                        try:
                            try:
                                gen = self.stream_synthesize(text, stop_event=state["cancel"])
                            except TypeError:
                                gen = self.stream_synthesize(text)
                            for chunk in gen:
                                if state["cancel"].is_set():
                                    break
                                if not chunk:
                                    continue
                                with state["lock"]:
                                    if state["ttfa_ms"] is None:
                                        state["ttfa_ms"] = round((perf_counter() - t_s) * 1_000, 1)
                                    state["buf"].extend(chunk)
                        except Exception as exc:
                            with state["lock"]:
                                state["error"] = exc
                        finally:
                            with state["lock"]:
                                state["done"] = True

                    self._tts_stream = st
                    self.voice.submit(_pump)
                else:
                    self.tts_job = (plan, self.voice.submit(self._synthesize, plan.text))
        if idle and self.tts_job is not None and self.tts_job[1].done():
            plan, future = self.tts_job
            self.tts_job = None
            try:
                pcm_out, tts_ms = future.result()
            except Exception as error:
                self.emit("tts_error", at, detail=str(error))
            else:
                if self.session.is_speech_valid(plan):
                    self._start_playback(plan, pcm_out, at, tts_ms)
                else:
                    self.emit("fenced_before_playback", at, speech_id=plan.speech_id, task_id=plan.task_id)

        if not self.playback or self.speaking is None:
            if self.controller is not None:
                self.controller.push(pcm, SILENCE, at)
            self._last_out_frame = SILENCE
            out = (SILENCE, None)
        else:
            frame = self.playback[self.offset : self.offset + len(SILENCE)]
            self.offset += len(frame)
            if self.offset == len(self.playback) and self._tts_stream is None:
                plan = self.speaking
                deferred = self._deferred_cut
                self._deferred_cut = None
                self.playback, self.offset, self.playing_since, self.speaking = b"", 0, None, None
                if self.controller is not None:
                    self._carry_overlap_on_output_end(at)
                if plan is not None:
                    self.session.on_speech_complete(plan, at)
                    if deferred is not None and deferred.get("speech_id") == plan.speech_id:
                        self.emit("barge_in", at, deferred_span_safe=True, **deferred.get("fields", {}))
                        task = self.session.tasks.get(plan.task_id or "")
                        if task is not None:
                            task.was_cut_mid_figure = True
                self.emit("output_end", at, speech_id=plan.speech_id if plan else None)
            frame = frame.ljust(len(SILENCE), b"\0")
            if self.controller is not None:
                self.controller.push(pcm, frame, at)
            self._last_out_frame = frame
            out = (frame, self.turn)

        dt_ms = (perf_counter() - t0) * 1_000.0
        self._step_ms.append(dt_ms)
        if dt_ms > FRAME_MS:
            self.missed_deadlines += 1
        return out
