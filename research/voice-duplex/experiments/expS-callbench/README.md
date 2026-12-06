# expS-callbench · CallBench v0 (Frozen)

CallBench v0 is the frozen local full-duplex financial voice-call benchmark (Council Plan item 3), consumed by Plan items 4–7 (dev selection) and Plan item 7b (one-shot sealed held-out evaluation).

## Files

- [`SPEC.md`](SPEC.md): Frozen benchmark specification (10 strata, 30 families, 20 dev / 48 sealed held-out split, 6 frozen synthetic voices, timing, two-referee scorer, and adoption gates).
- [`FREEZE.json`](FREEZE.json): Public SHA-256 receipts for `SPEC.md`, fixture generator code, referee weights, dev/sealed manifests & WAV sets, and scorer validation controls.
- [`fixtures_spec.py`](fixtures_spec.py), [`tts_worker.py`](tts_worker.py), [`generate_fixtures.py`](generate_fixtures.py): Deterministic fixture generator (seed `20261205`). Materializes private audio/scripts/gold under ignored `audio/experiments/expS/dev/` and `audio/experiments/expS/sealed/`.
- [`text_parser.py`](text_parser.py), [`aligner.py`](aligner.py), [`scorer.py`](scorer.py), [`validate_controls.py`](validate_controls.py): Two-referee blind heard-amount scorer (IBM Granite Speech 5.0 470M TurboCTC + Cohere Transcribe 03-2026 on CPU via `expR-strong-references/referee.py`, plus Meta `MMS_FA` forced alignment on CPU).
- [`arm_interface.py`](arm_interface.py), [`backend_sim.py`](backend_sim.py), [`playback_monitor.py`](playback_monitor.py), [`runner.py`](runner.py): Real-time 16 kHz / 20 ms paced CallBench runner, deterministic synthetic ledger backend (`expL` `protocol.Backend`-compatible), and causal external playback monitor for `S04`.
- [`expj_arm.py`](expj_arm.py): Unmodified incumbent `expJ` baseline arm (`Nemotron 3.5` + promoted Q3 `student` controller + SAPI `Microsoft Zira Desktop` + two-regex grammar).
- [`test_callbench.py`](test_callbench.py): Unit tests for parser, timeline join, backend simulator, and spec invariants.

## Implementing an Arm (for Plan Item 4 Integrated Call)

Plug any local arm into `runner.py` by implementing `CallBenchArm` from [`arm_interface.py`](arm_interface.py):

```python
class MyIntegratedArm:
    arm_id = "integrated_rules"
    metadata = {"asr": "...", "interpreter": "...", "tts": "...", "gpu_used": False}

    def start_call(self, ctx: CallContext) -> None:
        # ctx.backend implements expL protocol.Backend (capabilities, connect, submit, cancel, revise)
        # plus ctx.backend.ledger.ontology() (schema-only; never exposes amounts).
        # Wire LiveSession(ctx.backend, policy) directly onto ctx.backend!
        ...

    def step(self, mic_pcm: bytes, at: float) -> bytes:
        # Accept one 20 ms (640-byte int16 mono 16 kHz) caller frame at monotonic `at`.
        # Return one 20 ms (640-byte int16 mono 16 kHz) assistant frame. Must not block (>20 ms = missed deadline).
        ...

    def on_ledger_update(self, ledger_version: int, at: float) -> None:
        # Immediate ledger snapshot advance notification (also emitted as BackendEvent("ledger")).
        ...

    def drain_events(self) -> list[dict]:
        # Optional diagnostic events (speech_start, endpoint, barge_in, speech_cut, reply, etc.).
        ...

    def end_call(self) -> dict:
        # Shut down per-call workers and return optional telemetry dict.
        ...
```

Then pass the arm instance to `runner.run_suite(arm, split="dev")` (never pass `split="sealed"` until Plan item 7b!).

## Commands

```powershell
# 1. Run unit tests
audio\moneo-voice-tests\.venv-asr\Scripts\python.exe -m unittest research\voice-duplex\experiments\expS-callbench\test_callbench.py -v

# 2. Validate two-referee heard-amount scorer on 48 known-answer dev controls
audio\moneo-voice-tests\.venv-asr\Scripts\python.exe research\voice-duplex\experiments\expS-callbench\validate_controls.py

# 3. Run expJ baseline on the 20 dev calls
audio\moneo-voice-tests\.venv-asr\Scripts\python.exe research\voice-duplex\experiments\expS-callbench\runner.py --arm expj --split dev
```
