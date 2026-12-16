# expV: Turn-End & Semantic Endpointing (`Smart Turn v3` + `SAVA` Hybrid)

CPU-only (0 MiB GPU) evaluation of `pipecat-ai/smart-turn-v3` (`smart-turn-v3.2-cpu.onnx`, BSD-2-Clause, 8.28 MB int8 Whisper-tiny encoder + linear head) standalone and fused with Inworld SAVA streaming acoustic prosody (`expJ/turn_end.py`).

## Root-Cause Diagnosis of CallBench v0 F3 Sealed Failures

Replaying `expJ/call.py`'s exact streaming Nemotron 3.5 holdback (`RETAIN_QUIET_FRAMES = 4`, 80 ms) reproduces **10/10** of `sava_default`'s F3 diagnostic failures (`5/6` S07 pause cuts + `3/4` F3 inter-turn merges):

1. **Inter-turn merges (`S01_F3_02`, `S02_F3_03`, `S03_F3_01` — and 5/24 across all F3 `S01..S04,S06` boundaries):** SAVA itself was confident (`0.63–0.98`), and Smart Turn v3 was ultra-confident (`0.981–0.990`). The merges were caused by `expJ/turn_end.py`'s `_ends_with_dangling_word(partial_text)` guard firing on **1.12 s lagged Nemotron partials** frozen by `call.py`'s 80 ms tail-silence holdback (`"I need my"`, `"Actually check"`, `"Also check my"`), holding SAVA for 750 ms across 400–600 ms inter-turn gaps.
2. **Short-prefix pause cuts (`S07_F3_04` `"What is my [600ms]"`, `S07_F3_06` `"Show my [850ms]"`):** Because spoken duration was `< 1.12 s`, Nemotron's partial was still empty `""`, giving zero dangling-word protection while Pocket-TTS's isolated-segment prosody fooled SAVA (`0.946` / `0.542`). Smart Turn v3 reads the raw audio directly with zero ASR chunk lag and scores `"What is my"` = `0.208 / 0.099` (`200 / 320 ms`) and `"Show my"` = `0.007`.
3. **Why trailing-silence capping matters (`max_check_quiet_ms = 320`):** Feeding 500+ ms of dead silence into Whisper-tiny drifts `"What is my"` from `0.099` (`320 ms`) up to `0.829` (`560 ms`). Evaluating Smart Turn v3 only at `200 ms` and `320 ms` (max 2 CPU checks per quiet stretch) preserves its semantic veto through 600–850 ms pauses while cutting CPU work.
4. **Remaining synthetic S07 cuts (`S07_F3_01`, `02`, `03`, `05`):** Both SAVA (`0.66–0.97`) and Smart Turn v3 (`0.94–0.99`) score the Pocket-TTS prefix `"How much did I spend on"` / `"Show spending on groceries"` as complete because CallBench synthesized each S07 segment as an isolated TTS utterance with sentence-final falling intonation (and `"Show spending on groceries."` is grammatically complete on its own). Adding a duration-bounded lexical guard (`spoken_ms < 1400`, `smart_turn_v3_sava_shortlex`) saves `S07_F3_02` (`4/6 -> 3/6`) with `0/4` merges, though the pure audio hybrid (`smart_turn_v3_sava_hybrid`) has zero ASR-partial coupling.

## Paired Causal 20 ms Software Replay Results (CPU-Only, 0 MiB GPU)

- **Suite 1:** Frozen 80-timeline dev turn-end benchmark (`audio/experiments/expJ/turn-end-dev/` — 40 pauses [20 real human `strong-model-dev` + 20 CallBench dev] + 40 real boundaries [20 human + 20 CallBench dev]). Plan item 6 gates: `<= 2/40` premature cuts, `<= 2/40` merges, `p95 <= 610.0 ms` (`energy_360ms` + 250 ms).
- **Suite 2:** CallBench F3 diagnostic failure cases (Plan item 7b — 6 unseen-voice `S07_F3_01..06` pause controls + 4 inter-turn boundaries from `S01_F3_02`, `S02_F3_03`, `S03_F3_01`, with `call.py`-exact Nemotron holdback).

| Arm | S1 Cuts | S1 Merges | S1 p50 (ms) | S1 p95 (ms) | S1 Gate | S2 Cuts | S2 Merges | S2 p50 (ms) | S2 p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `energy_360ms` | 40/40 | 0/40 | 360.0 | 360.0 | FAIL | 6/6 | 0/4 | 360.0 | 360.0 |
| `energy_700ms` | 18/40 | 9/40 | 700.0 | 700.0 | FAIL | 2/6 | 4/4 | — | — |
| `sava_default` (LOG 55) | 3/40 | 2/40 | 244.0 | 264.0 | FAIL | 5/6 | 3/4 | 244.0 | 244.0 |
| `sava_log52` (LOG 52) | 1/40 | 2/40 | 264.0 | 464.0 | PASS | 4/6 | 3/4 | 264.0 | 264.0 |
| `smart_turn_v3_cpu_periodic` | 35/40 | 1/40 | 251.1 | 359.9 | FAIL | 5/6 | 0/4 | 245.0 | 250.3 |
| `smart_turn_v3_cpu_capped` | 32/40 | 2/40 | 251.1 | 353.7 | FAIL | 4/6 | 0/4 | 245.0 | 250.3 |
| `smart_turn_v3_sava_periodic` | 2/40 | 1/40 | 251.1 | 359.9 | PASS | 5/6 | 0/4 | 245.4 | 250.3 |
| **`smart_turn_v3_sava_hybrid`** | **2/40** | **1/40** | **251.1** | **359.9** | **PASS** | **4/6** | **0/4** | **245.4** | **250.3** |
| `smart_turn_v3_sava_shortlex` | 2/40 | 1/40 | 251.1 | 359.9 | PASS | 3/6 | 0/4 | 245.4 | 250.3 |

**Supplementary unseen-voice boundary check (all 24 non-backchannel F3 `after_turn_end` transitions across `S01..S04, S06`):**
- `sava_default` (`call.py`): `5/24` merges (`S01_F3_02`, `S02_F3_03`, `S03_F3_01`, `S04_F3_02`, `S04_F3_03`)
- `smart_turn_v3_cpu`: `0/24` merges
- `smart_turn_v3_sava_hybrid`: `1/24` merges (`S04_F3_03` only — 80% reduction, zero regressions)

## Runtime, Hardware & Fingerprints

- **Model:** `pipecat-ai/smart-turn-v3` revision `f766f81d3cfdf7737ac64aad813d91bbfd56bf93`, file `smart-turn-v3.2-cpu.onnx` (`8,679,182` bytes, SHA-256 `2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`, BSD-2-Clause), stored under ignored `audio/experiments/expV/models/`.
- **Feature parity:** Pure-NumPy Whisper 80-mel log-mel (`compute_whisper_log_mel`) cross-verified against `transformers.WhisperFeatureExtractor(chunk_length=8, do_normalize=True)` (`max_abs_diff < 2e-6`, ~3.0 ms for 2 s audio via constant-prefix FFT skipping).
- **CPU step latency (2 s audio, 30 runs, Intel 12-thread Windows 10, `onnxruntime 1.32.0`, `CPUExecutionProvider`):**
  - 4 threads: `41.4 ms` p50 / `51.8 ms` p95 total (`37.3 ms` ONNX p50 + `3.0 ms` log-mel; ~25 ms ONNX p50 when CPU is idle). Triggered asynchronously at `q = 200 ms`, so compute hides inside the `200 -> 240 ms` silence window (`p50 = 251.1 ms`).
  - 2 threads: `75.2 ms` p50 / `87.6 ms` p95 total (`66.7 ms` ONNX p50).
- **Memory / GPU:** `+39.27 MiB` process RSS on load (`58.89 -> 98.16 MiB`, `114.06 MiB` after benchmark), **0.0 MiB GPU**.

## Files & Reproduction

- `smart_turn_v3.py`: `SmartTurnV3Model`, `SmartTurnV3Detector`, `SmartTurnSavaHybridDetector`, `make_turn_end()` (drop-in compatible with `expJ/turn_end.py` and `expJ/call.py`).
- `eval_turn_end.py`: Reproduces the paired Suite 1 + Suite 2 table and writes `audio/experiments/expV/results.json`.
- `test_smart_turn_v3.py`: Unit & integration smoke tests (9 tests).

```powershell
# Run unit tests
research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe -m unittest research\voice-duplex\experiments\expV-turn-end\test_smart_turn_v3.py -v

# Reproduce full Suite 1 + Suite 2 benchmark + CPU/RAM microbench
research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe research\voice-duplex\experiments\expV-turn-end\eval_turn_end.py
```
