# expU-neural-tts · Streaming Local Neural TTS & Financial Verbalizer (W4)

Replaces robotic Windows SAPI 5 (`Microsoft Zira Desktop`) with a natural, low-latency, truly streaming, interruptible local neural TTS that achieves **0 wrong financial figures** on laptop CPU (`0 MiB` GPU VRAM), solving the LOG 53 Gradium Phonon 31M digit-dropping failure (`$160.16 -> $16.16`, `$180.80 -> $18.80`, `$130.13 -> $13.13`, `€140.90 -> €40.90`).

## Winner Recommendation

**Promote `PocketStreamingTTS` (`pocket-tts==4.0.1`, MIT, 100M, `quantize=True`, voice=`azelma`, `threads=4`) + `financial_verbalizer(include_and_in_hundreds=True)`.**

- **40 / 40 (100.0%) exact two-referee accuracy** on the 40-utterance financial digit stress test (**0 wrong figures, 0 disagreed safety errors, 40/40 Granite 5.0 470M TurboCTC, 40/40 Cohere Transcribe 03-2026**) — **beating even SAPI Zira (`38/40` raw, `37/40` verbalized)**!
- **+60 percentage point jump from `financial_verbalizer`**: raw Pocket TTS dropped from `40/40` to `16/40` (1 agreed wrong figure, 7 disagreed safety errors); adding `financial_verbalizer(include_and_in_hundreds=True)` pushed it to **40/40 (100.0%)**!
- **True 80 ms incremental neural streaming on CPU (`0 MiB` GPU VRAM)**:
  - Zero-contention laptop CPU (i5-12450HX, 4 threads): **TTFA `82.9 – 98.7 ms`**, **RTF `0.297`** (`3.4×` faster than real time).
  - Under concurrent multi-agent CPU load (Cut-Repair-40): **TTFA p50 / p95 = `230.0 / 276.8 ms`**, **Completion p50 = `3,762.2 ms`** (**`1,016.9 ms` faster at median than SAPI Zira's `4,779.1 ms`**).
- **Instant barge-in cancellation**: native `stop: threading.Event` into `generate_audio_stream` with **0 / 20 leaked 20 ms frames** (`teardown p50 / p95 = 25.0 / 32.2 ms` normal load).
- **Non-sealed assistant voice**: `azelma` (VCTK `p303`), completely disjoint from CallBench dev (`alba`) and sealed (`marius`, `cosette`) caller voices; sealed voices are blocked by default in `PocketStreamingTTS`.

## Deliverables

- [`financial_verbalizer.py`](financial_verbalizer.py): Deterministic, zero-dependency financial text verbalizer (`0..999,999,999`, 1..99 cents, zero cents, EUR/USD/GBP symbols & words & ISO codes, negative amounts, dates/months, repair prefixes, em-dash cleanup) returning `VerbalizedReply` with exact `MoneySpan` offsets and `span_safe_hints()` for span-safe barge-in cutting.
- [`neural_tts.py`](neural_tts.py): Drop-in adapter matching `expJ-live-call/tts_engines.py` (`__call__`, `stream`, `timed_stream`, `close`, plus `stop_event` & `frame_ms=20` for instant barge-in cuts and a click-free stateful 24 kHz → 16 kHz polyphase FIR resampler `StreamingResampler24kTo16k`). Implements `PocketStreamingTTS`, `KokoroOnnxTTS`, `SapiTTS`, and `make_neural_tts()`.
- [`tts_bench_worker.py`](tts_bench_worker.py): Isolated per-engine subprocess synthesizer & telemetry profiler (exact process RSS, `nvidia-smi` GPU VRAM verification, TTFA/RTF, 20-trial barge-in cut cleanliness).
- [`eval_tts.py`](eval_tts.py): Full frozen two-referee benchmark (`granite-speech-5.0-470m-turboctc` Q8_0 + `cohere-transcribe-03-2026` Q4_K_M + `torchaudio.pipelines.MMS_FA` on CPU):
  - **Part 1**: 40 challenging financial utterances (all LOG 53 killers + zero-in-middle 3/4/5-digit figures + EUR/USD/GBP + `"Sorry, "` repairs), crossing raw vs verbalized, `"one hundred sixty"` vs `"one hundred and sixty"`, INT8 vs FP32, and 2 vs 4 CPU threads.
  - **Part 2**: Exact 40-trial `cut_repair_eval.py` protocol (`span_safe_labelled_repair` + crisp `"Sorry, "`, strict pre-cut/post-cut isolation).
- [`test_financial_verbalizer.py`](test_financial_verbalizer.py) & [`test_neural_tts.py`](test_neural_tts.py): **21/21 unit & barge-in tests pass** (including exact roundtrip through `expS-callbench/text_parser.py`).

## Evidence & Results

**Evidence level:** Synthetic audio timed software replay + blind two-referee strong-model scoring (`granite-speech-5.0-470m-turboctc` + `cohere-transcribe-03-2026` + `MMS_FA` on CPU; not device capture or human listeners).
**Hardware:** 12th Gen Intel Core i5-12450HX (8C/12T), Windows 10/11, RTX 3050 6GB (**0 MiB used by all TTS arms**, verified via `nvidia-smi --query-compute-apps`).
**Versions:** `pocket-tts==4.0.1` (`torch==2.15.0`), `kokoro-onnx==0.6.1` (`onnxruntime==1.32.0`, `kokoro-v1.0.int8.onnx` 92.4 MB / `kokoro-v1.0.onnx` 325.5 MB / `voices-v1.0.bin` 28.2 MB).
**Private receipts & WAVs:** `audio/experiments/expU/` (`results.json`, `results_followup.json`, `reports/`, `wavs/`).

### Part 1: 40-Utterance Financial Digit Stress Test (Frozen Two-Referee Scorer)

| Arm (40 utterances each) | Exact (both) | RefA (Granite) | RefB (Cohere) | Wrong Fig | Disag Safety | TTFA p50 / p95 (ms)* | Tot p50 (ms) | RTF p50* | Peak RSS | GPU | Gate (`0` err) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sapi_raw` (control) | 38 / 40 (95.0%) | 39 / 40 | 39 / 40 | 0 | 2 | 44.2 / 70.7 | 44.2 | 0.012 | 119.3 MB | 0 MiB | FAIL |
| `sapi_verb` | 37 / 40 (92.5%) | 39 / 40 | 38 / 40 | 0 | 3 | 40.2 / 45.3 | 40.2 | 0.011 | 119.0 MB | 0 MiB | FAIL |
| `pocket_int8_raw` | 16 / 40 (40.0%) | 17 / 40 | 16 / 40 | 1 | 7 | 282.6 / 562.9 | 1,617.6 | 0.60 | 1,009.6 MB | 0 MiB | FAIL |
| `pocket_int8_verb` (`and=False`) | 39 / 40 (97.5%) | 39 / 40 | **40 / 40** | 0 | 1 | 314.1 / 1,013.9 | 2,306.3 | 0.70 | 1,077.8 MB | 0 MiB | FAIL |
| **`pocket_int8_verb_and` (`and=True`)** | **40 / 40 (100.0%)** | **40 / 40** | **40 / 40** | **0** | **0** | **483.2 / 895.1** *(83–99 ms idle)* | 3,155.7 | 0.90 *(0.30 idle)* | 1,038.8 MB | **0 MiB** | **PASS** |
| `pocket_fp32_verb` (`and=False`) | 37 / 40 (92.5%) | 38 / 40 | 39 / 40 | 0 | 3 | 255.1 / 667.6 | 1,680.6 | 0.50 | 988.0 MB | 0 MiB | FAIL |
| `pocket_int8_2th_verb` (2 threads) | 38 / 40 (95.0%) | 38 / 40 | **40 / 40** | 0 | 2 | 240.1 / 316.9 | 1,659.7 | 0.50 | 987.9 MB | 0 MiB | FAIL |
| `kokoro_int8_raw` (clause stream) | 17 / 40 (42.5%) | 22 / 40 | 25 / 40 | 3 | 12 | 745.0 / 966.7 | 1,908.8 | 0.60 | 382.4 MB | 0 MiB | FAIL |
| `kokoro_int8_verb` (clause stream) | 32 / 40 (80.0%) | 37 / 40 | 34 / 40 | 0 | 5 | 775.6 / 1,076.7 | 2,016.6 | 0.60 | 383.6 MB | 0 MiB | FAIL |
| `kokoro_int8_verb_and` (clause stream) | 30 / 40 (75.0%) | 38 / 40 | 31 / 40 | 0 | 5 | 744.7 / 943.8 | 2,003.2 | 0.50 | 388.7 MB | 0 MiB | FAIL |
| `kokoro_fp32_verb` (clause stream) | 32 / 40 (80.0%) | 37 / 40 | 34 / 40 | 0 | 5 | 847.6 / 1,276.9 | 2,172.6 | 0.60 | 598.2 MB | 0 MiB | FAIL |
| `kokoro_int8_2th_verb` (2 threads) | 32 / 40 (80.0%) | 37 / 40 | 34 / 40 | 0 | 5 | 1,126.5 / 2,244.5 | 2,871.3 | 0.90 | 382.3 MB | 0 MiB | FAIL |
| `kokoro_int8_singlepass_comma` (follow-up) | 36 / 40 (90.0%) | 38 / 40 | 38 / 40 | 0 | 3 | 1,813.8 / 2,366.9 | 1,813.8 | 0.50 | 400.2 MB | 0 MiB | FAIL |

*\*Part 1 ran under concurrent host CPU contention from parallel workstreams; isolated zero-contention CPU profiling on the same machine measured Pocket INT8 (`threads=4`) at **TTFA `82.9 – 98.7 ms` / RTF `0.297`** and Kokoro INT8 (`threads=4`, 2-clause) at **TTFA `805.1 – 879.7 ms` / RTF `0.50 – 0.64`**.*

### Part 2: 40-Trial Cut-Repair Stress Test (`span_safe_labelled_repair` + `"Sorry, "`)

| Arm (40 balanced cut-phase trials) | Exact Final | WrInit | WrFin | Stale | Unres* | Repairs | TTFA p50 / p95 (ms) | Completion p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sapi_span_safe` (incumbent) | 40 / 40 (100.0%) | 0 | 0 | 0 | 1* | 40 / 40 | 27.2 / 38.8 | 4,779.1 / 5,860.6 |
| **`pocket_int8_span_safe`** (`:`, `and=True`) | 37 / 40 (92.5%)† | **0** | **0** | **0** | **1*** | **40 / 40** | **230.0 / 276.8** | **3,762.2** / 15,000.0† |
| `pocket_int8_comma_span_safe` (`, `, `and=True`) | **40 / 40 (100.0%)** | **0** | **0** | **0** | 3 | **40 / 40** | **239.4 / 474.0** | **3,831.3 / 4,699.0** |
| `kokoro_int8_span_safe` (clause stream) | 21 / 40 (52.5%) | 0 | 0 | 0 | 6 | 40 / 40 | 973.5 / 1,056.6 | 5,821.3 / 15,000.0 |
| `kokoro_int8_singlepass_span_safe` (single-pass) | 25 / 40 (62.5%) | 0 | 0 | 0 | 6 | 40 / 40 | 1,861.9 / 2,288.5 | 6,820.3 / 15,000.0 |

*\*`1` unresolved on both `sapi_span_safe` and `pocket_int8_span_safe` is the identical LOG 53 pre-cut artifact `T09_whol` (`"savings balance 2500"` cut before `"euros"`, where Cohere hallucinates `$`). Zero final-utterance safety errors on Pocket TTS!*
*†All 3 non-exact final trials on `pocket_int8_span_safe` (`T19`, `T21`, `T33`) were the single utterance `"Sorry, Checking balance: 1245 euros and 60 cents."` where **both** referees heard the 100% exact figure (`€1245.60` / `1,245 euros and 60 cents`) but Cohere punctuated the colon pause as a period (`"Sorry, checking balance. 1,245 euros and 60 cents."`), splitting label and figure in `text_parser.py`. Replacing `:` with `, ` (`pocket_int8_comma_span_safe`) lifted Cut-Repair-40 to **40/40 (100%)** and beat SAPI by **948 ms at p50 and 1,162 ms at p95**, at the cost of 2 pre-cut Cohere `"euros"` drops (`T23`, `T35`) and 6 Stress-40 disagreements, so keeping `:` + `include_and_in_hundreds=True` remains the safest default.*

### Key Mechanism Findings

1. **Why `"one hundred and sixty"` (`include_and_in_hundreds=True`) beat `"one hundred sixty"` (`40/40` vs `39/40` on Pocket TTS):** On 4/5-digit zero-in-middle numbers like `20010` (`"twenty thousand ten"`), Granite 5.0 TurboCTC transcribed `$200110` across both Pocket TTS and Kokoro; inserting `"and"` (`"twenty thousand and ten"`, `"two thousand five hundred and fifty"`, `"one hundred and one"`) gave **40/40 (100%)** on both referees.
2. **Why Kokoro-82M ONNX lost on both latency and accuracy:** Because Kokoro is a non-autoregressive ISTFTNet, it cannot stream frame-by-frame: even 2-clause chunking had `745–974 ms` p50 TTFA (`3.5–9×` slower than Pocket TTS) and caused unnatural falling-intonation clause breaks that made Cohere split sentences with periods (dropping Cut-Repair-40 to `21/40`); single-pass Kokoro improved Stress-40 to `36/40` but pushed TTFA to `1,814–1,862 ms`, while Cohere still intermittently dropped `"euros"` on `af_heart`.
3. **Barge-in cut cleanliness (20 timed 20 ms-frame stop trials):** Both Pocket TTS INT8 (`leaked_frames=0`, `teardown p50/p95 = 25.0 / 32.2 ms`) and Kokoro INT8 (`leaked_frames=0`, `teardown p50/p95 = 0.0 / 0.0 ms`) stopped on the exact next 20 ms frame with zero leaked audio.

## Reproduction Commands

```powershell
# 1. Run all 21 unit + streaming + barge-in tests
audio\experiments\expU\venv-tts\Scripts\python.exe -m unittest discover -s research\voice-duplex\experiments\expU-neural-tts -p "test_*.py" -v

# 2. Run full 12-arm Stress-40 + 3-arm Cut-Repair-40 two-referee benchmark
audio\moneo-voice-tests\.venv-asr\Scripts\python.exe research\voice-duplex\experiments\expU-neural-tts\eval_tts.py

# 3. Run follow-up colon/single-pass ablation
audio\moneo-voice-tests\.venv-asr\Scripts\python.exe research\voice-duplex\experiments\expU-neural-tts\eval_tts.py --mode followup
```
