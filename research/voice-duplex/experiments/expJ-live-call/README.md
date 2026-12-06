# Exp J · Local duplex finance call

This Windows CLI keeps the microphone and speaker open together through WASAPI. Faster Whisper `tiny.en` transcribes endpointed English audio on the CPU, the finance router reads in-memory sample data, and Windows SAPI renders the reply. Use headphones for a live call. The energy-based voice detector can treat speaker bleed or room noise as an interruption.

## Run it

Use 64-bit Python 3.11 on Windows, with the Microsoft David Desktop and Microsoft Zira Desktop English voices. Run these commands from this directory.

```powershell
uv venv --python 3.11
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe live_call.py devices
.\.venv\Scripts\python.exe live_call.py live
```

The CLI uses cached model files by default. If the model is missing, run `live_call.py replay --download-model` once with the same Python interpreter or pass `--model <local-model-directory>`. Use `--input-device` and `--output-device` with the WASAPI indices from `devices` to override the defaults. Live mode needs a microphone and speaker that can open together as a mono stream at the speaker's shared-mode rate. Press Ctrl+C to leave the call.

Try these phrases.

- “How much did I spend on groceries in November?” The sample total is €52.40.
- Interrupt the answer with “How much did I spend on transport in November?” The sample total is €18.20.
- “What’s my checking balance?” The sample balance is €1,245.60.
- “Transfer fifty euros to savings.” The app refuses.

The read tools accept October or November for groceries and transport, and checking or savings for balances. They calculate in integer cents. The router accepts a small set of complete phrases and has no write tool, credentials, or connection to Moneo. The CLI prints transcripts to the terminal and keeps audio in memory.

## Replay and tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe live_call.py replay
.\.venv\Scripts\python.exe live_call.py replay --hardware --input-device 12 --output-device 11
```

Replace the example device indices with the ones from your machine. Software replay requires no audio devices. It generates microphone fixtures with David, feeds 20 ms PCM blocks at real-time pace through the same call code as live mode, and collects Zira's synthesized output. The transport question starts after 500 ms of grocery reply output. The replay checks both fixture totals, the write refusal, completion of the replacement reply and refusal, and zero grocery reply blocks after the cut. Hardware replay injects the same user PCM on the real duplex callback and plays the real replies. It uses the microphone and WASAPI output loopback only to look for the emitted reply waveforms. The waveform comparison does not save a recording.

The detector confirms speech after three consecutive voiced blocks and endpoints after 18 quiet blocks (360 ms). On confirmed interruption, the callback clears unread speech and discards the pending reply. Recognition or synthesis already in progress may finish in the worker. The discarded output cannot enter the playback buffer. Whisper begins recognition at the endpoint. Both recognizers dispatch a reply after final recognition, and SAPI buffers a complete utterance before playback. This experiment does not implement acoustic echo cancellation.

## Nemotron 3.5 Streaming

The optional `--asr nemotron` selects the same local Nemotron 3.5 ASR Streaming 0.6B Q8_0 GGUF and transcribe.cpp 0.4.2 runtime as the [expM streaming comparison](../expM-model-candidates/streaming-asr/README.md). Install the optional wheel into the expJ environment. The default path follows the expM model cache layout. To use another cache location, pass the local GGUF path with `--model`.

```powershell
uv pip install "$env:USERPROFILE/moneo-voice-tests/tools/transcribe_cpp-0.4.2-py3-none-any.whl"
.\.venv\Scripts\python.exe live_call.py live --asr nemotron
foreach ($asr in 'whisper','nemotron') {
    .\.venv\Scripts\python.exe live_call.py replay --asr $asr --audit-amounts --interrupt-after-ms 4980
}
```

After confirmed voice onset, the frame callback queues 160 ms chunks for one worker. The worker keeps one native stream for the current turn and feeds speech while input is arriving. The callback holds back provisional endpoint silence so both decoders receive the same trimmed PCM. At the endpoint, Nemotron flushes any remaining audio and uses the model's final full hypothesis. Only final text reaches the finance router. Overlong turns and active streams at shutdown are cancelled. With Nemotron, `stt_ms` measures native session setup, audio conversion and feeds, and finalization, with time spent waiting for audio excluded.

## What was exercised

The test host was Windows 11 with Python 3.11.9 and the Systran `faster-whisper-tiny.en` model revision `0d3d19a32d3338f10357c0889762bd8d64bbdeba`. Both replays used the cached model. Six unit tests exercised fixture reads, write and ambiguous request handling, rejection of brief noise, cut on the confirming frame, cancellation during recognition, overlong input, and capture timestamp matching. A separate offline check sent synthesized checking and savings questions through Whisper and the balance tool, then synthesized both replies. A run with an empty model cache exited with a setup hint.

The hardware run used the Realtek microphone array and Realtek speakers at 48 kHz. A separate two-second `live` smoke run opened that pair and processed 100 callbacks with zero PortAudio flags. The smoke run used `--threshold 0.99` to exercise capture without intending to recognize room speech. The replay tested synthesized inputs. Human-spoken microphone turns and echo tolerance remain unverified.

The replay measures elapsed time from the callback carrying the last voiced user block, including the endpoint wait. “Render” is the callback that first hands the reply PCM to the transport. “Digital output” is the callback that captures the first block matching a 180 ms reference in the WASAPI speaker mix. It includes loopback capture delay and has approximately one-block timing granularity. It measures the beginning of the spoken reply, before the financial amount. The microphone measurement requires a separate waveform match to confirm acoustic timing.

| Turn | Result | Software render | Hardware render | WASAPI digital output |
|---|---|---:|---:|---:|
| Grocery read | €52.40 fixture, reply interrupted | 820 ms | 682 ms | 826 ms |
| Transport read | €18.20 fixture, reply completed | 739 ms | 661 ms | 809 ms |
| Transfer | Refusal completed | 720 ms | 658 ms | 806 ms |

In these runs the first voiced interruption block reached the software cut in 40 ms in software replay and 42 ms on the hardware callback. Both rendered 560 ms of the grocery reply before the cut and emitted no further grocery frames. WASAPI captured the last matched block of the interrupted reply 146 ms after the hardware callback cut. The hardware run completed 1,239 duplex callbacks with zero PortAudio flags. Digital onset correlations ranged from 0.843 to 0.952. The microphone did not reach the 0.5 correlation threshold on any turn, so acoustic onset and stop times could not be established.

## Time to the completed amount

Run from this directory with the setup above. Use a quiet WASAPI output endpoint because loopback receives the shared speaker mix. The audit opens the same duplex device pair as the hardware replay and discards physical microphone input. The caller and ledger are synthetic. The audit analyzes PCM in memory and writes JSON timing and transcripts to the terminal. It saves no recordings.

```powershell
.\.venv\Scripts\python.exe live_call.py replay --audit-amounts
.\.venv\Scripts\python.exe live_call.py replay --audit-amounts --interrupt-after-ms 4980
.\.venv\Scripts\python.exe live_call.py replay --audit-amounts --hardware --input-device 12 --output-device 11
.\.venv\Scripts\python.exe live_call.py replay --audit-amounts --hardware --input-device 12 --output-device 11 --interrupt-after-ms 4980
```

The default interruption starts after 500 ms of grocery PCM has been handed to the output stream. At 4,980 ms it starts near the end of the grocery cents, just before the later transaction details. Add `--download-model` on the first run if either model is missing. The runs used the cached Systran `tiny.en` revision `0d3d19a32d3338f10357c0889762bd8d64bbdeba` for input and `small.en` revision `d1d751a5f8271d482d14ca55d9e2deeebbae577f` for output, on CPU with int8. To select local snapshots explicitly, pass `--model` and `--audit-model` with their directory paths. The hardware pair was the 48 kHz Realtek microphone array and Realtek speakers on Windows 11 with Python 3.11.9.

The `amount_audit` event measures from the callback that receives the final 20 ms block of each David fixture, including any padding in that block. This endpoint comes from the fixture schedule. The event also reports the detector's last voiced block for comparison with the onset metric above. After replay, offline `small.en` decodes the actual rendered software PCM and the WASAPI capture independently, without a prompt or reply metadata. In each stream, a 660 ms quiet gap separates speech at a normalized RMS threshold of 0.001. The scorer requires the November spending context, category, and euro and cent values, and checks them against the expected totals in integer cents. It uses the last active block before the gap as the end of the amount sentence. The separate transaction details do not count as totals.

In hardware runs, a detected amount also needs a match for the final 180 ms of the rendered speech at correlation 0.8 or greater, with end callbacks within 40 ms. A match at the interrupted reply's tail verifies that the capture covered the cut. The event records any capture flags, decode or matching failures and retains the transcripts for inspection. In the first attempt, the recognizer formatted the transport total as `€18.20` in both streams and the scorer accepted only the expanded form. The scorer now accepts both exact cents representations and still requires the category and month.

### Results (2026-11-26)

All four runs passed with no failures, zero callback or loopback flags, and matching software and WASAPI transcripts. Times run from the fixture's final input block to the last active block of the amount sentence.

| Run | Total | Software | WASAPI loopback | Tail correlation |
|---|---|---|---|---|
| Software, cut at 500 ms | Transport €18.20 | 5,560 ms | — | — |
| Software, cut at 4,980 ms | Groceries €52.40 | 6,452 ms | — | — |
| Software, cut at 4,980 ms | Transport €18.20 | 5,900 ms | — | — |
| Hardware, cut at 500 ms | Transport €18.20 | 5,539 ms | 5,687 ms | 0.919 |
| Hardware, cut at 4,980 ms | Groceries €52.40 | 5,860 ms | 6,014 ms | 0.911 |
| Hardware, cut at 4,980 ms | Transport €18.20 | 5,620 ms | 5,775 ms | 0.919 |

With the 500 ms cut, no grocery total was spoken, as intended. With the 4,980 ms cut, the grocery total ended 20 ms before interruption onset in software and reached loopback 94 ms after the confirmed cut, so the caller heard the full amount before the old reply stopped. Loopback trailed rendered PCM by 148–154 ms, consistent with the 146 ms tail measured earlier. The input endpoint detector's last voiced block preceded the fixture end by 22–42 ms.

The main result: the first reply audio arrives about 0.8 s after the caller stops, but the completed amount arrives 5.5–6.0 s after. The preamble "In November, your sample … spending was" at SAPI's speaking rate costs about 4.7 s. Time to the answer is dominated by phrasing and TTS rate, not recognition or tool latency. Putting the figure first, or shortening the preamble, is the cheapest latency win available.

### Figure-first phrasing (2026-11-26)

`--phrasing figure-first` speaks the total before its label, for example "52 euros and 40 cents. That is your sample groceries spending in November." The scorer credits a bare figure only when it fills its own speech window and the next window names the matching category and month. It times the figure at its own last active block and reports when the label finished as `context_confirmed_ms`. An unlabeled figure is not credited.

```powershell
.\.venv\Scripts\python.exe live_call.py replay --audit-amounts --phrasing figure-first
.\.venv\Scripts\python.exe live_call.py replay --audit-amounts --phrasing figure-first --interrupt-after-ms 2500
.\.venv\Scripts\python.exe live_call.py replay --audit-amounts --phrasing figure-first --hardware --input-device 12 --output-device 11
.\.venv\Scripts\python.exe live_call.py replay --audit-amounts --phrasing figure-first --hardware --input-device 12 --output-device 11 --interrupt-after-ms 2500
```

| Run | Total | Software figure | WASAPI figure | Label finished (software / WASAPI) | Tail correlation | Result |
|---|---|---|---|---|---|---|
| Software, cut at 500 ms | Transport €18.20 | 2,640 ms | — | 6,140 ms | — | pass |
| Software, cut at 2,500 ms | Transport €18.20 | 2,580 ms | — | 6,080 ms | — | pass |
| Hardware, cut at 500 ms | Transport €18.20 | 2,661 ms | 2,818 ms | 6,160 / 6,319 ms | 0.91 | pass |
| Hardware, cut at 2,500 ms | Transport €18.20 | 2,659 ms | 2,830 ms | 6,160 / 6,330 ms | 0.91 | fail (see below) |

Callback and loopback flags were zero in all four runs. Reply audio still began 0.7–0.9 s after the fixture ended, or 0.85–1.09 s in loopback. The full figure arrived about 2.9 s sooner than in context-first phrasing: 2.6 s against 5.5 s. The label still finished around 6.1 s, so the caller receives a number about 3.5 s before learning what it refers to.

Stale amount after interruption:

- With the 500 ms cut, both streams decoded a fragment, `52`. The scorer correctly rejected it as a total. A caller could still hear a partial stale number with no unit.
- With the 2,500 ms cut, both streams decoded the complete stale grocery figure `€52.40`. The cut fell before its label, so the scorer did not credit it. The caller would hear a complete, correct, but unlabeled figure from the abandoned reply before the transport answer. Context-first phrasing never produced this case. When it cut before the label, the caller heard no figure. When it cut after the figure, the label had already played.
- The hardware run at 2,500 ms failed on `WASAPI: could not match the interrupted reply tail`. The cut probably landed in the sentence pause after the figure, so the last 180 ms of rendered PCM was near-silent and had no waveform to correlate. Loopback timing at that cut is therefore unverified, although both decodes agree on the transcript. A cut inside the label would be a better test, but it was not run.

Uncertainty: each configuration ran once. Timing has one-block (20 ms) granularity, plus the loopback offset of about 150–170 ms. The 660 ms gap rule depends on SAPI's sentence pause. A faster voice or different punctuation could merge the figure and label into one window. In that case the pairing would fail, and the scorer would fall back to the context-first pattern. The `small.en` recognizer read numbers inconsistently, as `€18.20` against `52 euros and 40 cents`. The scorer accepts both forms, but an unusual format would be a false miss, never a false credit.

Takeaway: figure-first roughly halves time to the completed amount. It also makes an interrupted reply more likely to leave a complete but unlabeled stale figure in the caller's ear. For a finance assistant, a short label before the figure, such as "Groceries: 52 euros and 40 cents", is likely the better trade, but it was not measured here.

### Cuts inside the label (2026-11-26)

The measurement now reports `interrupted_tail_best` with the best tail alignment at any score. The pass threshold stays 0.8.

| Hardware cut | Cut lands in | Tail best (correlation, lag) | Result |
|---|---|---|---|
| 3,500 ms | "That is your s…" | 0.726 at 153 ms | fail, reproduced twice |
| 4,980 ms | "…spending in" | 0.86 at 151 ms | pass |

At 3,500 ms the interrupted tail was in loopback at the same ~150 ms lag as every other matched block, so audio was not lost. The tail fell on the fricative in "sample", and correlation through the 48 kHz shared-mode path dropped below threshold. The cut at 3,000 ms also landed on "se…" and failed the same way. The earlier failure at 2,500 ms was a different case. That cut fell in the 840 ms pause after the figure, so the reference was silent. Both late cuts left the complete grocery figure `€52.40` unlabeled in both streams, confirming the stale-figure risk. Raising the matched window, or choosing the reference from voiced blocks, would likely clear the fricative case, but the threshold was left unchanged.

### Label-first phrasing (2026-11-26)

`--phrasing label-first` speaks "Groceries in November: 52 euros and 40 cents." The scorer reads `<category> in November` followed by complete euros and cents, so a label with a truncated figure is not credited.

| Hardware cut | Cut lands in | Stale grocery speech in both streams | Transport total in loopback | Result |
|---|---|---|---|---|
| 500 ms | label | "Groceries" | 4,359 ms | pass |
| 2,500 ms | figure | "groceries in November, 52 euros" | 4,432 ms | fail: tail best 0.525 at 145 ms |
| 4,980 ms | transaction details | complete labeled €52.40, heard 1,187 ms before the cut | 4,375 ms | pass |

The completed, labeled amount reached loopback 4.35–4.44 s after the fixture ended. That is about 1.3 s faster than context-first (5.6–5.8 s) and 1.6 s slower than an unlabeled figure-first amount (2.7–2.8 s). The label takes 1.3 s at SAPI's rate, plus a pause of about 400 ms at the colon. The label-first onset match failed for turns 1 and 2 in every run, so their onset times are unmeasured. Turn 3 matched at 0.84.

A cut inside the figure leaves a truncated stale number. "…52 euros" from a €52.40 reply is labeled and wrong. Every phrasing has this window. Figure-first is exposed for about 1.9 s and label-first for about 1.9 s of each grocery reply, and context-first for its final 1.9 s. Phrasing order cannot remove it. Candidate remedies: hold a barge-in cut until the current number span ends, which costs up to about 1.9 s at this speaking rate. Or say the remaining digits fast, or start the next reply with a correction such as "To be clear, that was 52.40."

### Resampler A/B (2026-11-26)

Hypothesis: the output path upsamples 16 to 48 kHz by linear interpolation, and capture downsamples by averaging each group of three samples. This attenuates 4–8 kHz (round-trip gain 0.49 at 6 kHz, 0.34 at 7.8 kHz), which could explain the low correlations on fricatives. `--resampler fir` adds a stateful 241-tap Kaiser-windowed polyphase FIR, flat to 7 kHz (gain 1.0) with a group delay of 2.5 ms per stage. A unit test covers its response.

| Case | Linear tail / amount correlation | FIR tail / amount correlation |
|---|---|---|
| Figure-first, cut 3,500 ms | 0.726 / 0.91 | 0.698 / 0.85 |
| Label-first, cut 2,500 ms | 0.525 / 0.91 | 0.522 / 0.85 |
| Label-first, cut 500 ms (onsets 1–2) | none / none | none / none |
| Context-first, cut 4,980 ms | 0.906 / 0.91–0.92 | 0.858 / 0.85–0.86 |

The hypothesis was refuted. FIR lowered correlation by about 0.05, failed in the same cases, and left onset times unchanged within run-to-run noise. The fixed ceiling of about 0.85–0.95 more likely comes from the endpoint's own processing in the shared-mode mix, such as Realtek enhancements. That was not tested. The default stays `linear` so earlier results remain comparable. FIR is still the cleaner signal path, but no audible benefit has been measured.

## Integrated call (Plan item 4, LOG 49)

`live_call.py live` now defaults to the integrated session call (`--engine session`):
- **No-cancel barge-in (`session_call.py`):** interrupting stops playback only; earlier recognitions and background tasks continue, and cut results are redelivered unless superseded.
- **expL session engine (`../expL-session-engine/live_session.py`, `ledger_backend.py`):** concurrent tasks with identity and revision, revision/cancel/ledger fencing before and during speech, out-of-order completion, clarification on ambiguous referents, and explicit current-revision approval for sandbox writes (backchannels never approve).
- **Interpreters (`--interpreter`):** `rules` (default CPU tagger + rules control with mandatory abstention), `lm` (`qwen3:1.7b` via Ollama behind a deterministic verifier on an async worker thread), and `legacy-regex` (historical reference only).
- **Defaults & GPU guard:** `--asr nemotron`, `--controller student` (SHA-256 verified against `audio/experiments/expQ/q3/lock.json`), `--controller-threads 2`, `--phrasing label-first`. `gpu_budget.py` measures desktop p95 before loading models and enforces `6144 MiB - desktop_p95 - 300 MiB` plus zero shared-memory spill.
- **CallBench v0 adapter:** `callbench_adapter.py` (`IntegratedCallArm`) implements `../expS-callbench/arm_interface.py`'s `CallBenchArm` contract with pluggable turn-end (`end_frames`, `turn_end_fn`) and TTS (`synthesize`).

Launch a live call for a person (use headphones or echo-safe placement; `Ctrl+C` to exit):

```powershell
# Default: Nemotron + Q3 student + tagger/rules control (CPU-only, label-first, approval-gated sandbox writes)
.\.venv\Scripts\python.exe live_call.py live

# Challenger interpreter: Qwen3 1.7B proposer + deterministic verifier (requires local Ollama running)
.\.venv\Scripts\python.exe live_call.py live --interpreter lm --lm-model qwen3:1.7b

# Optional: pick explicit WASAPI devices from `live_call.py devices`, or disable sandbox writes
.\.venv\Scripts\python.exe live_call.py devices
.\.venv\Scripts\python.exe live_call.py live --input-device 12 --output-device 11 --read-only
```

Timed two-task synthetic replays and proposer benchmark:

```powershell
.\.venv\Scripts\python.exe -B -m unittest test_call test_session_call -v
.\.venv\Scripts\python.exe -B session_replay.py --proposer-eval --interpreter rules
.\.venv\Scripts\python.exe -B session_replay.py --proposer-eval --interpreter lm --lm-model qwen3:1.7b
.\.venv\Scripts\python.exe -B session_replay.py --interpreter rules
.\.venv\Scripts\python.exe -B session_replay.py --interpreter lm --lm-model qwen3:1.7b
```
