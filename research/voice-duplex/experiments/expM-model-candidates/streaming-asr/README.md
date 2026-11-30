# Streaming recognition on private recordings (expM)

Timed software replay of streaming recognisers on the private train and development clips. It measures what the offline benchmark in [expF paired ASR](../../expF-recording-evaluation/paired-asr.md) cannot: when words and amounts appear, how often they change, and whether the recogniser keeps up with real time on this CPU. The held-out test split was never opened (`bench_corpus.select_clips` excludes it).

**This is a proxy study.** No human references exist yet. Accuracy is measured against two machine transcripts, and the first of them comes from the Parakeet family that two candidate groups belong to. Treat WER differences of a few points as unresolved. Latency, stability, compute and memory do not depend on a reference text, except the word-timing anchor described below.

## Data

- 60 clips, 295.4 s: every third train+dev clip (sorted by clip id), at most 20 s each. Three speaker groups, nine recordings. Frozen before any model ran (`--stride 3 --max-s 20`).
- Proxy reference A: offline Parakeet Unified 0.6B int8 (sherpa-onnx 2.0.1, greedy). 737 words. 25 clips contain a number or currency word.
- Proxy reference B: offline Whisper large-v3-turbo (faster-whisper 1.2.1, int8, beam 1, snapshot `0a363e9`). WER(A, B) = 7.3%.
- Consensus subset: the 44 clips (202 s) where WER(A, B) is at most 10%. A is scored there. It is a weak filter: both references can share an error, and clips where they disagree are the hard ones.
- Word-timing anchor: offline Parakeet Unified GGUF with word timestamps. Latency of a word is its time on screen minus the anchor's word end. Anchor error (tens of ms, occasionally more) goes straight into the lags below.
- Text is normalised before scoring: lower case, punctuation removed, digits spelled out ("24" and "twenty-four" are equal), as in expF `score_reading.py`. Number/currency words are the expF set (digits spelled out, "euros", "cents", "point", ...).

## Method

Each clip is delivered in 160 ms pieces in arrival order. The clock is virtual: a piece that ends at audio time t arrives at t. Processing starts when the audio has arrived and the recogniser is free, and the measured wall-clock compute advances the clock. Nothing sleeps, so a recogniser slower than real time builds a queue and its latency grows, exactly as it would live. Finalisation runs at the end of the audio and its time counts toward the final latency.

Candidates:

| Candidate | What it is |
|---|---|
| `pku_*` | Parakeet Unified 0.6B Q8_0 GGUF in transcribe.cpp's buffered chunked-attention streaming mode (left context 5.6 s; chunk and right context in the name, ms). `default` is the runtime's own setting. |
| `nemotron_speech_stream`, `nemotron_3.5_stream` | NVIDIA Nemotron Speech Streaming EN 0.6B and Nemotron 3.5 ASR Streaming 0.6B (cache-aware, native streaming), Q8_0 GGUF, runtime defaults. |
| `moonshine_tiny/small/medium` | Moonshine v2 streaming, Q8_0 GGUF, runtime defaults. |
| `parakeet_sherpa_prefix500` | Parakeet Unified int8 (sherpa-onnx) re-decoding the whole growing prefix every 500 ms. Buffered-streaming emulation with a non-streaming export, not the card's chunked-attention mode. |
| `whisper_base_prefix500/1000` | Incumbent control: faster-whisper base.en int8 (revision `3d3d5de`) re-decoding the growing prefix every 0.5 s or 1 s. Whole-prefix decodes start when the previous one has finished. |

Metrics (all per clip, then pooled):

- **RTF**: total compute over audio. **ms/call**: mean time of one feed-and-read. A value above 1.0 RTF means a queue grows without bound on a long call.
- **Late finals**: clips (of 60) whose final text appears more than 2 s after the audio ends.
- **WER own / A / consensus**: word edits of the streaming final against that model's own offline final (same weights, non-streaming), against A, and against A on the consensus subset. The `sherpa_prefix` final is A itself, so its WER against A is zero by construction.
- **Number sequence exact**: of the clips whose reference contains number/currency words, the share where the streaming final has the same sequence of those words (consensus subset in the table).
- **Words revised**: share of word positions that were shown with a value different from the final text at some earlier point. **Churn**: position changes per final word.
- **Number stable lag**: for each anchored number/currency word, the time from the end of its audio to the first moment from which every later partial shows the final word at that position. A word that is shown early and replaced counts from the last change. Median and 90th percentile.
- **Final latency**: end of audio to the final text.
- Peak working set of the process (includes the memory-mapped weights, about 0.7 GB for the 0.6B models).

## Results

Dev subset above, 4 threads, CPU only, one process per candidate. Source: [results.json](results.json).

| Candidate | RTF | ms/call | Late finals | Peak MB | WER own | WER vs A | WER vs consensus | Number seq. exact (consensus) | Words revised | Number stable lag s (median / p90) | Final latency s (median / p90) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nemotron_3.5_stream` | 0.16 | 25 | 0 | 1256 | 0.4% | 7.3% | 3.7% | 0.94 | 4% | 0.70 / 1.21 | 0.17 / 0.22 |
| `nemotron_speech_stream` | 0.16 | 24 | 0 | 1184 | 1.0% | 9.9% | 5.0% | 0.94 | 3% | 0.94 / 1.35 | 0.16 / 0.22 |
| `pku_default` | 0.44 | 68 | 1 | 1191 | 4.1% | 5.0% | 3.3% | 1.00 | 4% | 2.25 / 2.81 | 0.62 / 1.23 |
| `pku_L5600_C560_R0` | 0.70 | 107 | 6 | 1178 | 7.8% | 7.9% | 4.7% | 0.88 | 5% | 0.65 / 1.34 | 0.55 / 1.68 |
| `pku_L5600_C560_R560` | 0.82 | 126 | 11 | 1183 | 6.4% | 6.4% | 3.7% | 0.94 | 5% | 1.45 / 3.47 | 0.72 / 3.10 |
| `pku_L5600_C160_R0` | 2.20 | 337 | 35 | 1168 | 11.8% | 12.1% | 9.1% | 0.82 | 16% | 1.10 / 14.0 | 2.69 / 17.9 |
| `pku_L5600_C160_R160` | 2.53 | 386 | 37 | 1136 | 6.6% | 7.2% | 4.7% | 0.94 | 18% | 2.04 / 17.5 | 3.26 / 23.6 |
| `pku_L2000_C320_R320` | failed: the runtime rejects the stream configuration (see Failures) | | | | | | | | | | |
| `parakeet_sherpa_prefix500` | 0.71 | 368 | 1 | 1070 | 0 | 0 (is A) | 0 (is A) | 1.00 | 30% | 0.37 / 2.15 | 0.56 / 1.43 |
| `whisper_base_prefix500` | 1.13 | 735 | 0 | 372 | 0 | 11.1% | 6.4% | 0.88 | 35% | 0.88 / 1.40 | 1.15 / 1.42 |
| `whisper_base_prefix1000` | 0.83 | 739 | 1 | 371 | 0 | 11.1% | 6.4% | 0.88 | 27% | 0.91 / 1.45 | 1.12 / 1.45 |
| `moonshine_tiny` | 0.30 | 46 | 0 | 258 | 2.2% | 20.9% | 16.3% | 0.76 | 68% | 0.29 / 5.4 | 0.11 / 0.21 |
| `moonshine_small` | 1.16 | 177 | 15 | 532 | 0.3% | 14.0% | 6.8% | 1.00 | 57% | 0.94 / 7.3 | 0.88 / 5.7 |
| `moonshine_medium` | 2.01 | 308 | 34 | 804 | 0.8% | 8.7% | 4.3% | 1.00 | 62% | 1.75 / 20.6 | 2.71 / 15.5 |

Offline finals of the same weights, for scale: Parakeet Unified GGUF 1.2% from A and 7.2% from B; Nemotron Speech Streaming 9.9% / 7.9%; Nemotron 3.5 7.6% / 7.5%; Moonshine tiny / small / medium 20% / 14% / 9% from A; Whisper base 11.1% / 9.1%. So most of Nemotron's and Moonshine's distance from A is the model, not the streaming. Parakeet's streaming loses 4 to 12 points against its own offline final, depending on the chunk setting.

Other facts from `results.json`:

- Number tokens: every candidate that keeps up recalls 97% or more of the reference number/currency tokens (Moonshine tiny 94%). Sequence-exact rates in the table are over only 25 clips (17 on the consensus subset), so one clip is 4 to 6 points.
- Time to first appearance of a number (not necessarily final) is nearly the same as the stable lag for the chunked models (0.6 s for `pku_L5600_C560_R0` and for Nemotron 3.5, 0.8 s for Nemotron Speech) because they almost never revise. Whisper and sherpa prefix re-decoding show a number first at 0.17 to 0.74 s but change it afterwards on 32% (sherpa) and 22 to 34% (Whisper) of number words.
- The original commit counter compares an early word with that model's own final at positions that also align to Parakeet's offline anchor. Within that denominator it found conflicts on 9% of sherpa-prefix number/currency words, 13-16% for Moonshine, and zero for Nemotron, the Parakeet chunk settings and Whisper. A wrong final word or an extra word beyond final length can escape the denominator. The series stores changed hypotheses plus the terminal observation, so identical successive feeds cannot be counted retrospectively. This counter cannot establish a safe release rule.

**Independent scorer audit (30 November).** On all 60 train/dev clips the two offline teachers agree on a nonempty normalized number/currency sequence on 24, agree on an empty sequence on 35, and differ on one. On the 24, the Nemotron 3.5 final differs from both teachers twice, Whisper base prefix-500 six times and Parakeet default zero times. Sherpa-prefix equals teacher A by construction. None added a number on the 35 agreed-empty clips. One teacher is from the Parakeet family. These are final-text disagreements, with no verified spoken amount. The existing normalization also collapses different currency symbols and fractional leading zeros. Three small counterexamples and the paired recount are executable with `python audit_commits.py` in the streaming replay environment. For a future commit study retain every feed (including repeats), score the released prefix against independent exact-currency/minor-unit references, and count insertions and missing requests. [Audit](audit_commits.py)

- The `display` view of Moonshine's stream (committed plus tentative) drops or alters words at the end of the audio: 29 to 46% of final words differ from the model's own full hypothesis after finalisation. The replay therefore uses the stream's `full` hypothesis for Moonshine. A UI that shows `display` would be wrong for Moonshine.

## Reading the table

- **Nemotron 3.5 Streaming** is the only candidate that is stable, fast and cheap together: 25 ms per 160 ms of audio, 3 to 4% of words ever revised, final text 0.17 s after the audio ends, numbers stable 0.7 s after they are spoken (p90 1.2 s). Its cost is the proxy distance from A (7.3%; 3.7% on consensus clips), equal to its distance from Whisper turbo (7.2%), so it is not just a Parakeet-bias artifact. Nemotron 3.5 spells numbers as words ("twenty four"), Nemotron Speech Streaming writes digits, so amount parsing must accept both.
- **Parakeet Unified chunked streaming** keeps up only at 560 ms chunks or larger on this CPU. With zero right context it matches Nemotron's number lag (0.65 s) but costs 0.70 RTF, with one 1.2 s call, and ends 6 of 60 clips more than 2 s late. The 160 ms settings (which the card lists as the low-latency modes) run at 2.2 to 2.5 times real time on four threads and fall behind within seconds; their latency columns are queue growth, not model delay. The runtime's default setting (chunk and context not reported by the API) is the closest to A but shows numbers 2.2 s after speech.
- **Prefix re-decoding with Parakeet (sherpa)** gives the best numbers on short clips: A-equal final text, numbers stable at 0.37 s median, final 0.56 s after the end, with 0.71 RTF and up to 1.7 s per call at 20 s. The cost grows with utterance length (each decode covers the whole prefix), and 30% of words are rewritten on the way. It is a usable fallback only with a window cap.
- **Whisper base prefix re-decoding** (the incumbent) is slower than real time at 0.5 s steps, takes 0.7 s for each decode and rewrites 27 to 35% of words. Its numbers settle at 0.9 s. It is dominated by Nemotron 3.5 on every measured axis here, except memory (372 MB against 1.26 GB).
- **Moonshine** streams its partials with heavy rewriting (57 to 68% of words) and small and medium run slower than real time on four threads. Tiny is fast but 21% from A.

## Limits

- 60 clips from three speaker groups. 17 consensus clips contain numbers. Differences of one or two clips are noise. No confidence intervals were computed.
- Proxy references only. A is Parakeet Unified, so the `pku_*` and `sherpa_prefix` rows are advantaged against A (compare against B in `results.json`). Consensus filtering does not make a reference verified.
- Timed software replay, not a device capture and not human listening. Time is virtual: no audio playback, no network, no VAD or endpointing in the loop.
- Latency depends on a word-timing anchor from an offline model and on the approximate "stable from here on" definition. It is not user-perceived latency.
- CPU contention: a second researcher's single-thread job ran on the machine during some runs. Repeat runs of the same candidate differed by up to 30% in RTF (Nemotron Speech 0.21 and 0.16; `pku_default` 0.51 and 0.44; the table shows the later run, taken when no other load was seen for part of the run). Rows with RTF above 1 are far past the line and their lags are not sensitive to this. Rows near 0.7 to 0.9 could cross 1.0 under load.
- Q8_0 GGUF weights through transcribe.cpp 0.4.2, not the original NeMo or PyTorch implementations. Chunk modes the runtime rejects could not be tried. Names and vocabulary hints were not used for any candidate. Greedy decoding only.
- Peak memory includes memory-mapped weight pages and the process, with no separate accounting for the shared model cache.
- `pku_L5600_C160_*` and `pku_L5600_C560_R560` were replayed before the script recorded the stream's `full` hypothesis and were scored from its `display` view. In the rows that were rerun, `display` and `full` agreed at the end of every Parakeet and Nemotron clip, but this was not rechecked for those three. The other transcribe.cpp rows use `full`. Sherpa and Whisper rows have a single text.

## Failures

- `pku_L2000_C320_R320` (and probes at left 1600, 2000, 2400, 3000 ms, right 0 at 320 ms, chunks of 320, 480, 640 and 1120 ms): `InvalidArgument: transcribe_stream_begin`. The runtime accepts only left context 5600 ms with chunk/right of 160/0, 160/160, 560/0, 560/560 and 80/80 (probed, not exhaustive). A shorter 2 s left context, one of the settings in the brief, is not available in this export.
- Earlybird-29M was not run. It needs PyTorch, transformers 5 and its own 4-bit loader (`earlybird.py`), and installing them mid-run would have disturbed the timings. It remains open: it is a Moonshine-tiny derivative that predicts words before they end, so compare it against `moonshine_tiny` here.
- No model failed to load. Both Whisper snapshots needed the local path (the hub cache lacks `README.md`), which `offline_refs.py` handles.

## Record

- Machine: Intel Core i5-12450HX (12 threads), 4 threads per decoder, RTX 3050 6 GB unused (`backend=cpu`), Windows 11 10.0.26200, Python 3.11.9.
- Runtimes: transcribe-cpp 0.4.2 (native 0.4.2), sherpa-onnx 2.0.1, faster-whisper 1.2.1, ctranslate2 4.9.1.
- Models (`results.json` has file SHA-256 for each GGUF): `parakeet-unified-en-0.6b-Q8_0`, `nemotron-speech-streaming-en-0.6b-Q8_0`, `nemotron-3.5-asr-streaming-0.6b-Q8_0`, `moonshine-streaming-{tiny,small,medium}-Q8_0` from the handy-computer GGUF repositories (revision not recorded in the local copies), sherpa Parakeet Unified int8, faster-whisper base.en `3d3d5de26484f91867d81cb899cfcf72b96be6c`, faster-whisper large-v3-turbo `0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`. Corpus manifest SHA-256 `785766c8...`.
- Private outputs (transcripts, partial series, per-clip rows) are in the ignored `audio/experiments/expM/streaming-asr/`. Only aggregate numbers are in this directory.

## Reproduce

From the repository root in PowerShell. The transcribe-cpp wheel is the local 0.4.2 build in the model cache.

```powershell
$e = "audio/experiments/expM/venv"   # ignored location; any venv works
uv venv --python 3.11 $e
uv pip install --python "$e/Scripts/python.exe" "$env:USERPROFILE/moneo-voice-tests/tools/transcribe_cpp-0.4.2-py3-none-any.whl" sherpa-onnx==2.0.1 faster-whisper==1.2.1 soundfile numpy psutil filelock huggingface_hub
$py = "$e/Scripts/python.exe"
$d = "research/voice-duplex/experiments/expM-model-candidates/streaming-asr"
Set-Location $d
& "../../../../../$py" offline_refs.py                 # proxy references, anchors, own offline finals (about 15 min, Whisper turbo dominates)
$env:PY = "../../../../../$py"; bash run_all.sh        # every candidate, one process each, about 60 min
& "../../../../../$py" score.py                        # writes results.json
```

Single candidate: `python stream_sim.py pku_L5600_C560_R0` (`--limit 6` for a smoke run). Files: `common.py` (clip selection, normaliser), `offline_refs.py`, `stream_sim.py` (replay), `score.py` (metrics), `run_all.sh`.
