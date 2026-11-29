# Synthetic endpoint evaluation

Each detector sees the same 24 timelines. Windows SAPI voices David and Zira each read two unfinished finance requests and two pairs of complete requests. Each pair is synthesized in two pieces with 200, 600, or 1,200 ms of inserted zero samples. The text sets the intended turn structure. The splice locations set the phrase spans before any detector runs.

The energy gate uses expJ's 20 ms frames, 0.009 RMS threshold, three-frame onset, six-frame pre-roll and four quiet frames retained at the end. It rounds 850 ms up to 43 frames (860 ms). The offline Silero gate uses faster-whisper 1.2.1 with 32 ms windows, default speech thresholds (0.50 and 0.35) and zero speech padding.

A phrase matches a segment if the segment contains at least 80% of its authored audio span. An unfinished request counts as a premature cut if both phrases match but share no segment. A complete-request pair counts as a missed boundary if the matches share a segment or either phrase has no match. Any phrase without a match counts as missed. These are audio coverage measures. The experiment evaluates neither transcription accuracy nor live endpoint timing.

| Detector | Silence setting | Premature cuts | Missed boundaries | Missed phrases |
| --- | ---: | ---: | ---: | ---: |
| Energy | 360 ms | 8/12 | 3/12 | 0/48 |
| Energy | 850 ms | 4/12 | 8/12 | 0/48 |
| Silero | 360 ms | 8/12 | 4/12 | 0/48 |
| Silero | 850 ms | 4/12 | 8/12 | 0/48 |

At the 600 ms gap, both 360 ms settings cut all four unfinished requests and both 850 ms settings missed all four boundaries between requests. The detectors differed on one complete-request pair at the 200 ms gap. These results describe clean, spliced stock speech and include the effect of synthesizing the two pieces separately.

From the repository root, with the two Windows desktop voices installed, run the following in the expJ environment with pywin32, NumPy, faster-whisper 1.2.1 and ONNX Runtime (verified with 1.32.0). Silero weights ship with faster-whisper. The script uses local synthesis and inference, keeps audio in memory, and reads no corpus splits.

```powershell
$py = "research/voice-duplex/experiments/expJ-live-call/.venv/Scripts/python.exe"
& $py research/voice-duplex/experiments/expF-recording-evaluation/boundaries/run.py
```

The checked-in [results.json](results.json) records counts and denominators by inserted gap.
