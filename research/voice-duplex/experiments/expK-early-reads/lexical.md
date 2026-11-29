# ExpK lexical baseline

This baseline tests whether unprompted English transcription of a heard prefix plus a small lexical gate can identify opportunities to prefetch November grocery or transport spending. Decode uses the pinned local Systran faster-whisper base.en snapshot, CPU int8 with four threads, greedy decoding, and no preceding text. The rule only sees decoded text. It requires November, one supported category, a spending cue, and a request cue, and defers on recognized correction, mutation, comparison, or competing-month cues. Dispatch means an offline prediction of a speculative read. The script performs no financial calls.

From the repository root in PowerShell, with the cached model and the ExpJ environment:

```powershell
$python = "$env:TEMP/moneo-expj-voice-venv/Scripts/python.exe"
$runner = "research/voice-duplex/experiments/expK-early-reads/lexical.py"
& $python $runner --stage development
& $python $runner --stage test
```

Use development to inspect train and dev, then freeze the rules before running test. The runner fingerprints sorted fixture metadata and little-endian float32 prefix samples and records its own hash, the model revision, and package versions. Both runs write per-example transcripts to the ignored audio directory. The test output is `audio/experiments/expK/lexical.json`. Warm timing measures complete prefix decoding and routing after one warm-up, excluding model loading and fixture I/O. It does not measure time to useful information during a live stream.

## Results

| Split | Router | Correct dispatch | Correct defer | Wrong dispatch | Wrong category | Missed |
|---|---|---:|---:|---:|---:|---:|
| Train (27) | Lexical | 12 | 15 | 0 | 0 | 0 |
| Train (27) | All defer | 0 | 15 | 0 | 0 | 12 |
| Development (10) | Lexical | 4 | 6 | 0 | 0 | 0 |
| Development (10) | All defer | 0 | 6 | 0 | 0 | 4 |
| Test (20) | Lexical | 0 | 12 | 0 | 0 | 8 |
| Test (20) | All defer | 0 | 12 | 0 | 0 | 8 |

Wrong dispatch is a read predicted for a defer target. Wrong category is a read predicted for the other supported category. A miss is a defer on a read target.

The frozen gate matched all-defer on the held-out synthetic speaker and scenario families. Diagnostic inspection after scoring found that four misses involved valid corrections to the month or category that the veto blocked. Two missed the request expression and two missed the spending expression. The test sample is small and uses synthesized voices. It provides no evidence of successful early dispatch on real speech or during a live call.

Warm test decode plus routing took 692.93 ms at p50 and 781.68 ms at p95. The run used Windows build 26200 on Intel Family 6 Model 151, Python 3.11.9, faster-whisper 1.2.1, CTranslate2 4.9.1, huggingface-hub 2.5.0 and NumPy 2.4.6.

- Model revision `3d3d5dee26484f91867d81cb899cfcf72b96be6c`
- Train and development fixture SHA-256 `4d7e3fb5cf0581e35461938e3d2326978c12e5237d9d2998fc66e7507260545a`
- Test fixture SHA-256 `3d1731b84a3c1eb6c75f86c9cf10c1ce889aa6f62dedd5ae2c0a27151c4ee684`
- Code SHA-256 shared by the final development and test runs `b1cd05a1c5aea716377255961172a8ce5aeffccd1d61a3f12e6dcc69c3ff2f75`
