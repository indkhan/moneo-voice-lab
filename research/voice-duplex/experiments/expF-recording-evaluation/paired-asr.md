# Paired local ASR on private recordings

The benchmark decodes the same train and development clips three ways on an Intel Core i5-12450HX with four CPU threads. It runs faster-whisper 1.2.1 with the cached English base model in int8 and alternates the order of plain and vocabulary-hinted recognition across clips. It also runs sherpa-onnx 2.0.1 with Parakeet Unified EN 0.6B int8 non-streaming and greedy decoding. The benchmark checks WAV format and length, keys its private cache by clip PCM and decoder settings, and ties the report to the current manifest. The test split is excluded before audio is opened.

## Results

The paired run covered 183 clips (143 train and 40 dev) from nine recordings and three speaker groups, totaling 17.94 minutes. All 86 held-out clips were excluded.

| Decoder | Real-time factor, resumed run | Real-time factor, uncached repeat | Decode seconds on repeat | Empty outputs |
| --- | ---: | ---: | ---: | ---: |
| Whisper plain | 0.1511 | 0.1370 | 147.48 | 0 |
| Whisper with vocabulary hint | 0.1532 | 0.1383 | 148.85 | 1 |
| Parakeet | 0.0973 | 0.0915 | 98.48 | 0 |

The repeat decoded all 183 clips in one session with `--fresh`, using identical model files and settings. All 549 transcript strings reproduced exactly. Both runs ranked Parakeet fastest on these completed clips. Host load was uncontrolled. Streaming partials, time to a correct answer and real-speaker accuracy each require a separate measurement.

Parakeet differed from plain Whisper on 105 clips after case and punctuation normalization. The hint changed 65 clips, increased the count of at least one vocabulary term on 36, and changed number or currency tokens on 16. No clip lost a vocabulary term by token count. The flags overlap, covering 111 distinct clips.

The reading index suggested turns for 53 of 183 clips, with 25 suggestions from part 1, 26 from part 2 and two from part 3. It abstained on 130 clips. A file or part number carries no weight in this assignment.

## Reproduction

From this experiment directory in PowerShell, use the cached English base snapshot at revision `3d3d5dee26484f91867d81cb899cfcf72b96be6c`. On this Windows lab machine the Sherpa export is in the model cache shown below. Set `$parakeetModel` to your own export directory on another machine. [Whisper weights](https://huggingface.co/Systran/faster-whisper-base.en/tree/3d3d5dee26484f91867d81cb899cfcf72b96be6c)

```powershell
$parakeetModel = Join-Path $env:USERPROFILE "moneo-voice-tests/models/sherpa/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming"
uv run --with faster-whisper==1.2.1 --with sherpa-onnx==2.0.1 python bench_corpus.py --threads 4 --parakeet-dir $parakeetModel
uv run --with faster-whisper==1.2.1 --with sherpa-onnx==2.0.1 python reading_matches.py
uv run --with faster-whisper==1.2.1 --with sherpa-onnx==2.0.1 python -m unittest discover
```

Optionally pass `--exclude-recordings-file` with one confirmed free-talk recording ID per line. The index checks that the ASR report matches the current manifest and contains exactly the eligible train and dev clips. It compares each unprompted hypothesis independently with the 98 individual public turns from parts 1–3. Matches use whole-clip token similarity with a threshold of 0.88 and a margin of 0.10 over the next candidate. Three-token clips require an exact match. With both unprompted decoders present, both must select the same turn. The index stores suggestions for human listening.

ASR agreement and vocabulary changes are listening cues. They cannot establish transcription accuracy without human references. Repeated prompts, incomplete utterances, overlapping speech, and two recognizers making the same error can all affect suggestions. Timing is cumulative decoder time divided by audio duration, excluding model loading, warmup, and file I/O. Resumed runs reuse cached timings, so use `--fresh` for a fresh timing comparison.
