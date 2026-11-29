# Private recording corpus

This is the entry point for adding recordings, comparing local recognizers and preparing reviewed audio–text pairs for Moneo. The root `audio/` directory is Git-ignored in its entirety. It holds the original files, their names, the normalized recordings, clips, machine hypotheses, review database and exports.

## First batch · 29 November 2026

The ten originals were checked byte-for-byte against the attachments. Six were Opus and four were AAC, all mono at 48 kHz. Each contributor's files were grouped using the supplied names before preprocessing. A conversation or overlap recording can contain another voice. Check for helpers shared across recordings before treating a contributor holdout as an unseen-speaker result.

| Split | Contributor groups | Original files | Original duration | Candidate clips | Duration with clip padding |
|---|---:|---:|---:|---:|---:|
| Train | 2 | 5 | 18:59 | 143 | 11:12 |
| Development | 1 | 4 | 7:23 | 40 | 6:44 |
| Held-out test | 1 | 1 | 8:21 | 86 | 6:24 |
| **Total** | **4** | **10** | **34:43** | **269** | **24:20** |

The local speech benchmark ran on the 183 train and development clips. All 86 held-out clips received format and slice-integrity checks only. Six normalized recordings reached full scale on one or more samples. The manifest records the counts for listening review. Amplitude alone cannot establish audible distortion.

## Add a recording

1. Copy the original under `audio/originals/<split>/<contributor>/<batch>/<original filename>`. Use `train`, `dev` or `test` for the split. The batch directory is optional and lets a repeat contributor send another file with the same name. Look up returning contributors in this private tree and reuse their group and split. Assign a new group before decoding a new contributor.
2. Run the following from the repository root. Preparation probes the container, preserves a full recording with all pauses, and writes 16 kHz mono PCM16 WAVs. Every clip has a parent PCM hash and exact start and end samples. Equivalent decoded copies within a group become aliases. A conflicting group or split stops publication of the new manifest. Different lossy encodes of the same performance can still need manual deduplication.

```powershell
$f = "research/voice-duplex/experiments/expF-recording-evaluation"
uv run --python 3.11 --with faster-whisper==1.2.1 python "$f/prepare_corpus.py"
```

The bundled Silero detector uses a threshold of 0.5, a minimum speech duration of 150 ms, 850 ms of silence, 200 ms of padding and a 25 s maximum speech span. A candidate can contain several requests or only the beginning of one. The full WAV preserves the evidence needed to revisit a cut. Preparation applies no gain change or denoising.

3. Run the local comparison and optional reading-script lookup. The commands below use this lab machine's Parakeet cache. On another machine, point `$parakeetModel` to the Sherpa non-streaming int8 export. For Whisper alone, omit `--parakeet-dir $parakeetModel` and the active report will contain the two Whisper variants. Repeated runs reuse matching audio and model settings. [Paired ASR results and model commands](paired-asr.md)

```powershell
# One-time setup if the public Whisper weights are missing
hf download Systran/faster-whisper-base.en config.json model.bin tokenizer.json vocabulary.txt --revision 3d3d5dee26484f91867d81cb899cfcf72b96be6c

$parakeetModel = Join-Path $env:USERPROFILE "moneo-voice-tests/models/sherpa/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming"
uv run --python 3.11 --with faster-whisper==1.2.1 --with sherpa-onnx==2.0.1 python "$f/bench_corpus.py" --parakeet-dir $parakeetModel
uv run --python 3.11 --with faster-whisper==1.2.1 python "$f/reading_matches.py"
```

The reading index looks for whole turns anywhere in parts 1–3. Reordered, omitted, repeated and unscripted material can remain unassigned. The first batch produced 53 possible matches. A script match is a cue for listening. It never fills the reference transcript.

## Listen, correct and export

```powershell
python "$f/review.py" serve
```

Open the printed loopback URL. Select a recording or filter to clips where a number or currency changed. Play the selected span or add up to three seconds of context on either side. The green waveform marks the span to transcribe. Type the words actually spoken, including corrections, then choose the material type. **Verify & next** saves a reference, **Save as pending** keeps a draft and **Exclude clip** records an unusable example. Model transcripts and suggested passages start collapsed. Opening them is recorded on the saved review. Edits persist in `audio/reviews.sqlite3`. Reload the page after preparing or decoding another batch.

```powershell
python "$f/review.py" export --split train
python "$f/review.py" export --split dev
python "$f/review.py" score --split dev
```

Each export rewrites one private `audio/exports/<split>.jsonl` using **verified** references. It includes the WAV path relative to `audio/`, reference text, material type, contributor, recording, sample offsets and split. Select single-speaker material for single-speaker training and keep clips from the same performance together. Keep machine hypotheses, human references and synthetic fixtures distinguishable. The first batch starts with zero human-verified references.

The scorer sums word edits per clip against its own reference, using expF's English number normalization. It reports coverage and compares every variant on the same reviewed clips. Empty hypotheses count as deletions. Missing hypotheses reduce paired coverage. Selecting only disagreement clips changes the sample, so report results on that subset separately. Monetary correctness needs an exact-argument score.

For a frozen held-out evaluation, prepare independent references with `review.py serve --split test`, run the chosen `bench_corpus.py` configuration with `--held-out`, then use `review.py score --split test`. The test run writes a separate `asr-test.json`. Keep that contributor out of subsequent model and prompt selection.

## Related experiments

- [Paired recognition](paired-asr.md) measures the change from adding vocabulary hints and compares an independent transducer on the same human clips.
- [Pause boundaries](boundaries/README.md) tests energy gating and learned voice activity detection on identical gaps inside and between requests.
- [Synthetic financial arguments](synthetic-slots/README.md) compares direct extraction and an additional eligibility decision against known amounts, corrections and abstentions.
- [Realtime comparison](realtime-comparison/README.md) uses the synthetic fixture and the same financial scorer for a hosted comparison. The first batch contains only local model results.
