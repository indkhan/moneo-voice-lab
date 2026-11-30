# Compact ASR challengers

The caller failure is a late or misheard amount after a hesitation or correction. Nemotron 3.5 Streaming is the comparison baseline. Use the existing frozen expM subset of 60 train/dev clips with its two offline proxy references. Keep the held-out split closed. Compare end-of-clip text and latency, the normalized number sequence, and, for streaming systems, revisions and time to a stable number. A final-only decode can qualify as a verifier. Promotion for live recognition requires human-verified amounts and currencies, correction coverage, and time to the complete correct labeled answer in a matched call.

The first pass uses four CPU threads per model on the Windows i5-12450HX laptop. The RTX 3050 was occupied by expP training. Several CPU runs overlapped, so comparative timings are provisional. Earlybird receives native 80 ms blocks with next-word guessing disabled. Endpoint models receive each complete clip once. They get no credit for early recognition. The scorer excludes nonmatching clip IDs, and the timing results are software replays.

The corpus manifest SHA-256 is `785766c836ca5dde1fa49a3ceaabbb4eb1fcdf14d4442fb8f5093f7ccc7f94d8`. The Qwen3-ASR 0.6B CPU export SHA-256 is `f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8`. The prior Nemotron baseline uses transcribe.cpp 0.4.2 and the same corpus.

## Initial results

| Model | Compute / audio | Proxy WER | Exact normalized number sequences | Final latency, median | Finals over 2 s |
|---|---:|---:|---:|---:|---:|
| Nemotron 3.5 Streaming, prior run | 0.164 | 3.68% | 16/17 | 170 ms | 0/60 |
| Nemotron 3.5 Streaming, loaded rerun | 1.016 | 3.68% | 16/17 | 1,265 ms | 19/60 |
| Earlybird 29M, 80 ms streaming | 3.008 | 19.57% | 9/17 | 464 ms | 25/60 |
| Qwen3-ASR 0.6B, endpoint | 0.424 | 3.49% | 16/17 | 1,538 ms | 21/60 |
| Qwen3-ASR 1.7B, endpoint | 1.075 | 3.10% | 16/17 | 4,081 ms | 55/60 |
| Phonon 2.5 English, endpoint | 0.157 | 3.29% | 15/17 | 662 ms | 2/60 |
| Underdog Bark 3.0 Q8_0, endpoint | 0.365 | 2.52% | 16/17 | 1,472 ms | 19/60 |
| Canary 180M Flash, endpoint | 0.135 | 5.04% | 16/17 | 479 ms | 2/60 |
| Parakeet TDT-CTC 110M, endpoint | 0.132 | 6.20% | 16/17 | 593 ms | 1/60 |
| Parakeet Ultra, endpoint | 0.400 | 2.33% | 16/17 | 1,406 ms | 20/60 |
| TranscribePsy 250M EU-sub, endpoint | 0.215 | 5.23% | 16/17 | 812 ms | 8/60 |
| Granite Speech 5.0 470M TurboCTC, endpoint | 0.218 | 7.95% | 1/17 | 904 ms | 5/60 |
| Cohere Transcribe 2B, endpoint | 0.834 | 4.07% | 16/17 | 3,450 ms | 47/60 |
| Canary 1B v2, endpoint | 0.334 | 4.26% | 16/17 | 1,166 ms | 17/60 |
| Canary-Qwen 2.5B, endpoint | 0.787 | 2.91% | 17/17 | 3,045 ms | 46/60 |
| Granite Speech 4.1 2B, endpoint | 1.000 | 2.91% | 16/17 | 4,349 ms | 54/60 |
| SpeedASR 65M ONNX, endpoint | 0.100 | 25.78% | 16/17 | 442 ms | 0/60 |
| Parakeet Redux, WSL CPU endpoint | 0.159 | 4.07% | 17/17 | 663 ms | 3/60 |
| Rumble-2-Flash, Transformers CPU endpoint | 4.661 | 3.49% | 17/17 | 22,057 ms | 60/60 |
| Rumble-2-Flash Q8_0, endpoint | 0.236 | 3.29% | 16/17 | 966 ms | 9/60 |

Proxy WER uses the 44 clips where the two offline references agree within 10%. The number column uses the 17 of those clips with a reference number. The small WER gaps cannot settle actual amount accuracy. Phonon was efficient per second of audio, but it does its work at the endpoint. Qwen's trial used the locally available batch export without vocabulary hints.

Earlybird was the smaller process, at 702 MiB peak working set versus 1,256 MiB for Nemotron. It revised 62% of word positions, versus 4% for Nemotron, and its average real-time factor was 3.01 in the loaded run. It emitted some numbers earlier, but the stability metric measures persistence of a word in the model's own final transcript and cannot establish correctness. Earlybird matched both proxy references on 14 of the 24 clips with agreed nonempty number sequences, and added a number token sequence on three of the 35 agreed-empty clips. The loaded Nemotron rerun had the same proxy scores and worse timings than its prior run. The two streaming runs overlapped for part of their duration, with changing system load.

Bark used the [community GGUF conversion](https://huggingface.co/joshthomasdev/underdog-bark-3.0-gguf), SHA-256 `4090b9da6987e5e01b5bbdb748dd7e8f075ca801e11df995979219bd90b9c4b7`, in transcribe.cpp 0.4.2. The Qwen 1.7B Q4_K_M export SHA-256 was `b7afe3674f653fa84f712ed2440353c6e7cf7f93697fef76b05a26538b24844e`. An independent review checked the Qwen 0.6B and Phonon aggregate comparisons and the limitations of their endpoint scores.

On the 59 clips where both teachers agreed on normalized number tokens, including 35 with empty sequences, Qwen 0.6B corrected one Nemotron disagreement and introduced zero. Qwen 1.7B and Bark each corrected one and introduced one. Phonon corrected one and introduced two. This counts disagreement with the reference models and does not establish exact currency or cents against the recordings.

Granite emitted 25 currency symbols across its finals. This scorer strips symbols, while the Parakeet reference writes currency words. Its 1/17 is therefore a mismatch in the existing number-token metric, with currency formatting a known confound. Exact amount and currency would require a canonical monetary-value scorer and verified text.

## Release and runtime checks

- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) publishes 0.6B and 1.7B weights. The newer [Qwen Audio 3.1 ASR Flash Message](https://docs.qwencloud.com/changelog/models) is listed as a hosted release. No local weights were identified.
- [Underdog Bark 3.0](https://huggingface.co/ConwayResearch/Underdog-Bark-3.0) is a compact English option with a noncommercial license. [VibeVoice-ASR-Streaming 1.5B](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B) is a streaming hotword candidate with 5.65 GB of published model files. Its laptop headroom needs measurement.
- [Parakeet Redux](https://huggingface.co/moondream/parakeet-redux) downloaded and reached model initialization under Moondream 2.6.1. On Windows the CPU runtime selected the scalar path and raised `NotImplementedError` because the ternary weights require an int8 matrix-multiply kernel. There is no Redux score from that configuration.
- Redux completed in Ubuntu 24.04 under WSL on the same laptop with Moondream 2.6.1, CPU Torch 2.15.0, and `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`. The cached model revision was `2bf128600aac4b16946f7ed8372e56117fe5e23b`. Its decode includes writing a temporary WAV under `audio/`. On the 24 clips where both teachers agreed on a nonempty number sequence, Redux agreed with all 24, as did buffered Parakeet Unified. Nemotron agreed with 22. All three added zero number sequences on the 35 agreed-empty clips. One teacher is from the Parakeet family. Try the verifier on human-checked amounts before adding the endpoint work to the live call.
- TranscribePsy used [the Sherpa-ONNX int8 export](https://huggingface.co/rzrmayur/sherpa-onnx-transcribepsy-250m-eu-sub-int8/tree/9b611490371e2a729d9499c663a2de8c64138748) at revision `9b611490371e2a729d9499c663a2de8c64138748`.
- The Voxtral Mini 4B Realtime CPU endpoint trial loaded its Q4_K_M weights. It was stopped during replay when the 16 GB laptop had about 200 MB of physical memory free across concurrent jobs. This leaves its streaming mode and a standalone laptop GPU run open.
- [SpeedASR 65M](https://huggingface.co/SpeedAudio261119/SpeedASR-v1-65M/tree/222829c201d4f94538af7c3af83a1d933d312721) ships ONNX files in addition to its Linux CUDA reference runtime. Sherpa-ONNX autodetected those files. This is the Windows CPU ONNX result, with no numerical parity claim against the published CUDA decoding setup.
- [Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash/tree/95bd5f9133a2398e5e48a98c089fe48e122bde97) at revision `95bd5f9133a2398e5e48a98c089fe48e122bde97` also matched 24/24 agreed number-bearing clips and added no numbers on the 35 agreed-empty clips. This used Torch 2.15.0 CPU and Transformers 5.24.1 with the default transcription template. The fillers-on comparison remains open.
- The [Rumble Q8_0 conversion](https://huggingface.co/TalkMate/rumble-2-flash-gguf/tree/6a3c0435743af7d01bc2111a1698f4c73b194ab5) ran in stock transcribe.cpp 0.4.2 (SHA-256 `d809f8a914df163104f2ea20c08fa3fa0dc84d8ae578cf4372206fabe1a07c0c`). The stock runtime omits the conversion author's template patch. Load, quantization and template differ from the Transformers run, so the timings characterize the two configurations.
- Nemotron Labs Unified ASR, Kyutai 1B and VibeVoice-ASR-Streaming did not complete a laptop run here. Nemotron Labs publishes a NeMo checkpoint and a GPU-oriented runtime. Kyutai and VibeVoice need separate streaming adapters. Full-duplex controllers require an overlap test with playback, which this corpus replay does not exercise.

## Reproduce

From the repository root in PowerShell, with the original expM corpus and references already prepared:

```powershell
$p = 'research/voice-duplex/experiments/expM-model-candidates/streaming-asr'
$py = 'audio/experiments/expM/venv/Scripts/python.exe'
& $py "$p/challengers.py" qwen3-asr-0.6b_endpoint qwen3-asr-0.6b/Qwen3-ASR-0.6B-Q8_0.gguf --step 21
& $py "$p/challengers.py" qwen3-asr-1.7b_endpoint qwen3-asr-1.7b/Qwen3-ASR-1.7B-Q4_K_M.gguf --step 21
& $py "$p/score.py" --out audio/experiments/expM/challengers-results.json
```

For Earlybird, download [the model and loader](https://huggingface.co/sahilmahendrakar/Earlybird-29M/tree/b24d6bd6b92ab2a0ef31e438b775662d495c0860) at revision `b24d6bd6b92ab2a0ef31e438b775662d495c0860`. Use a separate CPU environment with Torch 2.15.0, Transformers 5.24.1, psutil, soundfile, scipy and faster-whisper. Put the model directory on `PYTHONPATH` and pass that directory as the second argument to `challengers.py earlybird`. For Phonon, install `fermion-research==0.2.15` and `zstandard` in that environment, set `FERMION_CPU_THREADS=4`, and run `challengers.py phonon_endpoint phonon-2.5-en --step 21`. Transcripts and run receipts stay under `audio/`.

For Redux, install Moondream 2.6.1 and the same corpus-loading dependencies in a native Linux filesystem environment. Run from the repository root in Ubuntu 24.04:

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python \
  research/voice-duplex/experiments/expM-model-candidates/streaming-asr/challengers.py \
  redux_endpoint moondream/parakeet-redux --step 21
```
