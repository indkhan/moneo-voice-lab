# ExpP · Fine-tuning the RightNow controller for finance-call overlap

**Caller failure.** The assistant stops when a caller says "mm-hmm" or "okay". The released RightNow controller kept talking through only 13 of 48 SAPI backchannels (LOG 34). It was also the only detector tested that never stopped on the assistant's own echo, so that property must survive any fine-tune.

**Frozen before training (2026-11-30).**

- **Model.** RightNow Duplex v0 at `55940281`. The 38.7M encoder is always frozen. Three arms run on the same data stream and seed:
  - `frozen`: the released weights.
  - `head`: final LayerNorm and output layer only. This control asks whether the frozen features already separate the classes.
  - `full`: all 89M controller parameters.
- **Data.**
  - Episodes are 12 s and two-channel, generated on the fly (`train.py`). The assistant channel holds Phonon-voiced finance answers. The microphone channel holds room echo of the assistant at -45 to -12 dB, or none (25%), plus noise and sometimes soft saturation.
  - Each episode has one caller event: a floor-take (40%), a backchannel (40%) or nothing (20%).
  - Floor-takes are half synthetic phrases and half real requests. The real requests are the 46 train-contributor clips that `reading-matches.json` matched to Part 1–2 single-speaker script prompts.
  - Part 3 "talking over the assistant" clips are excluded. Both voices share one channel there, so they cannot supply the clean assistant channel and would mislabel backchannels as interruptions.
- **Labels.** These follow RightNow's `build_timeline.py`:
  - STOP for the six 80 ms frames after a floor-take onset, then ignored.
  - BACKCHANNEL from one frame after a backchannel onset to its end.
  - WAIT elsewhere.
  - The onset frame is ignored. START is not trained, so the fine-tuned START output is not usable.
- **Splits.**
  - Phonon voices: 20 for training. Five go to dev: Hadley, Miles, Imogen, Teddy and Bryony.
  - Contributors: the train contributors for training, the dev contributor (5 matched clips) for dev.
  - The test contributor is never loaded. The SAPI David and Zira voices of the expM probe are never trained on. Some short words ("okay", "wait", "stop") occur in both, but not the probe's long floor-take.
- **Selection.**
  - The fixed dev set has 480 episodes with seed 12345.
  - At threshold 0.5 the objective is backchannels talked through + floor-takes caught within 700 ms − 2 × (echo-only stops + stops before the caller spoke).
  - The best dev checkpoint per arm is kept.
- **Promotion to a live-call test.** A fine-tuned arm is promoted only if, on the SAPI overlap probe at threshold 0.5:
  - it talks through at least 30 of 48 backchannels with no echo (frozen: 13);
  - it catches at least 41 of 48 floor-takes with no echo, which is 90% of frozen's 46;
  - it stops 0 times on echo-only runs and 0 times before the user speaks, at every echo level.

  The test contributor is opened only after promotion, in a single run.

- **Test-contributor check (frozen 2026-12-01, before the test clips were opened; `test_check.py`).**
  - Test clips get the same filter as training: Whisper base.en and Parakeet must agree on a Part 1–2 script prompt. Matching runs in memory, and only clip IDs are stored, privately.
  - There are 480 episodes with seed 777. The assistant channel and the backchannels use dev Phonon voices. Every floor-take is a real test-contributor request.
  - `head` is confirmed if, at threshold 0.5 and compared with `frozen`:
    - it catches at least 90% as many floor-takes within 700 ms;
    - it has no more stops before the caller spoke, on floor-take or backchannel episodes;
    - it has no more false stops on episodes with no caller speech.
  - Backchannel talk-through is reported but does not decide the result here, because those backchannels are dev-voice synthetic. `full` is reported for information only.

**What this is.** A timed software replay on synthetic and script-read speech. It is not a device capture or a human evaluation. No financial outcome is measured until the live-call test.

## Running it unattended

```powershell
# Detached: survives the terminal or agent session. Progress: audio/experiments/expP/logs/status.json
powershell -File research/voice-duplex/experiments/expP-controller-finetune/launch.ps1
```

`pipeline.py` waits for or runs `render.py` (about 20 min, CPU). It then runs `frozen`, `head` (20 min), `full` (75 min) and `probe.py` (SAPI probe per arm). Run outputs, weights and receipts stay under the ignored `audio/experiments/expP/runs/<run>/`. Only aggregate counts are written to `results.json` here.

Environment: `audio/experiments/expM/venv-cuda`. It is Python 3.11 with torch from the cu130 index, numpy 2.4.6, safetensors 0.8.0, scipy, ptts 0.7.1, huggingface_hub and pywin32. The hardware is an RTX 3050 6 GB with an i5-12450HX. A smoke run used 2.2 GB of GPU memory at about 170 steps per minute with batch 8.
