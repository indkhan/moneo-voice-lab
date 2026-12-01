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

## Run 2: fixing `full`'s early stops (frozen 2026-12-01, before training)

Run 1's `full` arm (LOG 37–38) caught every floor-take but stopped 10 times before the caller spoke under -40 dB echo. Hypothesis: training had too few chances to learn "keep talking through quiet echo". WAIT frames carried a loss weight of only 0.2. Only 20% of episodes had no caller event, and quiet echo (-45 to -35 dB) was rare.

- Two `full` arms, 120 min each, run `20261201-run2`. Everything else is as in run 1: encoder frozen, seed 2026, same dev set.
  - `full-mix`: training episode shares 35% floor-take, 30% backchannel and 35% no caller. 40% of echo episodes are drawn at -50 to -35 dB. The dev objective counts early and false stops 4× instead of 2×.
  - `full-mixw`: the same, with WAIT loss weight 0.5 instead of 0.2.
- Promotion uses run 1's SAPI probe bars (`head` passed them in LOG 37). A run-2 arm replaces `head` only if both hold:
  1. it passes all of those bars;
  2. on run 1's dev set, with run 1's objective (penalty 2×), it beats `head`'s 194.

  If both arms qualify, the higher dev objective wins. The SAPI probe is now on its second use and the test contributor is spent (LOG 38), so a winner still needs the live-call test before it counts as better.

## Run 3: hummed backchannels and real laptop echo (frozen 2026-12-01, before training)

Every arm still stops on "mm-hmm" (SAPI probe: 10–12 of 12 in all arms; live-call replay, LOG 39). Run 3 adds two kinds of training data:

- 500 hummed or nasal backchannels: "mm", "hmm", "mm hmm", "uh huh" and similar, two renderings per voice (`render_nasal.py`, `tts-nasal.npz`).
- 25 recorded echo pairs (`echo_pairs.py`): assistant answers played through this laptop's speakers and captured by its microphone array. Windows' capture processing left residual echo at a median -68 dB relative to playback, around the noise floor. 25% of training episodes use a train-voice pair.

Run `20261201-run3`, both arms from the released weights, with the same dev set as runs 1–2:
- `head-r3`: 30 min.
- `full-r3`: 120 min, with run 2's `full-mixw` settings (shares 35/30/35, 40% quiet echo, WAIT weight 0.5, penalty 4×).

Promotion is the same as run 2: pass run 1's SAPI probe bars, and beat `head`'s dev objective of 194 (run 1's objective). The SAPI per-utterance stops on "mm-hmm" are reported next to the totals. The SAPI voices are never trained on.
