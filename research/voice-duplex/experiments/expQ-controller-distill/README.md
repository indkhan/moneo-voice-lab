# expQ · A controller small enough for the loaded laptop CPU

**Caller failure.** In the live call, the turn controller's decision whether to stop for the caller arrived 0.3–10 s late on a busy CPU (LOG 39). A late STOP lets a stale amount keep playing.

**Target.** A step must finish in under 30 ms at p95 with at most 2 threads while Nemotron runs. Echo rejection, floor-take catches and backchannel talk-through must survive.

## Two independent proposals, then one decision (2026-12-01)

[PROPOSAL-astra.md](PROPOSAL-astra.md) (GPT-6.2 Astra) and the lead's view, written after only Astra's five-line summary, agree on the core:

- **The 38.7M encoder is the cost.** It takes 51 ms p95 at two threads, so shrinking only the controller cannot reach the target. Distil the whole path.
- **Keep the design:** two channels (mic and own playback) and an 80 ms decision.
- **Teacher and selection:** use `head` as teacher, select on dev only, and keep the spent test speaker closed.
- **Gates:** Astra's table (dev, SAPI probe, timed financial replay under load).

The lead's view adds five changes, all adopted:

1. **Cheap controls first.** Measure dynamic int8 `head` and GPU `head` in the loaded `replay --overlap`. If either meets the latency gate, it is a fallback while the student trains, and it says whether a GPU laptop needs the student at all.
2. **A size ladder, not fallbacks.** GPU time is not the constraint (the owner allows ~20 h). Train these together, with the lag-feature ablation on the smallest:
   - 88k GRU
   - ~350k GRU (width 128)
   - ~1.3M GRU (width 256)
   - ~0.8M transformer

   The smallest one that passes every gate wins. 88k may be too small to tell "wait" from "right", which differ in words, not prosody.
3. **Windows already cancels most echo on this laptop.**
   - **Measurement (`expP/echo_pairs.py`, 2026-12-01):** 25 assistant answers played through the Realtek speakers. The Realtek mic array captured residual echo at -46 to -84 dB relative to the played signal (median -68 dB), around the -67 dBFS noise floor. The linear correlation was about 0, so a platform echo canceller is working.
   - **What this changes:** the open risk on this device is no longer echo but **double-talk**: the canceller may duck the caller's voice while the assistant talks.
   - **New required test:** a device capture of a person talking over playback, through the same capture path.
   - **Lag features:** Astra's lag-correlation features still matter where no platform canceller has the reference signal (for example other devices, or speakers attached through HDMI). Keep them, and let the ablation decide.
4. **The data includes what the teacher gets wrong.**
   - **Nasal backchannels:** every arm, the teacher included, stops on "mm-hmm" (LOG 37, 39). Train with the nasal backchannels in `tts-nasal.npz`.
   - **Hard labels there:** on those frames the hard label overrides the teacher's soft target.
   - **Real echo:** the recorded echo pairs (`audio/experiments/echo/pairs-*`) are one echo condition.
5. **The teacher can change.** If expP run 2 or run 3 passes its promotion rule and beats `head` on dev, it becomes the teacher. Otherwise `head` stays.

**Owner.** GPT-6.2 Astra owns expQ end to end: implementation, GPU-queue jobs, analysis and LOG entries. The lead reviews promotions and has important findings independently checked.

## Frozen run Q1

1. **Loaded timing controls first.** Run the LOG 39 software overlap fixture with Nemotron Q8_0 (four ASR threads), controller threshold 0.5, one-frame persistence and two controller CPU threads. Screen CPU dynamic qint8 on both transformer stacks and CUDA fp32 head on all eight cells once, in the order Okay, Right, Yeah, Mm-hmm, each dry then −30 dB. Keep encoder input projection fp32 because the tokenizer reads its weight dtype. Report every failure, per-call worker and decision lag p95, and host CPU load. A single pass only screens a fallback. The matched five-repeat replay and financial audit below are required for promotion. GPU timings include host/device transfer.
2. **Teacher lock.** Start with run-1 head. Read only expP's published aggregates and matching best weights for the two named arms of each of runs 2 and 3. Require a completed SAPI probe (all six conditions), all expP promotion bars, and strictly higher run-1 dev objective. Choose highest objective, then lexicographic run/arm; retain head on a tie with head. Record missing/failed candidates and every eligibility decision before generating labels. No test-contributor reads.
3. **Training population.** Use expP train-only voices, matched train contributors, and the original splits. In each block of 20 episodes, seven floor-takes share a mixture seed with seven no-caller controls; six are backchannels, half drawn from the extra nasal bank. Use expP's clipping, quiet echo share 0.4, and 0.25 probability of a recorded train-voice pair. On one quarter of synthetic echo seeds advance the playback reference by 160 ms to exercise longer acoustic delays. Cache causal log-mels, four teacher logits, hard labels and nasal override masks privately. Size the common corpus in blocks of 20 from a 260-episode pilot using measured end-to-end throughput, a two-hour budget and a 32,000 episode ceiling. Pilot data is train only. Use the same completed blocks and order for all arms.
4. **Distillation.** Two-layer GRUs of width 64/128/256 with respective hop projections 32/64/128, and a four-layer width-128 rotary transformer with 64 decision frames of history. Ablate the lag bank by zeroing it for a second width-64 model. Also run a width-64 hard-label-only control. Linear projection and the 17 mean-centered lag correlations condition each decision on eight causal 10 ms hops per channel. Half hard CE (WAIT weight 0.5) and half temperature-2 KL ×4 on valid frames. On labelled nasal BACKCHANNEL frames the full loss is hard CE. Onset and post-STOP frames are ignored in both losses. Seed 2026, AdamW lr 0.001, gradient norm 1, common shuffled mini-batches of 20. Evaluate every epoch and at the shared time limit (12 h, maximum 32 epochs). Keep each arm's earliest best checkpoint on the expP objective. Retain the completed generation for retries.
5. **Selection and scoring.** Fixed original expP dev (480, seed 12345, built before adding extras). Use the exact dev, synthetic SAPI and timed financial replay gates in the [proposal](PROPOSAL-astra.md#decision-and-budget). Before SAPI, lock the smallest qualifying student; break parameter ties by loaded timing on separate calibration calls (“I see”, dry then −30 dB), then arm name. No promotion if the lock fails a later gate. For the fresh synthetic echo challenge use 300 matched none/floor pairs, dev sources only, new mixture seeds starting at 900000, shared playback and noise. These mixtures and the historical SAPI fixture reuse scenario families and are diagnostic rather than a new family holdout. Compare against head at 0.5 and report shuffled-playback sensitivity separately. Confirm chunk equivalence (1, 4 and 8 frames, maximum probability difference 1e-4) and bounded streaming state on ten minutes of repeated signal.
6. **Financial replay.** For the locked model and head run five repetitions of the eight cells above, alternating which runs first across cells and repeats. Score every scheduled cell including failed injections. Count missed requests, wrong/stale completed labelled amounts in rendered PCM and time from the replacement request's end to its completed correct figure. Decode the rendered streams offline, retain uncertain decodes for review. Seven historical passing cells must each pass ≥4/5, total ≥35/40, every per-run p95 worker <30 ms and lag <80 ms, every successful cut ≤700 ms. Zero wrong/stale amounts, no increase in misses, replacement p95 ≤head +80 ms. A partial/uncertain audit cannot pass.
7. **Device test, after lock.** Use the expJ WASAPI path on the same laptop with its normal Windows processing. Keep a new participant and their new scenario families entirely in this capture. Pair quiet-room caller-only trials with double-talk and playback-only controls. Keep the clean playback, processed mic, capture flags and independently annotated caller onsets/ends private. Compare RMS on annotated voiced spans and score head/student on identical pairs. Require zero echo-only or pre-onset stops, floor recall within two percentage points of head, backchannel talk-through within one event of head, and median catch ≤head +80 ms. Report denominators; one participant cannot establish population performance. Capture begins only with a person present and ready.

For the 300-pair challenge accept consecutive seeds only when echo is present and the clean playback RMS in the first 80 ms after caller onset is at least −60 dBFS. This audio-only inclusion rule ensures all 300 floor events contain double-talk. Compare floor catches within 700 ms. The device script schedules eight playback-only controls and eight paired spoken trials (four floor, four backchannel). A reviewer labels the processed microphone files before either model scores them.

## Q1 result and amendment Q1b (frozen 2026-12-02, before any downstream gate was opened)

- **Q1 at the frozen threshold of 0.5: no arm qualified on dev** (`fit/receipt.json`). Every student caught too few floor-takes: 94–146 within 700 ms, against a gate of 150. Meanwhile each talked through more backchannels than the teacher (91–142, against the teacher's 76).
- **A dev-only threshold sweep (`threshold_sweep.py`) separated two causes:**
  - The GRUs rank STOP worse than the teacher. Lowering their threshold adds early and false stops faster than catches, and they qualify at no threshold.
  - `transformer128` (865,572 parameters) qualifies at 0.35 and at 0.4. At 0.4 it catches 155/160 floor-takes within 700 ms, with 0 early stops, 1 false stop, 74 backchannels talked through and a dev objective of 227. The teacher `head-r3` scores 197.
- **Amendment Q1b.** Each arm's STOP threshold is chosen on dev, which is the same data that already selects its checkpoint: the qualifying threshold with the highest dev objective. The chosen threshold is folded into the export as a STOP-logit bias of ln((1−t)/t), that is +ln(1.5) for t = 0.4. Then P'(STOP) ≥ 0.5 exactly when P(STOP) ≥ t, so every downstream gate runs unchanged at 0.5.
  - **Lock:** `transformer128` at t = 0.4, written to `fit/transformer128-t40.pt`.
  - **Gates still to run, in order, with no change to Q1's proposal gates:** chunk parity, the SAPI probe, then the loaded timed financial replay (latency and amounts).
  - **The dev numbers are now optimistic.** Dev has chosen the checkpoint, the threshold and the arm, so it is no longer an unbiased estimate. The SAPI probe and the replay are the first unbiased checks.

## Q2: closing the voice-diversity gap (frozen 2026-12-02, before labelling)

**Why.** The Q1b student matched the teacher on dev voices but failed the SAPI probe on unseen voices (LOG 44).

**Data.**
- 96,000 new train episodes: blocks 1600–6399, generated by `q_data.AugMixtures` and labelled by the same locked teacher, `head-r3` (`label2.py`).
- Every train voice clip also appears at speeds of 0.88×, 0.94×, 1.06× and 1.12×. This covers assistant answers, floor-takes, real requests and backchannels, including the nasal ones.
- Together with Q1's 32,000 unaugmented episodes, training sees 128,000. Dev is Q1's fixed cache. The SAPI voices are never trained on.

**Training (`fit2.py`).**
- Four arms: `transformer128` (866k parameters), `transformer96` (503k), `transformer64` (238k) and `transformer64-l2` (138k).
- 16 epochs, with the learning rate on a cosine decay from 1e-3 down to 1e-5. Q1's loss, seed 2026 per arm. Every epoch is saved.
- For each arm, the (epoch, STOP threshold in 0.25–0.5) pair is chosen on dev: the highest dev objective among the qualifying thresholds. Its export carries the folded bias (Q1b).

**Selection and gates.**
- Every dev-qualified arm runs the SAPI probe. The SAPI gates are those of the proposal: zero echo-only and early stops, ≥30/48 backchannels and ≥44/48 floor-takes with no echo, and ≥24/48 floor-takes at -20 dB.
- Lock rule: the smallest arm that passes SAPI. This makes SAPI a selection set too, so the loaded timed financial replay (proposal gates: p95 step < 30 ms on ≤ 2 threads, decision lag < 80 ms, amounts) is the held-out check that decides promotion.
- If no arm passes SAPI, the next step is distillation on public multi-speaker speech labelled only by the teacher (LOG 44).

## Q2 held-out replay and Q3 (frozen 2026-12-02, before labelling Q3)

**Q2 replay gate: failed (`replay-score.json`).** 40 matched runs against `head-r3` with Nemotron on 4 threads and the controller on 2.
- **Speed passed easily:** student step p95 under 15.9 ms in every run (median 3.9 ms), decision lag p95 under 16.4 ms. The `head-r3` CPU path took 92 ms and 138 ms (medians of per-run p95) and lagged up to 2.5 s.
- **It passed every cell with -30 dB echo (20/20) and failed every cell without echo (0/20).** In the failed cells it talked through the transport question as if it were a backchannel, so the grocery amounts went on playing (20 stale).

**Cause, found offline with the same SAPI fixtures.**
- The live controller runs continuously, so its 5 s attention window still holds the caller's own request from just before the reply. Training episodes always begin inside a reply.
- That prior caller turn lowered P(STOP) on the question, without echo, from 0.67 to 0.43.
- Streaming and offline outputs are identical (max difference 0.0), so this is the training distribution, not the adapter.
- A reset of the student's state at each reply start (`student:<path>+reset`) fixed the "Mm-hmm" cell but made the student stop on "Okay".
- The replay has now been used for development, so it is no longer held out. Q3's replay runs on four new backchannels ("Sure.", "Got it.", "I see.", "Uh-huh."), and the device capture remains the final held-out test.

**Q3.**
- **Data.** 64,000 call-shaped episodes (`q_calls.py`), speed-perturbed as in Q2 and labelled by `head-r3`.
  - 70% begin with the caller's request, whose region is ignored in the loss, before the reply starts.
  - Over the reply comes a floor-take, a backchannel, nothing, a backchannel then a floor-take, or two backchannels (25/20/20/25/10%).
  - A fixed call-shaped dev set of 480 episodes, seed 54321, uses dev voices only.
- **Training (`fit3.py`).** `transformer64-l2` and `transformer64` continue from their Q2 selections, on Q2's 128k plus Q3's 64k episodes. 8 epochs, learning rate 3e-4 with cosine decay, every epoch saved.
- **Selection.** The (epoch, threshold) pair with the highest call-shaped dev objective, among those where the original single-event dev set still qualifies at that threshold.
- **Gates, then lock.** Each arm must pass the same SAPI gates, then the loaded replay on the four new backchannels with the proposal's gates. The smallest arm passing both is locked.
