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
