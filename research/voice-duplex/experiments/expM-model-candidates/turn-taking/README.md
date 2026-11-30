# Turn-end and backchannel detector candidates

Two synthetic probes of candidate turn-taking models on Windows SAPI speech. Neither is human audio, a device capture or a call. Both are timed software replays on one CPU. Treat the numbers as screening evidence for what to test on recordings next.

## Part 1: turn-end detectors on expF's boundary timelines

Audio: the same 24 timelines as [expF boundaries](../../expF-recording-evaluation/boundaries/README.md). `common.py` imports expF's `run.py` and reuses its voices, cases, gaps, lead and tail silence, phrase spans and `score()` unchanged. The script re-runs expF's energy and Silero gates first and matches the published counts (`expf_reproduces: true` in `results.json`).

Second fixture, added because the expF pieces are synthesized separately and each fragment ends with sentence-final prosody: each case is synthesized once (SSML bookmark at the boundary), cut at the last/first active 10 ms block around the bookmark and given the same inserted gap (200/600/1200 ms). "Continuous prosody" below means this fixture (24 timelines, same 12 unfinished + 12 distinct-pair opportunities). Both fixtures are SAPI.

Detectors (all replayed through expJ's energy onset and quiet tracking; a forced cut after 1,500 ms of silence applies to every detector, equal to the tail):

- `energy_silence_N` / `silero_silence_N`: expF's silence gates (controls). Silero latency = segment end + silence window.
- `sava_policy_T*_m*`: Inworld SAVA 1.0.0 (25.5M parameters, PyTorch CPU, 1 thread) streamed one 40 ms frame at a time through the package's reference `TurnSegmenter`. `T` is the turn threshold, `m` is `min_silence_before_check_ms`, pre-roll 200 ms. Its own speech head defines pauses (120 ms lookahead).
- `energy_silenceS_AND_sava_turnT`: energy silence of at least S ms AND SAVA's on-time turn probability >= T (the requested combination).
- `energy_silenceS_AND_smartturnP`: Pipecat Smart Turn v3.2 CPU ONNX on the last 8 s of the current turn, evaluated every 100 ms of pause once S ms of silence has elapsed; complete if P(complete) >= P. Features use `WhisperFeatureExtractor(chunk_length=8)` and Pipecat's front-padding.
- `energy_silenceS_AND_lexical`: faster-whisper base.en int8 on the turn audio so far (every 200 ms during pause), then a slot rule in `endpointing.py` (`lexical_complete`). Incomplete if the last word is a function word or a bare number, a log request lacks number+currency unit, or a question lacks a period slot (today/week/month/...). Decision time includes the measured ASR wall time. The rule was written after reading the four fixture sentences, so it is optimistic about generalization. It is a control, not a product rule.
- Combinations with `_AND_` chain these.

Metrics follow expF: premature cut = both halves of an unfinished request matched by different segments; missed boundary = a distinct pair merged or a phrase missed; missed phrase = phrase not covered by any segment. Boundary latency = decision time minus authored end of the first request for correctly split pairs. Final latency = decision time minus end of the last phrase, over decisions made by the detector (forced backstop cuts are counted separately). Decisions land on a grid (20 ms for energy, 40 ms SAVA, 100 ms Smart Turn, 200 ms lexical), so latency has that quantization.

### expF fixture (separately synthesized pieces)

| Config | Premature cuts /12 | Missed boundaries /12 | Missed phrases /48 | Boundary latency median (max) ms | Final latency median (max) ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| energy 360 ms (expF) | 8 | 3 | 0 | 230 (348) | 338 (362) |
| energy 850 ms (expF) | 4 | 8 | 0 | 786 (848) | 838 (862) |
| Silero 360 ms (expF) | 8 | 4 | 0 | 373 (396) | 377 (404) |
| Silero 850 ms (expF) | 4 | 8 | 0 | 863 (886) | 867 (894) |
| SAVA policy T0.7, m0 (T0.5 identical) | 12 | 0 | 0 | 165 (188) | 177 (217) |
| SAVA policy T0.97, m0 | 5 | 1 | 0 | 148 (348) | 182 (412); 9 forced |
| SAVA policy T0.7, m200 | 8 | 4 | 0 | 325 (348) | 337 (377) |
| SAVA policy T0.97, m200 | 4 | 4 | 0 | 325 (348) | 342 (412); 9 forced |
| energy 160 AND SAVA turn 0.7 | 12 | 0 | 0 | 86 (148) | 141 (198) |
| energy 360 AND SAVA turn 0.7 | 8 | 4 | 0 | 286 (348) | 341 (382) |
| energy 160 AND Smart Turn 0.5 (0.8 identical) | 12 | 0 | 0 | 262 (349) | 285 (371) |
| energy 360 AND Smart Turn 0.5 | 8 | 4 | 0 | 453 (505) | 459 (579) |
| energy 160 AND lexical | 0 | 1 | 0 | 920 (1086) | 1058 (1819) |
| energy 360 AND lexical | 0 | 4 | 0 | 1152 (1547) | 1185 (1764) |
| energy 160 AND SAVA 0.7 AND lexical | 0 | 1 | 0 | 920 (1086) | 1058 (1819) |
| energy 160 AND Smart Turn 0.5 AND lexical | 0 | 1 | 0 | 920 (1086) | 1058 (1819) |
| energy 160 AND SAVA 0.7 AND Smart Turn 0.5 | 10 | 1 | 0 | 257 (407) | 329 (568) |

### Continuous-prosody fixture

| Config | Premature cuts /12 | Missed boundaries /12 | Missed phrases /48 | Boundary latency median (max) ms | Final latency median (max) ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| energy 360 ms | 8 | 3 | 0 | 224 (342) | 338 (359) |
| energy 850 ms | 4 | 8 | 0 | 778 (842) | 838 (859) |
| Silero 360 / 850 ms | 8 / 4 | 4 / 8 | 0 | 367 / 857 | 377 / 867 |
| SAVA policy T0.5-0.9, m0 | 0 | 0 | 0 | 159 (182) | 167 (190) |
| SAVA policy T0.97, m0 | 0 | 1 | 0 | 147 (382) | 167 (190) |
| SAVA policy T0.7, m200 | 0 | 4 | 0 | 319 (342) | 327 (350) |
| SAVA policy T0.7, m360 | 0 | 4 | 0 | 479 (502) | 487 (510) |
| energy 160 AND SAVA turn 0.7 | 0 | 0 | 0 | 79 (142) | 140 (161) |
| energy 360 AND SAVA turn 0.7 | 0 | 4 | 0 | 279 (342) | 340 (361) |
| energy 160 AND Smart Turn 0.5 | 11 | 0 | 0 | 282 (332) | 321 (536) |
| energy 160 AND Smart Turn 0.8 | 10 | 0 | 0 | 282 (332) | 321 (675) |
| energy 360 AND Smart Turn 0.5 | 8 | 4 | 0 | 452 (534) | 489 (668) |
| energy 160 AND lexical | 2 | 1 | 0 | 1046 (1315) | 1031 (1394) |
| energy 160 AND SAVA 0.7 AND lexical | 0 | 1 | 0 | 1046 (1315) | 1044 (1394) |
| energy 160 AND SAVA 0.7 AND Smart Turn 0.5 | 0 | 1 | 0 | 289 (400) | 375 (668) |

Per-gap counts for every configuration are in `results.json` (`by_gap`). The missed boundaries in the 200 ms-silence rows are the 200 ms gaps (4 pairs), which a 200 ms or longer silence gate cannot split by construction. The single remaining miss for the lexical and combined rows is also at the 200 ms gap, where ASR time exceeds the gap.

### Reading the endpoint results

- SAVA's turn head found no usable signal on the expF fixture. It called every unfinished fragment complete (turn probability 0.83-1.00 within 360 ms of the fragment ending, even at a 1,200 ms gap), so it cut 12/12 at m0 and 8/12 behind a 200 ms silence gate. Only T0.97 reduced premature cuts (5/12), at the price of forced backstop cuts (9) that wait 1,500 ms.
- The continuous fixture reverses this for SAVA: turn probability stayed near 0.0-0.2 through 1,200 ms of silence after "...at Lidl for" and "I paid thirty", and rose to ~1.0 after complete sentences. At m0 it had no premature cuts, no missed boundaries (including all 200 ms gaps) and 159 ms median boundary latency (167 ms to end the final request), with a stable plateau across T0.5-0.9. A 200 ms or 360 ms silence gate on top only added latency and missed the 200 ms gaps.
- Smart Turn v3.2 said complete (P 0.77-0.99) for the unfinished fragments on both fixtures; it cut 11/12 on the continuous fixture at 160 ms silence and still 8/12 behind 360 ms. It did not discriminate here at either threshold.
- The lexical control had 0/12 premature cuts on the expF fixture and 0-2/12 on the continuous fixture, but its latency is 0.9-1.3 s (base.en wall time 0.9 s per prefix on this CPU) and it misread "Lidl" as "little" (the rule still held because the amount slot was the cue). ASR errors on amounts would change the rule's output; this test does not measure that.
- Combination with SAVA AND lexical matched the lexical-only safety (0 premature) with the same latency. No combination beat SAVA alone on the continuous fixture.
- Interpretation limit: SAVA and Smart Turn may be reading prosody (continuation contour, no final fall), not meaning. The two fixtures differ only in prosody, and SAVA flipped completely between them. Whether SAVA's separation survives human hesitations, fillers, and mid-request pauses with falling intonation is untested. Do not read these as fixed accuracy.

### CPU cost (i5-12450HX, process CPU time, `time.process_time`)

| Component | CPU per call | Notes |
| --- | ---: | --- |
| Energy gate | 0.005 ms per 20 ms frame | expJ `voiced` |
| SAVA streaming push (1 torch thread) | 17 ms per 40 ms frame (about 42% of one core) | wall 17.6 ms. With 4 torch threads: 53 ms CPU, 13.8 ms wall per frame (one timeline) |
| Smart Turn v3.2 int8 ONNX, 1 thread | 118 ms wall (203 ms CPU) per evaluation | 4.3 ms features, 131 ms ONNX in a separate micro-timing. At one evaluation per 100 ms that is above real time on one thread. The published 12 ms figure was not reproduced on this CPU |
| faster-whisper base.en int8, 4 threads | 0.9 s wall (3.1 s CPU) per evaluation | prefix of 1-6 s of audio |
| Pipecat backchannel ONNX fp32 | 0.85 ms per 40 ms chunk | part 2 |

## Part 2: Pipecat backchannel detector vs a VAD-onset barge-in rule

Model: `pipecat-ai/backchannel-detector` fp32 ONNX (inputs 16 kHz 40 ms chunk, `bot_state` [1,2,8], streaming caches). The pipecat-vap source was not reachable (404), so `bot_state` is built from the model card: speaking flag, seconds since bot onset (/5, clipped), seconds since the bot's last pause of at least 200 ms (/5), a constant for seconds since bot stop (1.0 assumed because the bot has not stopped; 0.0 also tested), filler 0. This encoding is unverified. p(floor) = negative + floor_take. A stop fires at the first chunk whose p(floor) >= threshold.

Design (`backchannel.py`, 584 runs): two bots (Zira, David) each speak a roughly 15 s finance summary; the user (David or Zira, 4 backchannels: "mm-hmm", "okay", "right", "yeah"; 4 floor-takes: "wait", "no, actually make it March", "stop", "hold on") starts 1.5, 3.5 or 5.5 s into the bot speech. The mic is the user plus echo (the bot playback, 40 ms delay) at -20, -30, -40 dB or none (ideal echo cancellation); user gain 0 dB and -12 dB for some conditions. 48 floor-take runs and 48 backchannel runs per condition, plus echo-only controls. Naive rule: any mic speech longer than 200 ms stops playback (energy gate 0.009 RMS, and Silero via faster-whisper). "Caught" = a stop from the user's onset to utterance end + 1 s; "before user spoke" = a stop earlier than the user's onset (echo-triggered). Time to catch is from the user's onset.

| Mic | Policy | Floor-takes caught /48 (within 700 ms) | Median catch ms | Floor runs stopped before user spoke | Backchannels talked through /48 | Backchannels that stopped bot | Stopped before user spoke (backchannel runs) | Echo-only false stops /2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no echo | Pipecat thr 0.5 | 48 (48) | 120 | 0 | 24 | 24 | 0 | 0 |
| no echo | Pipecat thr 0.7 | 32 (32) | 120 | 0 | 36 | 12 | 0 | 0 |
| no echo | Pipecat thr 0.9 | 12 (12) | 200 | 0 | 48 | 0 | 0 | 0 |
| no echo | naive energy > 200 ms | 42 (42) | 240 | 0 | 0 | 48 | 0 | 0 |
| no echo | naive Silero > 200 ms | 48 (48) | 249 | 0 | 0 | 48 | 0 | 0 |
| echo -40 dB | Pipecat thr 0.7 | 0 | - | 48 | 0 | 0 | 48 | 2 |
| echo -40 dB | Pipecat thr 0.9 | 13 (12) | 240 | 2 | 44 | 2 | 2 | 1 |
| echo -40 dB | naive energy | 42 (42) | 240 | 0 | 0 | 48 | 0 | 0 |
| echo -40 dB | naive Silero | 0 | - | 48 | 0 | 0 | 48 | 2 |
| echo -30 dB | Pipecat thr 0.7 / naive energy / naive Silero | 0 / 45 / 0 | - / 240 / - | 48 / 0 / 48 | 0 / 0 / 0 | 0 / 48 / 0 | 48 / 0 / 48 | 2 / 0 / 2 |
| echo -20 dB | Pipecat thr 0.9 | 7 (5) | 160 | 41 | 0 | 2 | 46 | 2 |
| echo -20 dB | Pipecat thr 0.7 / naive energy / naive Silero | 0 / 0 / 0 | - | 48 / 48 / 48 | 0 | 0 | 48 / 48 / 48 | 2 / 2 / 2 |

Per utterance at the no-echo, thr 0.7 setting (12 runs each): stopped on "stop" 12/12 (median 80 ms), "no, actually make it March" 12/12 (120 ms), "wait" 6/12 (120 ms), "hold on" 2/12 (320 ms); backchannel "mm-hmm" stopped the bot 12/12, "okay", "right" and "yeah" 0/12. At thr 0.9 only the long "no, actually make it March" cleared the threshold (12/12). `results.json` has the full thresholds, the persistence-2 variants, the 0.0 bot-stop variant and the -12 dB user.

Reading: with no echo, thr 0.7 passed three of four backchannel words and the long floor-take. It still stopped on every SAPI "mm-hmm", and caught only a third to half of the short floor-takes "wait" and "hold on". Against the naive VAD rule it traded floor-take recall (32/48 vs 42/48 and 48/48) for 36/48 backchannels talked through, versus 0/48 for the naive rule. In every condition with leaked bot speech at or above -40 dB, the detector fired at the echo before the user spoke (p(floor) 0.90-0.91 on echo-only controls), at -40 dB even at thr 0.9 for one echo-only bot. The model expects echo-cancelled mic audio; this probe sets a rough bound, not the residual of a real echo canceller, and the naive Silero rule had the same echo failure. The naive energy rule survived -30 and -40 dB echo only because those levels sit below its 0.009 RMS gate.

## Part 3: RightNow Duplex v0 controller on both probes (2026-11-30)

Model: `RightNowAI/duplex-v0` revision `559402811c93894cdf7f4ddcebf7f5061bc61daa`, Apache-2.0. It has a 38.7M causal student encoder, distilled from Step-Audio R1.1's 637M audio encoder, and an 89.0M causal controller. Per 80 ms frame, the controller reads two 16 kHz channels: channel 0 is the microphone, channel 1 is the assistant's clean output. It predicts WAIT, START, STOP or BACKCHANNEL. The authors trained it on 76 h of Kokoro-voiced synthetic call-centre dialogue and report START precision/recall of 0.57/0.68. In their own system, they use it only to tell backchannels from interruptions. `rightnow.py` imports their `duplex/` and model modules from the pinned download, after those modules were read. It reuses `endpointing.py`'s replay and scorer and builds the overlap runs exactly as `backchannel.py` does. Offline `forward` over each clip matched frame-by-frame `step` to within 7e-6 in probability.

**Turn end** (channel 1 is silence). A cut happens when P(START) ≥ T at an 80 ms grid point after the energy-silence gate.

| Config | expF: premature /12 | expF: missed boundaries /12 | Continuous: premature /12 | Continuous: missed /12 | Boundary latency ms (expF / cont.) |
| --- | ---: | ---: | ---: | ---: | ---: |
| energy 20 AND START ≥ 0.5 | 1 | 6 | 9 | 6 | 168 / 164 |
| energy 160 AND START ≥ 0.5 | 1 | 6 | 8 | 6 | 168 / 164 |
| energy 360 AND START ≥ 0.5 | 1 | 8 | 6 | 8 | 368 / 324 |

T = 0.3 and T = 0.7 differ by at most one case. Peak P(START) inside the inserted gap reverses between fixtures. On expF, the median is 0.01 after an unfinished fragment and 0.28 after a finished request. On the continuous fixture, it is 1.00 and 0.48. The controller has the opposite prosody dependence from SAVA, and it fails to separate the cases on either fixture. This agrees with the authors' own note that it is not good enough to decide when to start.

**Overlap**. A stop happens at the first frame with P(STOP) ≥ T. The naive energy rule is the same as in Part 2.

| Mic | Policy | Floor-takes caught /48 (within 700 ms) | Median catch ms | Stopped before user spoke | Backchannels talked through /48 | Echo-only false stops /2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| no echo | RightNow STOP ≥ 0.5 | 46 (44) | 160 | 0 | 13 | 0 |
| no echo | naive energy > 200 ms | 42 (42) | 240 | 0 | 0 | 0 |
| echo -40 dB | RightNow STOP ≥ 0.5 | 38 (37) | 80 | 0 | 15 | 0 |
| echo -30 dB | RightNow STOP ≥ 0.5 | 39 (38) | 80 | 0 | 17 | 0 |
| echo -20 dB | RightNow STOP ≥ 0.5 | 21 | 80 | 0 | 26 | 0 |
| echo -20 dB | naive energy / Pipecat 0.7 (Part 2) | 0 / 0 | - | 48 / 48 | 0 | 2 / 2 |

The threshold barely matters: T 0.3–0.7 at persistence 1 changes catches by at most 2. Persistence 2 adds 80 ms and talks through 2–6 more backchannels. With no echo at T 0.5, "mm-hmm" and "okay" stopped the bot 11/12 times each, "right" 6/12 and "yeah" 7/12. Floor-takes were caught 10–12/12. At -20 dB echo, "stop" was caught only 1/12. Peak P(STOP) on echo-only controls was ≤ 0.001.

Reading:
- It is the only detector tested here that never fired on the assistant's own echo. This held at every level, including -20 dB, where Pipecat, Silero and energy all stopped before the user spoke in 48/48 runs. Reading the clean output channel is the likely reason. That matters for laptop calls without ideal echo cancellation.
- It talks through fewer backchannels than Pipecat at 0.7: 13/48 against 36/48 with no echo. Pipecat, however, catches fewer floor-takes: 32/48 against 46/48. Neither result is a winner on SAPI speech, which does not sound like natural backchannels.
- **Cost (corrected 2026-11-30).** An earlier draft reported 125 ms per 80 ms frame. That figure was process CPU time summed over 4 threads, not wall time. `rightnow_speed.py` measured wall time per `step()` (both channels, after warm-up, 30 s of speech). On the i5 with 4 threads it took 40–52 ms median per 80 ms frame, a real-time factor of 0.5–0.66. Four frames per step took 54 ms per 320 ms, a factor of 0.17. On the RTX 3050 in fp32 it took 24 ms per frame (p95 41 ms), with 0.6 GB of peak GPU memory. fp16 was slower, at 31 ms. Both devices run it in real time. On the CPU it occupies about 1.5 cores, alongside the recognizer and synthesis. That shared load is what to test next.

## Limits

- Synthetic SAPI David and Zira speech only, 4 request texts, 8 short user utterances: no human hesitations, fillers, accents, noise, codec or real echo. SAPI "mm-hmm" may not sound like a backchannel; the same two voices are bot and user.
- Part 1 uses 12 opportunities per outcome; one timeline is 8 points. Thresholds were swept on the evaluation set, so there is no held-out split. The lexical rule was authored after seeing the fixture texts.
- Latency is a software replay: the cut is applied at the evaluated grid point plus measured model wall time; audio is not delayed by compute. CPU numbers are process CPU time on one idle laptop with other work paused, not a service load test.
- The backchannel `bot_state` encoding is inferred (see above), and the thresholds follow the model card's 0.7 only for the sweep center. No financial outcome (amounts, missed requests) is measured here. These runs do not promote any model.
- The findings have not had an independent re-check.

## Reproduce

Environment: `uv venv audio/experiments/expM/venv` (Python 3.11.9), then `uv pip install numpy pywin32 faster-whisper==1.2.1 onnxruntime huggingface_hub inworld-sava transformers` (numpy 2.4.6, torch 2.15.0, onnxruntime 1.32.0, faster-whisper 1.2.1, inworld-sava 1.0.0, transformers 5.24.1, pywin32 312). Weights are downloaded into `audio/experiments/expM/hf/` (ignored): `pipecat-ai/smart-turn-v3` `smart-turn-v3.2-cpu.onnx` (sha256 prefix 2bb026316b14a660, revision f766f81d), `pipecat-ai/backchannel-detector` `backchannel-fp32.onnx` (3e5d47740e5f7521, revision 4896f477), `inworld/sava` revision 1beae7c1 (safetensors aa610ee9b5d3, loaded through `sava.load`), faster-whisper `base.en`. The generated audio cache lives in `audio/experiments/expM/`. Timeline audio fingerprint (expF + continuous, 48 timelines) is in `results.json`. The repository HEAD at run time was 8bb45df.

```powershell
$py = "audio/experiments/expM/venv/Scripts/python.exe"
$env:PYTHONUTF8 = "1"
& $py research/voice-duplex/experiments/expM-model-candidates/turn-taking/endpointing.py --threads 1   # about 6 min
& $py research/voice-duplex/experiments/expM-model-candidates/turn-taking/backchannel.py               # about 11 min
& $py research/voice-duplex/experiments/expM-model-candidates/turn-taking/tables.py                    # prints tables
# Part 3: snapshot_download("RightNowAI/duplex-v0", revision="559402811c93894cdf7f4ddcebf7f5061bc61daa",
#   local_dir="audio/experiments/expM/hf/RightNowAI-duplex-v0") with safetensors 0.8.0, then (about 7 min):
& $py research/voice-duplex/experiments/expM-model-candidates/turn-taking/rightnow.py --threads 4
& $py research/voice-duplex/experiments/expM-model-candidates/turn-taking/rightnow_speed.py --threads 4
# GPU: audio/experiments/expM/venv-cuda (torch from the cu130 index, numpy 2.4.6, safetensors 0.8.0), same command
```

Hardware: Intel Core i5-12450HX (12 logical CPUs), Windows 11 Home 10.0.26200, CPU only. No model failed to install or run.
