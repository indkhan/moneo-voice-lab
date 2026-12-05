# Council round 2 — Opus

## Evidence task (B, E): an endpoint verifier on this laptop

**On disk** (`~/moneo-voice-tests/models`, transcribe.cpp 0.4.2, CPU + Vulkan):
- Nemotron 3.5 and Speech-EN streaming.
- Qwen3-ASR 0.6B Q8 and 1.7B Q4_K_M.
- Parakeet, Canary, Granite, Cohere, Moonshine, Whisper, Voxtral; sherpa Qwen3-ASR int8; Rumble-2-Flash.

*Side finding:* the owner's recordings and their transcripts sit in `~/moneo-voice-tests`, outside `audio/`.

**Measurement**
- **Clips:** five number-bearing clips (3.7–4.8 s) from the owner's reading recording (LOG 17 `call2`: u10, u11, u13, u15, u21). u21 is the correction "…make that fifty".
- **Method:** whole-utterance decode after the endpoint, 3 repeats after a warm-up. RTX 3050 via Vulkan, with the GPU and CPU otherwise idle.
- **Evidence level:** software replay, one speaker, n = 5.

| Config | p50 / max | Amounts right /5 |
|---|---:|---:|
| Nemotron 3.5, CPU 4 thr | 570 / 1925 ms | 4 |
| Qwen 0.6B + names, CPU 4 / 2 thr | 1189 / 1680, 1689 / 2276 ms | 4 |
| **Qwen 0.6B + names, GPU** | **260 / 348 ms** | 4 |
| Qwen 0.6B, no hints, GPU | 202 / 233 ms | 4 |
| Qwen 1.7B Q4 + names, GPU | 281 / 322 ms | **5** (merchants right too) |

1. **Qwen 0.6B + names heard u21 as "made that *fifteen*"; Nemotron heard "fifty" correctly.** As an override, the verifier would have spoken a plausible wrong figure on the correction clip.
   - It did fix u15, where Nemotron heard "one year of fifty".
   - They never agreed on a wrong amount (3 agreed, all right; 2 disagreed), so a verifier is safe only as a **disagreement detector that triggers a confirm**.
2. **VRAM binds, not latency.**
   - With the display on WDDM, the desktop alone held 3.0–4.4 GB of the 6.1 GB.
   - Peaks during the GPU runs reached 5.5–5.9 GB.
   - Neon's llama-server alone later brought usage to 5.6 GB.
   - **The free slot is about 1.7–3 GB: one model, not two.** *Unverified:* moving the display to the iGPU may free most of it.

Receipts: `audio/council/opus/` (script, JSON, log, VRAM samples, README with the command). GPU use about 1 min. The 1.7B run's VRAM share is unattributed ("weights copied 0.0 MiB").

## Disagreements

**A. Compromise.**
- The GPU should work during calls, but it holds one model of about 2 GB.
- **Rule:** default-call configurations must fit within 6144 MiB minus the measured desktop p95 minus 300 MiB, with the whole stack live.
- **Candidates for the slot:** the turn-end/routing SLM, the ASR verifier and `head-gpu`. CallBench picks the occupant, against tagger + rules on the CPU as the control.
- **Size cap:** a 4B Q4 does not fit, so the SLM is ≤1.7B unless the iGPU display frees memory.

**B. Reopen, split by role.**
- **Streaming:** Nemotron stays the source of partials for turn-end and barge-in.
- **Endpoint finals** are reopened on ≥60 verified dev clips with four arms: Nemotron alone, + Qwen 0.6B on GPU, + Qwen 1.7B on GPU, and + Redux on CPU (663 ms loaded median, `challengers.md`).
- **Verifier rule:** disagreement on an amount, currency or merchant leads to a confirm, never an override.
- **CPU verifier:** out, at 1.2–1.7 s.

**C. Agree** on Astra's draft: sealed held-out families as the independent unit, every scheduled request counted (misses at 15 s), figures scored as heard on loopback, a human-read subset, and families with 600 ms hesitations (LOG 30) and 15/50 homophone corrections (u21).

**D. Compromise.**
1. Cut-plus-repair first: it removes a wrong heard figure (LOG 28), uses the CPU only and takes about a day.
2. Streaming Phonon/Pocket TTS next, as a latency arm on the same run.
3. Gates for the streaming arm: ≥99% exact digits, ≤5% outliers over 500 ms (LOG 19), and median time-to-figure ≤2.2 s.

**E. Changed my mind, partly.**
- **I concede the moratorium.** No student training until the device capture reports and ≥60 verified clips exist. Distilling an unproven teacher repeats LOG 46. Real hesitation labels need verified clips.
- **Distillation stays as a gated follow-on, and the VRAM result strengthens it.** A resident turn-end judge and the verifier compete for one slot. Moving turn-end to the 4 ms/step CPU student (LOG 47) frees the slot.
- **Now:** zero-shot judges are evaluated only.

**F. Promotion levels.**
- **"Candidate":** synthetic replay only. This includes LOG 47.
- **"Feasible":** one new person passes the frozen device gate.
- **"Promoted":** ≥3 speakers absent from training; ≥60 verified dev clips, ≥30 of them number-bearing, reported per speaker; plus CallBench held-out families with ≥3 human readers × ≥10 calls.
- **Competitor claim:** without a hosted budget there is no "beats Realtime". The claim is 0 wrong/stale heard figures on CallBench, plus FDB-v3 after the license check.

## Answers

**Astra**
1. *Is retraining justified before the double-talk session?* None. Only a device-capture failure justifies more controller training.
2. *Which representation would I replace first?* The task binding: expJ's single worker and the cancelling `cut()` (`call.py:249-258`).
3. *Native frontend that listeners prefer but that gives more wrong cents?* No. Wrong heard figures are a hard gate at zero. Preference only breaks ties among arms that pass it.

**Neon**
1. *Why leave the GPU idle?* I no longer argue for that. It holds one model (see A).
2. *Freeze after E2?* Yes. More barge-in work needs an E2 failure, or floor errors costing more than 500 ms median on CallBench.
3–4. *Retire speculation? Moratorium?* Yes to both (gates in E).
5. *Foreground NLU?* A ≤1.7B proposer plus a deterministic verifier with abstention, against tagger + rules as the control. No fine-tuning before verified data.

## Revised ranked plan

| # | Item | Deciding criterion | Kill criterion |
|---|---|---|---|
| 1 | Device capture with a hash-checked Q3 export | Frozen expQ gate | Fail → `head-gpu` in the slot |
| 2 | Verified references, numbers and corrections first | ≥60 dev clips, ≥3 speakers, second-listener amount agreement ≥95% | None (prerequisite) |
| 3 | GPU slot budget (desktop p95, with and without the iGPU display) | Frozen MiB budget | None (30 min) |
| 4 | CallBench v0 plus the integrated call (expL in expJ, no-cancel `cut`) | Held-out: 0 wrong/stale heard figures, ≥90% exact, fits the slot | No ≤1.7B LM + verifier reaches ≥90% exact with ≤1% wrong proposals → tagger + rules |
| 5 | Turn-end: zero-shot judge vs 360/700 ms vs SAVA on verified pauses | ≤2% premature cuts at ≤500 ms median | Fails to beat 700 ms → 700 ms + "go on" |
| 6 | Endpoint verifier as a confirm trigger (Qwen 0.6B/1.7B on GPU, Redux on CPU) | Fewer wrong amounts plus needless confirms, ≤300 ms p95 added | No reduction, or it loses the slot to #5 |
| 7 | Cut + repair, then streaming TTS | 0 truncated figures heard; median ≤2.2 s | Digit errors >1% or outliers >5% |
| 8 | Floor-student distillation (after #1, #2, #5) | Within 2 pp of the judge, ≤5 ms/step on CPU | >2 pp worse → keep the judge on the GPU |

## Summary

I now treat the RTX 3050 as **one ~2 GB model slot**: desktop WDDM use is 3.0–4.4 GB, and peaks hit 5.5–5.9 GB with only a 0.6B verifier loaded. That makes A an allocation decided on CallBench and caps the SLM at about 1.7B. Qwen3-ASR 0.6B + names is fast enough as a GPU endpoint verifier (260 ms p50) but not on CPU. It heard "fifteen" for "fifty" where Nemotron was right, so I moved from "a verifier improves amounts" to "a verifier is safe only as a confirm trigger". Qwen 1.7B got 5/5. Neon's argument and LOG 46 changed my mind on E: no training before the device capture and ≥60 verified clips. Distillation stays as a gated follow-on.
