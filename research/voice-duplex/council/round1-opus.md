# Council round 1 — Opus

Checks I ran: read plan.md, WORKSTREAMS, ROADMAP, LOG 25–47, the expJ call code and expQ README. I also queried the private review DB, the exports and the GPU queue (read-only). Anything else is marked *assumption*.

## 1. Where we are

### What is actually established

| Claim | Evidence level | Caveat |
|---|---|---|
| The revision fence prevents stale figures. Barge-in must not cancel tasks (LOG 31). | Synthetic event replay (expL) | Listening events, speech timing and backend are all constructed. This is a design argument, and a good one. |
| Label-first phrasing gives the completed labelled amount in about 4.4 s in loopback. Every phrasing has a ~1.9 s window in which a cut leaves a truncated wrong figure (LOG 27–28). | Timed software replay + digital loopback | SAPI voice only. No acoustic timing. |
| Nemotron 3.5 streaming beats Whisper-prefix in stability and RTF (LOG 33, 36). | Offline replay against **machine-consensus proxy** references | 44 clips. The proxy favours Parakeet. Only 25 clips contain numbers. |
| The 138k student controller runs at ~4 ms/step on 2 CPU threads and passed the loaded replay 40/40 (LOG 47). | Timed software replay. Independently recounted. | See "Overclaimed". |
| The RightNow-style two-channel input ignores dry software echo (LOG 34, 37). | Synthetic probe | On this laptop, Windows capture processing already suppresses echo near the floor (LOG 41). The dry-echo probe therefore tests the wrong thing for this device. |
| Qwen3 4B gives the exact action on 11/11 written supported requests but proposes actions on 6/7 cases that should abstain (LOG 30). | Synthetic text and TTS cases | Post-hoc follow-up on the same cases. |

**Nothing has reached the device-capture or human-evaluation level.** I verified this:
- `audio/reviews.sqlite3` has **0 rows** in `review`.
- `audio/exports/{train,dev}.jsonl` are **0 lines**.
- Every "real speech" number in the LOG is scored against machine transcripts.
- No person has spoken to the system through the laptop's microphone and speaker in a scored trial.

### What is overclaimed

1. **"W7 Done for the controller" (WORKSTREAMS) and "promoted" (LOG 47).**
   - The 40/40 is 8 fixed audio conditions × 5 timing repeats. As evidence of behaviour it is **0 failures in 8**, which has a 95% upper bound of about 37% (Clopper–Pearson).
   - One unseen synthetic voice (SAPI David). Backchannel words were seen in training. The call shape was developed on in LOG 46.
   - The baseline `head-r3` is weak, as the review itself says.
   - The student has no pretrained encoder. It learned from 25 Phonon voices and 46 clips from 2 human contributors. How it generalises to real voices is unknown, not "done".
2. **"Live call" overstates what the call does.**
   - expJ understands speech through **two regexes over a 7-row ledger** (`experiments/expJ-live-call/call.py:36-40`).
   - It has no language model, no backend protocol and no session manager; expL is not wired in.
   - "0 wrong / 0 stale amounts" in LOG 46–47 therefore tests barge-in timing. It does not test financial understanding.
3. **The default turn ending is a configuration we already measured as broken.**
   - The live call's endpoint is 18 × 20 ms = **360 ms of energy silence** (`call.py:16-19`).
   - LOG 30 showed that setting cuts **4/4 unfinished requests** with a 600 ms hesitation.
   - Every recent call replay used clean TTS without hesitations, so it never exercised this.
4. **"Beat OpenAI Realtime" has no measurement path.**
   - The owner decided "no OpenAI credits" on 2026-11-16 (ROADMAP, "Open decisions").
   - W5 has no hosted score, no Gemini Live score and no FDB-v3 run.

### Biggest gaps against the plan goal

- **Effort allocation.** 11 of the last 13 LOG entries (37–47) are barge-in controller work. Barge-in is real, but a caller is hurt more today by:
  - being cut off mid-request (turn end);
  - any request outside two regexes (understanding);
  - the absence of a backend.
- **No integrated call.** Sessions, backend, LM interpretation, recognizer, controller and TTS exist only as separate experiments.
- **No human ground truth.** We cannot claim personalization, real-speaker robustness or a recognizer choice on amounts.
- **No external number.** There is no competitor or public benchmark result.

## 2. What to change

**Keep**
- expL's separate lifecycles and the revision fence.
- Label-first phrasing.
- Nemotron as the streaming incumbent. Also make it the expJ default: `--asr whisper` is still the default (`live_call.py:121`).
- The two-channel controller design.
- The freeze → lock → held-out discipline, including the independent recount before promotion. LOG 47 shows it works.

**Change**
1. **Relabel W7/W2 status as "provisional (synthetic replay)"** until the device capture passes. Freeze all controller training until then; the probes are now selection sets (LOG 45, 46).
2. **Make one integrated call the main object of research**, not the components:
   - expJ audio, Nemotron and the student, plus the expL engine and backend protocol.
   - A local interpreter replaces the regexes, with verified tools on a synthetic ledger.
   - Component metrics then become diagnostics for call-level failures.
3. **Build one scoreboard, CallBench.** It is a scripted call suite with timed interventions:
   - a correction mid-request, during the tool call and during the reply;
   - a backchannel;
   - two concurrent tasks;
   - an out-of-scope request;
   - a write that requires approval.

   Run it with many TTS voices for scale, and with a small human-read subset for truth. Score it with expJ's heard-figure audit. It is also the input to any competitor run. This consolidates plan.md's "Comparing the whole call" (LOG 30) into a deliverable.
4. **Interpretation should be a tagger or LM proposer plus a deterministic verifier with mandatory abstention.** It should not be a bare LM. LOG 30's 16/36 wrong proposals rule out a direct LM. ROADMAP package B, a learned tagger with rules as the checker, is a credible cheaper rival and should be the control.
5. **Make the competitive target an owner decision** (see question 2). Options:
   - a capped hosted budget, *assumption: well under $50 for ~100 synthetic calls*;
   - a free-tier Gemini Live run;
   - reframe the goal as "match Realtime on exactness, beat it on disfluency/turn-taking".

   The last option is defensible from the FDB-v3 numbers in LOG 35.

**Retire or deprioritize**
- Further dry-echo probe tuning (LOG 41 already concedes the point).
- Speculative dispatch, which gave no gain (LOG 31).
- Graph-vs-flat session dependencies, which tied (expN).
- Small-voice ASR challengers below Nemotron (Earlybird, LOG 36), until human references exist.

**Radical option considered: a native duplex model as the foreground.**
- I would not adopt it. Published native systems interrupt or fill 51–74% of disfluent turns on FDB-v3 (LOG 35).
- 7B-class models do not fit 6 GB alongside anything else (*assumption: Moshi at 4-bit is about 4–5 GB*).
- Our measured strength is cheap, exact, fenced control.
- A native model belongs as a **comparator** on CallBench if one fits, never as the incumbent by default.

**A more useful radical step: one small student for all floor decisions.**
- Extend the 138k student into a single "floor" model with STOP, BACKCHANNEL and TURN-END heads, fed a third channel of Nemotron partial-text features.
- Distill it from a local LM's "has the caller finished?" judge, the way expQ distilled `head-r3`.
- This reuses the pipeline that just worked and targets the failure that native models are worst at.

## 3. Proposed plan (next ~2 weeks, ranked)

**1. Device capture of the controller (expQ step 7, already frozen)**
- **Failure addressed:** the caller is ignored or cut off during real double-talk through Windows capture processing.
- **Experiment:** the protocol already frozen in the expQ README: 8 playback-only controls plus 8 paired spoken trials with a new person, student vs `head-gpu`.
- **Criterion:** as frozen there. Zero echo-only or pre-onset stops. Floor recall within 2 pp of head. Backchannel talk-through within 1 event of head. Median catch ≤ head + 80 ms.
- **Cost:** about 1 h of a person's time. CPU, plus GPU for head.
- **Kill:** if the student fails, the live default becomes `head` on the GPU (LOG 43), and the student returns to distillation on public multi-speaker speech.
- **Dependencies:** a participant.

**2. Human-verified references (W6)**
- **Failure addressed:** every recognizer and personalization claim rests on machine proxies.
- **Experiment:** the owner verifies train and dev clips in the existing review tool. Number-bearing clips and the 16 financial-token disagreements (LOG 29) come first. A second listener checks a 20-clip sample.
- **Criterion:** ≥100 verified clips. Second-listener agreement on amount and currency ≥ 95%.
- **Cost:** about 3–4 h of listening. No GPU.
- **Kill:** none; this is a prerequisite. If agreement is below 95%, fix the reference protocol before any scoring.
- **Dependencies:** none.

**3. CallBench v0 and the integrated call**
- **Failure addressed:** any request outside two regexes fails, and multi-task behaviour has never been heard.
- **Experiment:**
  - Wire the expL engine into expJ.
  - Backend: a local proposer plus verifier on a synthetic ledger, with the tagger + rules as the control.
  - 30 scenario families, 6 TTS voices. Split families 20 dev / 10 held-out, frozen before any run.
- **Criterion (held-out families):**
  - 0 wrong or stale figures heard;
  - ≥ 90% exact completed requests;
  - misses reported separately;
  - p95 time to the complete labelled figure ≤ 1.5 × the regex call on the shared scenarios;
  - peak GPU memory ≤ 5 GB with the whole stack live;
  - no frame deadline missed.
- **Cost:** about 1 week of engineering. GPU is used at run time only, roughly 1 h of replays.
- **Kill:** if no local model ≤ 4B with verifier reaches ≥ 90% exact with ≤ 1% wrong proposals, the tagger + rules becomes the foreground and the LM moves behind the backend interface.
- **Dependencies:** none for the synthetic version. Item 2 for the human-read subset.

**4. Semantic turn end**
- **Failure addressed:** the caller is cut off mid-request at 360 ms, or waits through fixed long timeouts.
- **Experiment:** on the LOG 30 and LOG 32 fixtures plus the hesitations in human dev clips, compare:
  - energy at 360 ms and 700 ms;
  - SAVA;
  - a local 0.6–1.7B LM yes/no judge on Nemotron partials;
  - energy + judge.
- **Criterion:** premature cuts ≤ 2% at median endpoint ≤ 500 ms on human dev. The method must beat the 700 ms timeout on both premature cuts and latency.
- **Cost:** about 1.5 GB GPU for the judge (*assumption*). Under 100 ms per partial is required. A couple of hours of runs.
- **Kill:** if the judge cannot beat a fixed 700 ms on human dev at a matched premature-cut rate, ship 700 ms plus a "go on" backchannel.
- **Dependencies:** item 2 for human dev.
- **Follow-on:** if the judge wins, distill it into the floor student (section 2).

**5. Competitor decision and run (W5)**
- **Failure addressed:** we cannot say whether we beat anything.
- **Experiment:** CallBench synthetic audio through the existing Realtime adapter. Also Gemini Live, if free.
- **Criterion:** a report, not a gate. Same scorer, same denominators.
- **Cost:** the owner's money. No GPU.
- **Kill:** if there is no budget, drop "outperform Realtime" from the plan headline. Use FDB-v3 instead, after its license check.
- **Dependencies:** item 3, and an owner decision.

**6. Number-span-aware cutting and spoken correction (W4)**
- **Failure addressed:** the caller hears a truncated wrong figure, "…52 euros" (LOG 28).
- **Experiment:** on CallBench, interrupt inside amounts and compare three arms: plain cut, finish the figure span (≤ 600 ms), and cut plus a spoken correction.
- **Criterion:** zero truncated figures heard. Added stop latency ≤ 300 ms at p95 on genuine floor-takes.
- **Cost:** CPU only.
- **Kill:** if finishing the span annoys listeners in a small human preference test (≥ 6 listeners), keep the cut plus correction.
- **Dependencies:** item 3.

**7. Recognizer verification on verified amounts (W1)**
- **Experiment:** Nemotron alone vs Nemotron plus a Redux endpoint verifier, on verified dev clips.
- **Criterion:** fewer wrong amounts, with no added entities, at endpoint delay ≤ 150 ms.
- **Cost:** CPU.
- **Kill:** if the verifier adds latency without reducing wrong amounts.
- **Dependencies:** item 2.

**8. Two more speakers**
- **Need:** ROADMAP A's target of 5 speakers and 150 requests. This is the only way to report anything per speaker.
- **Cost:** recruitment.

## 4. Questions for the other members

1. Was the controller sprint (LOG 37–47) proportionate, given that the call still uses a 360 ms energy endpoint and regex understanding? Would you freeze W2/W7 until the device capture?
2. Without OpenAI credits, what is our competitive claim? Is "match on exactness, beat on disfluency" honest, or do we need a hosted run before any claim?
3. Does anyone argue for a native duplex model in the foreground on 6 GB? Which weights, at what measured memory, and what evidence does it give against FDB-v3's 51–74% interruption rates?
4. Should the foreground interpreter be an LM with a verifier, or a tagger with rules? LOG 30 suggests that a bare LM proposes wrongly far too often. What is your control?
5. What is the minimum human evidence (speakers, requests) before any change is "promoted"? Do synthetic-only promotions like LOG 47 count?

