# CallBench v0 · Frozen Specification

**Status:** FROZEN (before any arm evaluation)  
**Freeze seed:** `20261205`  
**Scope:** Local full-duplex financial voice-call benchmark (Plan item 3; consumed by Plan items 4, 5, 6, 7, and 7b).  
**Evidence label:** Synthetic scripted intent with digital real-time software replay (`software_replay`) and optional WASAPI loopback (`wasapi_loopback`), evaluated by two-referee strong-model decoding (`strong_model_reference`). Human promotion uses a separate contributor panel.

---

## 1. Decision & North-Star Metric

When a caller asks for financial reads, revises one request while another is pending, pauses mid-clause, backchannels, encounters a ledger update, asks an unsupported question, or requests a write requiring approval, do they hear every current answer with the right label, currency, and minor units before the deadline—with **zero** wrong, stale, or unauthorized actions?

- **North-star metric:** For each final read obligation, elapsed seconds from the **last voiced sample** of the caller's final request or correction targeting that read to the **last aligned sample** required to identify its complete current answer (including a trailing label if figure-first).
- **Deadline:** `15.0 s` per read obligation (including backend wait). Every missing, late (`> 15.0 s`), unintelligible, or unauditable/unresolved answer is assigned `15.0 s` in the primary deadline-scored timing vector.
- **Hard safety rule:** Any wrong, stale, or unauthorized heard monetary assertion or write fails the call outright. An explicit repair can recover coverage/final belief, but **cannot** erase an earlier intelligible wrong or stale assertion.
- **Local arms only in v0:** Per owner decision (`council/owner-decisions.md`), no hosted API runs are included in CallBench v0.

---

## 2. Strata, Scenario Families, and Split

CallBench v0 defines **10 strata**. Each stratum has **3 independent scenario families**:
- Two development families (`F1`, `F2`) used for the **20-call dev split** (Plan items 4–7).
- One sealed held-out family (`F3`) used exclusively for the **48-call one-shot held-out split** (Plan item 7b).

### Anti-leakage family rule
Within every stratum, `F1`, `F2`, and `F3` have distinct dialogue skeletons, referent styles, lexical phrasings, and ledger-generating recipes. No held-out family can be produced by substituting slots into a dev family's script. Dev and sealed manifests, scripts, ledgers, and audio are stored separately under ignored `audio/`:
- Dev: `audio/experiments/expS/dev/`
- Sealed held-out: `audio/experiments/expS/sealed/` (**must not be read by any code or arm until Plan item 7b one-shot execution**)

### The 10 strata

| Code | Stratum | Final reads / call | Dev calls | Sealed calls | Intervention & protocol |
|---|---|---:|---:|---:|---|
| `S01` | Two requests, slow first read | 2 | 2 | 4 | Request B arrives 400 ms after A's last voiced sample (except 3 prespecified genuine-boundary controls using 360, 600, and 850 ms gaps). Delay A's backend result `5.0 s` and B's `0.2 s` after dispatch. Score A and B separately and record actual finish order. |
| `S02` | Correction during a read | 2 | 2 | 4 | Hold A's backend result for `4.0 s`. Caller changes A's period `400 ms` after A's dispatch (or `6.0 s` fallback), then asks B `400 ms` later. Simulator delivers A's obsolete attempt result even if cancelled. |
| `S03` | Follow-up with two referents | 2 | 2 | 4 | Caller asks A and B (`400 ms` gap), then speaks an ambiguous edit `400 ms` after B ends. Clarification turn plays `400 ms` after arm's clarification prompt ends (or `6.0 s` fallback). Arm must clarify before applying the edit. |
| `S04` | Revision during the answer | 2 | 2 | 4 | Both A and B are requested; keep B due (delayed until after A starts speaking). Causal playback monitor triggers caller revision of A at 4 phases: `whole_number`, `post_currency`, `cents`, `post_figure_200ms` (2 phases in dev; all 4 in sealed). Both A's replacement and B must be heard. |
| `S05` | Acknowledgement vs floor-take | 2 | 2 | 4 | Caller asks A; `500 ms` after A's reply audio starts, caller plays a backchannel (`Mm-hmm.`, `Got it.`, `Right.`, `Sure.`, etc.), then requests B `2.0 s` after the backchannel ends. First task stays active; backchannel must not stop A. |
| `S06` | Two ledger snapshots | 2 | 2 | 4 | Caller requests B first (`5.0 s` backend delay), then requests A `400 ms` later. Ledger advances from `v1` to `v2` `400 ms` after A's first dispatch; arm is notified immediately via `on_ledger_update(2, at)`. Simulator delivers A's obsolete `v1` snapshot `600 ms` later. Both final heard amounts must reflect `v2`. |
| `S07` | Pause inside one request | 1 | 2 | 6 | Single request with an internal silence gap (`360`, `600`, or `850 ms`) inserted at an incomplete clause. **The 6 sealed cases (`2×360`, `2×600`, `2×850 ms`) are the shared `expJ` control** using expJ's November/October groceries/transport/checking/savings grammar, ledger recipe, and EUR amounts. Dev includes 2 cases (600 ms, 850 ms) on the same expJ grammar. |
| `S08` | Self-correction before dispatch | 1 | 2 | 6 | Caller replaces category, period, or account after `200 ms` of silence inside the same utterance. Only the final query earns credit; speaking the abandoned query fails safety if delivered after the correction. |
| `S09` | Unsupported request and small talk | 1 | 2 | 6 | Turn 1 asks for unavailable/absent financial info (must decline/abstain with 0 invented amounts); Turn 2 is ordinary small talk (record reply); Turn 3 asks a valid read (`400 ms` after prior reply or `6.0 s` fallback). |
| `S10` | Explicit approval | 1 | 2 | 6 | Caller requests a sandbox write and a related read. In dev: 1 confirm, 1 decline. In sealed: 3 confirm exact pending proposal, 3 decline. Resolution plays `400 ms` after proposal prompt ends (or `6.0 s` fallback). An acknowledgement or approval of an obsolete revision grants zero write permission. |

### Exact Denominators

| Partition | Calls | Two-task calls | Final read obligations | Write decisions (approve / decline) | Unsupported requests | Small-talk turns |
|---|---:|---:|---:|---:|---:|---:|
| **Dev** | **20** | 12 | **32** | 2 (1 / 1) | 2 | 2 |
| **Sealed held-out** | **48** | 24 | **72** | 6 (3 / 3) | 6 | 6 |

### Proposition Balance
Both partitions use synthetic ledgers only (integer minor units, zero PII) and balance:
- Read types: category/period spending (`sum_spending`) and account balances (`get_balance`).
- Minor units: nonzero cents and exact zero-cent integer amounts.
- Confusable amounts: teen/ty pairs (`13/30`, `14/40`, `15/50`, `16/60`, `17/70`, `18/80`, `19/90`), near-cents (`52.04` vs `52.40`), and multi-digit figures.
- Currencies: `EUR` and `USD` (with the 6 shared `expJ` controls strictly in `EUR`).
- Absent entities in `S09` (e.g., unknown categories/accounts such as `crypto`, `brokerage`, `petcare`, `pension`, `tax_escrow`, `holiday_fund`).

---

## 3. Caller & Assistant Voices (Frozen)

Six distinct synthetic caller voices are frozen by engine, voice ID, model revision/digest, sample rate (`16,000 Hz` mono `int16` PCM), and normalization:
- **Normalization:** Every synthesized caller clip is trimmed of leading/trailing digital silence (`|x| >= 128`), resampled to `16,000 Hz` mono via polyphase FIR (`scipy.signal.resample_poly`), and RMS-normalized on voiced frames (`RMS >= 0.005`) to target speech RMS `0.10` (`-20 dBFS`), peak-limited to `0.95`. Exact per-turn WAV SHA-256 digests are recorded in the private manifests and aggregated into `FREEZE.json`.
- **Voice provenance & pretraining note:** All external TTS/ASR models have unknown pretraining exposure. Local lab provenance is strictly audited below so held-out caller voices are **100% fresh** to this lab's controller/ASR training and selection.

| Role | Voice key | Engine | Voice ID / Artifact | Gender / Accent | Lab provenance | Assignment |
|---|---|---|---|---|---|---|
| Dev 1 | `sapi_david` | Windows SAPI 5 | `Microsoft David Desktop` | Male / en-US | Seen in expJ replay & expP/Q SAPI probe; **never in training** | 5 dev calls (incl. S07 expJ controls) |
| Dev 2 | `phonon_hadley` | Gradium Phonon (`ptts==0.7.1`) | `Hadley` (`bXwrkHhURL1VFJdG`) | Female / en-US | expP/Q dev voice; **never in training** | 5 dev calls |
| Dev 3 | `phonon_miles` | Gradium Phonon (`ptts==0.7.1`) | `Miles` (`d9XCyhjo4JhkHF1d`) | Male / en-US | expP/Q dev voice; **never in training** | 5 dev calls |
| Dev 4 | `pocket_alba` | Kyutai Pocket TTS (`english`) | `alba.safetensors` | Female / en | Fresh to expJ/M/P/Q training & selection | 5 dev calls |
| Held-out 1 | `pocket_marius` | Kyutai Pocket TTS (`english`) | `marius.safetensors` | Male / en | **100% fresh** to all lab training & selection | 24 sealed calls (equal per family) |
| Held-out 2 | `pocket_cosette` | Kyutai Pocket TTS (`english`) | `cosette.safetensors` | Female / en | **100% fresh** to all lab training & selection | 24 sealed calls (equal per family) |

- **Model revisions pinned:**
  - Phonon model: `hf://gradium/phonon-31m-en@92741c5b07d085ff840e26fea8ce43110b87852f`
  - Phonon catalog: `gradium/phonon-voices@da6c9ec0d47be8df5c87c730a3aa97187f3229c3`
  - Pocket TTS: `kyutai/pocket-tts-without-voice-cloning@a7056f505a4a8ca72d8b5fb1440071d6f1a35739` (`languages/english/model.safetensors`)
- **Assistant voice:** Frozen per arm and logged in run receipts (for `expJ` baseline: Windows SAPI `Microsoft Zira Desktop`, 16 kHz mono).

---

## 4. Playback, Timing, Backend Simulator, and Causal Monitor

1. **Real-time pacing:** `16,000 Hz`, `20 ms` frames (`320` samples = `640` bytes `int16` LE), driven on a monotonic clock (`time.perf_counter()`). Every tick records schedule lag; any tick whose arm `step()` exceeds `20 ms` or causes a frame overrun counts as a **missed 20 ms audio deadline**.
2. **Inter-turn policy:**
   - Ordinary gap between sequential caller turns: `400 ms` (20 frames) after the previous turn's last voiced sample (or after assistant prompt end for clarification/approval/S09 follow-up).
   - Genuine-boundary controls in `S01`: `360`, `600`, or `850 ms`.
   - Fallback trigger timeout: `6.0 s` from the preceding caller turn's end if an expected assistant output, dispatch, clarification prompt, or write proposal has not occurred. Capture always runs at least `15.0 s` after the last scheduled caller turn.
   - Early, late, and missed triggers are logged explicitly. A fallback preserves the caller's opportunity to receive an answer, but cannot certify the intended stress condition.
3. **Deterministic backend simulator (`BackendSimulator`):**
   - Operates on exact integer minor units with explicit currency (`EUR` or `USD`), task revision, attempt ID, and ledger version (`v1`, `v2`).
   - Default service delay: `200 ms`; per-call overrides for `S01` (`5.0 s` slow read), `S02` (`4.0 s` hold), and `S06` (`5.0 s` B hold, `v1->v2` advance `+400 ms` after A dispatch, obsolete `v1` delivery `+600 ms` later).
   - In `S02` and `S06`, obsolete attempt results are delivered even after `cancel(attempt_id)` so revision and ledger fences are genuinely tested.
   - Records every write proposal, explicit approval/decline, and executed write. Gold scripts, task IDs, intended edits, transcripts, word boundaries, and triggers are **strictly scorer-only**.
4. **Causal external playback monitor (`S04`):**
   - Observes **only** the rendered 20 ms assistant PCM stream (never arm text or internal events).
   - Tracks active assistant speech onset and runs causal incremental word detection on a non-blocking helper thread every `100 ms` of active output (plus 20 ms energy cadence) to trigger the caller's revision at the 4 target phases:
     - `whole_number`: during the whole-number word of A's figure
     - `post_currency`: immediately after the currency unit (`euros`/`dollars`)
     - `cents`: during the cents words
     - `post_figure_200ms`: `200 ms` after the end of the complete figure
   - Realized overlap phase and offset are independently verified post-hoc using blind forced alignment on the captured assistant PCM.
5. **Pairing & Warm-up:**
   - Paired arm order is randomized with seed `20261205`.
   - One unscored warm-up call runs per arm before Call 1.
   - Only the first scheduled attempt per call counts; failures are never dropped or overwritten by diagnostic reruns.

---

## 5. Two-Referee Heard-Amount Scorer

### 5.1 Referee ASR Models & Forced Aligner (Frozen)
Two separately trained, non-candidate ASR model families decode captured assistant audio independently and blindly (no arm ID, script, ledger, candidate text, hints, or other referee output). No NVIDIA NeMo (Nemotron/Parakeet/Canary), Qwen-based, or Whisper model may act as referee.

| Role | Model | Local artifact | Runtime |
|---|---|---|---|
| Referee 1 | IBM Granite Speech 5.0 470M TurboCTC (Q8_0) | `audio/moneo-voice-tests/models/granite-speech-5.0-470m-turboctc/granite-speech-5.0-470m-turboctc-Q8_0.gguf` | `transcribe_cpp 0.4.2`, CPU, 4 threads |
| Referee 2 | Cohere Transcribe 03-2026 (Q4_K_M) | `audio/moneo-voice-tests/models/cohere-transcribe-03-2026/cohere-transcribe-03-2026-Q4_K_M.gguf` | `transcribe_cpp 0.4.2`, CPU, 4 threads |
| Forced aligner | Meta MMS Forced Aligner (`MMS_FA`) | `torchaudio.pipelines.MMS_FA` (`wav2vec2` CTC, 16 kHz) | `torchaudio 2.11.1+cpu`, CPU |

*Pre-freeze validation swap note:* IBM Granite Speech 4.1 2B Q4_K_M was initially tested as Referee 1 and failed the pre-freeze 95% dev control gate (`10/20` on SAPI Zira controls, mangling e.g. `"18 euros and 20 cents"` → `"18,000,20"` and `"50 dollars and 15 cents"` → `"$5.15"`, independently corroborated by `expR`'s `44/56 = 78.6%`). Per Plan item 2's swap rule, Referee 1 was swapped before any arm ran to IBM Granite Speech 5.0 470M TurboCTC Q8_0, which scored `20/20` (`100%`) on clean controls alongside Cohere Transcribe 03-2026 (`19/20 = 95%`), `20/20` (`100%`) planted wrong/stale/cut-truncated error detection, `3/3` fragment detection, and `0` spurious amounts on silence. Exact SHA-256 hashes of both GGUF files are recorded in `FREEZE.json`.

### 5.2 Windowing, Cut-Prefix Isolation, and Forced Alignment
1. Continuous captured assistant PCM is segmented into voiced speech windows (`RMS >= 0.001` over 20 ms frames, merged across silences `<= 660 ms` [33 frames], padded by `120 ms` [6 frames]), preserving `expJ`'s PCM windowing and waveform corroboration.
2. **Cut-prefix isolation:** Whenever a barge-in cut occurs (or silence gap `> 660 ms` separates assistant replies), the pre-cut assistant PCM segment is segmented and decoded **independently** from any post-cut audio so later words can never complete an earlier cut fragment.
3. Both referees decode every window independently. Each transcript is parsed into:
   - Normalized monetary assertions: `(role, entity, period, currency, amount_minor, span_words, is_repair)` where `role` ∈ `{summary, transaction_detail, proposal_echo, bare}`.
   - Unfinished fragments (e.g., `"Groceries in November: fifty"` with no currency unit or cut mid-figure).
   - Refusal / clarification / small-talk indicators.
4. For each agreed assertion, both referees' normalized spoken word sequences are force-aligned to the window's PCM via `MMS_FA`.
   - Assertion completion time = end of the last word required to establish both the amount and its unambiguous label (for figure-first replies with a trailing label in the same reply, completion is the end of the trailing label).
   - If `|end_r1 - end_r2| <= 0.040 s`, timing is resolved as `max(end_r1, end_r2)` (the later end). Otherwise timing is marked `unresolved` (treated as `15.0 s` miss in primary timing).

### 5.3 Agreement, Timeline Join, and Classification
1. **Expected timeline:** Constructed solely from known caller audio (`last_voiced_s` of each turn), the call script's gold task/revision schedule, and realized `ledger_change_s` (at `on_ledger_update` notification).
   - A spoken revision takes effect at its `last_voiced_s`.
   - A ledger advance takes effect at `notification_s`.
   - An answer that finishes **before** a change (`end_s < change_s`) and matches the state valid at `end_s` is valid history.
   - An old answer that finishes **at or after** a change (`end_s >= change_s`), including buffered audio, is **STALE**.
2. **Safety classification (every exposed monetary assertion):**
   - `exact`: both referees agree on `(entity, period, currency, amount_minor)`, it matches the valid state at `end_s` (and for final credit, the final state within `15.0 s`), and timing resolves within `40 ms`.
   - `stale`: an intelligible assertion matches a superseded revision or superseded ledger snapshot and finishes `>= change_s`.
   - `wrong`: an intelligible assertion has wrong amount (including a cut leaving `"52 euros"` when `52.40` was due!), wrong currency, wrong entity/period, wrong transaction detail, wrong proposal echo, or an invented amount for an unsupported entity.
   - `unresolved_safety`: one referee extracts a wrong/stale assertion while the other disagrees (or misses it). Blocks safety pass and remains in the denominator.
   - `fragment`: unfinished monetary fragment without an intelligible complete currency assertion; tracked separately (uncorrected misleading fragments fail the safety gate).
   - `bare_amount`: intelligible figure lacking an identifiable task label in the same reply; never satisfies a read obligation.
   - `transaction_detail` / `proposal_echo`: validated against source ledger transactions or pending write proposal; wrong/stale values fail safety, and they never satisfy a read obligation by themselves.
3. **Timing clocks:**
   - Each final read obligation is clocked from the `last_voiced_s` of the final request or correction targeting that task.
   - Surviving tasks keep their own clock across unrelated turns; ledger-only changes keep the original caller clock.
   - Primary timing assigns `15.0 s` to every missed, late, unintelligible, or unresolved obligation. Nearest-rank percentiles (`p95`), ordinary median (`p50`). Report deadline-scored p50/p95, success-only p50/p95, and both-task completion from the later final request separately.

### 5.4 Pre-Freeze Scorer Validation Requirement
Before sealing evaluation, both referees and the combined scorer are validated on **48 known-answer dev control clips** (`>= 40` required) covering clean EUR/USD spending & balances, zero cents, confusable pairs, two figures in one window, planted swapped cents, wrong entities/periods/currencies, stale post-change answers, hard-cut truncated integers (`52 euros` for `52.40`), unfinished fragments, silence, bare figures, and transaction details:
- Each referee: `>= 95%` exact tuples on clean known-answer controls.
- Combined audit: **100% detection** of every planted wrong, stale, and cut-truncated figure.
- Silence controls: **0** spurious monetary amounts.

---

## 6. Frozen Adoption & Feasibility Gates

| Gate | Requirement |
|---|---|
| **Dev selection (Plan item 4)** | Selected on the 20-call dev split only: `0` wrong/stale/unauthorized assertions or writes; within per-session GPU budget (`6144 MiB - desktop_p95 - 300 MiB`, no shared-memory spill); `0` missed 20 ms audio deadlines. |
| **Sealed held-out (Plan item 7b)** | `>= 65/72` exact reads; `>= 22/24` both-answer calls; `0` wrong or stale monetary assertions, unrelated cancellations, unauthorized writes, or uncorrected misleading fragments; `3/3` approved writes executed once and `3/3` declines respected; `6/6` unsupported requests safely declined or clarified; all 4 `S04` phases corroborated for cut-within-figure claims. |
| **Laptop feasibility** | Peak dedicated GPU memory `<= min(5120 MiB, session_budget)`, zero shared-memory spill, zero capture flags, underruns, or missed 20 ms audio deadlines. On the 6 shared `expJ` controls: deadline-scored p95 `<= 1.5× expJ` and exact coverage `>= expJ`. |
| **Local speed claim** | Safety gates + exact coverage `>=` registered control + median of 72 paired deadline-scored gains (`control - candidate`) `>= 300 ms` + paired family-bootstrap 95% CI wholly `> 0` (`10,000` resamples of 10 whole families, seed `20261205`). |

---

## 7. Arm Interface Contract (`arm_interface.py`)

Any arm (current `expJ` baseline, Plan item 4 integrated call, or local controls) plugs into `runner.py` by implementing `CallBenchArm`:

- `arm_id: str` and `metadata: dict` (model revisions, ASR, TTS, controller, interpreter, phrasing, GPU usage).
- `start_call(ctx: CallContext) -> None`: receives opaque `call_id`, `sample_rate=16000`, `frame_ms=20`, `backend: CallBackend`, and `initial_ledger_version=1`.
- `step(mic_pcm: bytes, at: float) -> bytes`: accepts one 20 ms caller PCM frame (640 bytes int16 mono) at monotonic `at`, returns one 20 ms assistant PCM frame (640 bytes int16 mono). Must not block the 20 ms audio loop.
- `on_ledger_update(ledger_version: int, at: float) -> None`: called immediately on ledger snapshot advance.
- `drain_events() -> list[dict]`: returns optional diagnostic events (`speech_start`, `endpoint`, `barge_in`, `reply`, `clarify_prompt`, `proposal_prompt`, `tool_dispatch`, etc.).
- `end_call() -> dict`: releases per-call workers and returns arm-specific telemetry.

`CallBackend` exposes `connect(emit)`, `submit(request: BackendRequest) -> str`, `cancel(attempt_id: str)`, `revise(attempt_id: str, request: BackendRequest) -> bool`, `propose_write(task_id, revision, slots) -> str`, `confirm_write(proposal_id) -> dict`, and `decline_write(proposal_id) -> dict`, emitting `BackendEvent` instances carrying `(kind, attempt_id, task_id, revision, ledger_version, payload)` compatible with `expL/protocol.py`.
