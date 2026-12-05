# Council Round 3 — Neon

**Verdict: OBJECT** (four blocking fixes required).

## Blocking objections

### 1. Impossible `≥ 60 dev clips` gate (Decision 2, Item 2)
`paired-asr.md:7` freezes **143 train + 40 dev** clips (86 test sealed); `≥ 60 dev clips` is impossible and risks breaking splits or unsealing test clips.
- **Decision 2:** `2. **Training moratorium** on the controller until device capture reports and ≥ 60/183 train+dev clips (≥ 30/40 dev; 86 test sealed) have accepted references. W7 becomes "provisional (synthetic replay)" in WORKSTREAMS.`
- **Item 2 criterion:** `each referee ≥ 95% exact tuples on ≥ 40 controls; 0 spurious amounts on silence; ≥ 60/183 train+dev accepted (≥ 30/40 dev separate; 86 test sealed)`

### 2. `Canary` contaminates the referee pool (Item 2)
`~/moneo-voice-tests/models` holds `canary-1b-v2` (NVIDIA FastConformer/NeMo, shared with Nemotron/Parakeet) and `canary-qwen-2.5b` (+ Qwen decoder, shared with Qwen3-ASR), violating `owner-decisions.md` #3 and biasing Item 7.
- **Item 2 description:** `**Strong-model reference pipeline** (two families from Cohere 2B / Voxtral 4B / Granite 4.1 2B / Whisper large-v3-turbo; exclude NVIDIA FastConformer/NeMo — Nemotron, Parakeet, Canary — and Qwen families; keep Whisper out of W1 if large-v3 is used)`

### 3. Item 4 unseals CallBench v0 held-out before Items 5–7 run
Item 4 gates on **48-call/72-read held-out** counts (`callbench-v0-draft.md:22,56`) before Item 5 (cut repair) and Item 6 (turn-end) fix known bugs and before Decision 4 settles the GPU slot, violating `callbench-v0-draft.md:61`'s one-shot rule.
- **Item 4 criterion:** `20-call dev + proposer bar (≥ 90% exact, ≤ 1% wrong proposals, 0 wrong/stale/unauthorized, ≤ 5 GiB, 0 missed deadlines); keep 48-call/72-read held-out sealed until Items 4–7 freeze the stack`
- **Add Item 7b:** `| 7b | **One-shot sealed CallBench v0 held-out** (frozen stack, single GPU slot) | ≥ 65/72 exact reads, ≥ 22/24 both-answer, 0 wrong/stale/unauthorized, ≤ 5 GiB, 0 missed deadlines | Fail → dev diagnosis; fresh families to re-seal | ½ day |`

### 4. Item 7 omits a needless-confirm guard and auto-kills both challengers
Disagreement triggers confirmation (Line 21), so omitting needless-confirm/coverage lets a noisy verifier pass by confirming valid reads. Opus measured `Qwen3-ASR 1.7B` at **281/322 ms** idle GPU and `Redux` at **663 ms** CPU (`round2-opus.md:23,46`), so a serial `≤ 250 ms p95` gate kills both.
- **Item 7 criterion:** `fewer wrong financial slots, 0 invented entities, no net rise in (wrong slots + needless confirms), ≥ equal coverage, ≤ 250 ms p95 added past Nemotron's final (parallel from endpoint; score Redux CPU separately as no-GPU fallback)`

## Non-blocking suggestions
1. **Receipts (Lines 19–20):** Clarify 1.7B took **43–112 ms** (4B: 168–216 ms) and Opus saw desktop WDDM up to **4.4 GB** (`desktop_vram_samples.txt:8`); measure desktop p95/iGPU offload first.
2. **Scope (Decisions 4–5):** Item 6's GPU judge shares 1.7B weights or contests Decision 4's slot; limit Decision 5's oracle-text reopen rule to speculation and subtotal reuse.
3. **Harness/scoring (Items 1, 5):** Fix `device.py:93` (`lock["export"]`) and check `head-r3` vs run-1 `head` (`device.py:87`); in Item 5, report initial truncated exposure alongside final repaired belief (`callbench-v0-draft.md:42`).
