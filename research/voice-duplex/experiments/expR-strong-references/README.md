# expR · Strong-Model Reference Pipeline (Council Plan Item 2)

Independent two-referee strong-model reference pipeline for Moneo Voice Lab (W6 / W1).

> **Evidence label:** Every exported reference is explicitly labelled `strong-model`, never `human-verified`. Two strong models can still share an error. Unresolved clips stay in the scheduled denominator.

## Referees (non-candidate families only)

No NVIDIA NeMo (`Nemotron`, `Parakeet`, `Canary`), `Qwen`-based, `Whisper`, `Moonshine`, or `Whistle` model may act as a referee (`referee.py` enforces this denylist and verifies GGUF SHA-256 checksums before decoding).

| Role | Model | Family | HF Repo & Revision | File & SHA-256 | Quant / Params | Licence |
|---|---|---|---|---|---|---|
| Primary A | `cohere-transcribe-03-2026` | Cohere | `handy-computer/cohere-transcribe-03-2026-gguf` @ `7353b6040bdc1be9e5a3823d99d5fe12afe88264` | `cohere-transcribe-03-2026-Q4_K_M.gguf` (`0ea56826...16a1fb`) | Q4_K_M / 2B | Apache-2.0 |
| Primary B | `granite-speech-4.1-2b` | IBM Granite | `handy-computer/granite-speech-4.1-2b-gguf` @ `6c6a92dfc36d2b9eda767ef2fb2320237672c4b6` | `granite-speech-4.1-2b-Q4_K_M.gguf` (`c63e6d7e...11916c`) | Q4_K_M / 2B | Apache-2.0 |
| Fallback C | `voxtral-mini-4b-realtime-2602` | Mistral Voxtral | `handy-computer/voxtral-mini-4b-realtime-2602-gguf` @ `7fd3d424fc558edca2c53808578b0541ef52a81a` | `Voxtral-Mini-4B-Realtime-2602-Q4_K_M.gguf` (`39dc1f65...da4723`) | Q4_K_M / 4B | Apache-2.0 |

- **Runtime & decoder:** `transcribe_cpp 0.4.2` (`ggml` Vulkan backend on RTX 3050 6 GB, 4 CPU threads), `language="en"`, `timestamps="none"`, **strictly unhinted** (`vocabulary=None`, `prompt=None`, `prefix=None`).
- **Known shared training sources:** Both Cohere Transcribe and IBM Granite Speech are open-weights English/multilingual ASR models that may share standard public ASR corpora (e.g. LibriSpeech, CommonVoice, GigaSpeech, VoxPopuli, People's Speech). Their architectures and training pipelines are independent, and neither shares a family with any W1 candidate recognizer.

## Frozen Validation Protocol (run before any natural clip)

1. **Control suite (56 clips, ≥ 40 required):** generated deterministically by `controls.py` into `audio/experiments/expR/controls/`:
   - **26 owner real-speech readings** (`audio/moneo-voice-tests/call2/u00.wav..u25.wav`, ≥ 15 required) paired with their exact true text from `reading-script.md` Part 1 (LOG 16 / LOG 17).
   - **30 synthetic controls** (Windows `System.Speech`, alternating `Microsoft David Desktop` and `Microsoft Zira Desktop`, 16 kHz mono PCM16 + 120 ms silence padding):
     - 6 swapped cents / confusable amounts (`12.05` vs `12.50`, `42.15` vs `42.51`, `52.40` vs `52.04`)
     - 5 wrong entities / stale periods / stale amounts / absent-hint merchants (`Harbor Books`, `utilities`, wrong category/month/figure)
     - 5 cut integers / zero-unit cents, including 1 real PCM-sliced mid-figure cut (`ctrl_cut_04_pcm`)
     - 4 two-figure windows and in-turn amount corrections
     - 5 silence and low-level noise floors (digital zeros, -55 dBFS white noise, -50 dBFS room tone, -45 dBFS 50 Hz hum)
     - 5 absent-hint / multi-currency / negation / cancel / approval / non-finance small-talk controls
2. **Frozen per-referee validation gates:**
   - **≥ 95.0% exact monetary tuples** across all 56 known-answer controls (amount in integer minor units, explicit currency, order, and polarity).
   - **0 spurious monetary amounts** on the 5 silence/noise controls.
   - If either primary referee fails, swap in Fallback C (`voxtral-mini-4b-realtime-2602`) and re-validate before running on natural clips.
3. **Combined planted-error audit gate:**
   - **100% detection** of all 16 planted wrong/stale monetary/entity/period/cut assertions when joined to their pinned expected obligations (`audit_planted_error`).

## Frozen Natural-Clip Acceptance Rule (183 train+dev clips only)

**Sealed test split protection:** `run_corpus.py` reads `audio/manifest.json` and loads ONLY `train` (143 clips) and `dev` (40 clips). A hard assertion excludes all 86 sealed `test` clips before any audio is opened.

For each clip decoded independently and unhinted by Referee A and Referee B (`normalize.py:evaluate_agreement`):
1. Both referees succeed and return non-empty text.
2. **Exact slot agreement** on all extracted fields:
   - `monetary_tuples`: ordered list of `(minor: int, currency: str | None, polarity: "asserted" | "negated")`
   - `bare_numbers`: ordered non-monetary numbers not part of named periods
   - `categories`: ordered canonical finance categories
   - `merchants_accounts`: ordered canonical known merchants/accounts
   - `periods`: ordered canonical time periods
   - `has_correction`, `negated_or_cancelled`, and `approval_scope` (`"approve" | "decline" | "none"`)
3. **Lexical agreement:** symmetric normalized word edit distance `edit_distance(wA, wB) / max(len(wA), len(wB)) <= 0.10` (after deterministic number-word, currency-symbol, and contraction normalization).
4. **Entity-preposition guard:** no mismatch on non-stopword tokens immediately following aligned prepositions (`at`, `from`, `to`, `for`, `in`, `on`), catching unhinted unknown-entity drift (e.g. `at railway` vs `at Treve`) even on long clips.

Clips meeting all four criteria are labelled `"status": "accepted"` (canonical text from Referee A, both referee texts preserved in private exports). All other clips remain `"status": "unresolved"` in `audio/exports/strong-model-{train,dev}.jsonl` so unresolved rows stay in the denominator.

- **Targets:** ≥ 60 / 183 accepted overall; ≥ 30 / 40 dev accepted (reported separately).

## Reproduction Commands

All GPU jobs run one at a time via `research/voice-duplex/gpu-queue/`.

```powershell
# 1. Unit tests (CPU)
& audio\moneo-voice-tests\.venv-asr\Scripts\python.exe -m unittest discover -s research\voice-duplex\experiments\expR-strong-references -v

# 2. Build frozen 56-clip control suite (CPU)
& audio\moneo-voice-tests\.venv-asr\Scripts\python.exe research\voice-duplex\experiments\expR-strong-references\controls.py

# 3. Validate primary referees via GPU queue (writes audio/experiments/expR/validation/ + validation_summary.json)
python -B research/voice-duplex/gpu-queue/enqueue.py audio/experiments/expR/job-validate.json
powershell -File research/voice-duplex/gpu-queue/launch.ps1

# 4. Run validated referees on 183 train+dev clips via GPU queue (writes audio/exports/strong-model-{train,dev}.jsonl + corpus_summary.json)
python -B research/voice-duplex/gpu-queue/enqueue.py audio/experiments/expR/job-corpus.json
powershell -File research/voice-duplex/gpu-queue/launch.ps1
```

## Results (2026-12-06)

Hardware: Windows 11 (`Windows-10-10.0.26200-SP0`), Intel Core i5-12450HX (4 CPU threads), NVIDIA GeForce RTX 3050 6 GB Laptop GPU (driver `581.86`), Python `3.11.9`, `transcribe_cpp 0.4.2` (`ggml` Vulkan1 backend, unhinted, `language="en"`). All private outputs, per-clip receipts, and control WAVs live under `audio/experiments/expR/`.

### 1. Validation on 56 known-answer controls

Controls manifest SHA-256: `123b8ae73fb9f4650919fd723907a873c8c08e104b8ab35497cc361bc344f416` (`26` owner real-speech readings from `call2` + `30` synthetic controls including `5` silence/noise floors and `16` planted-error audit checks; `230.75 s` total audio). Full aggregates in [validation_summary.json](validation_summary.json).

| Referee | Family | Exact monetary tuples (gate ≥ 95%) | Non-merchant slots | Full slots | Silence spurious amounts (gate 0) | Silence non-empty text | Non-silence WER | RTF (Vulkan) | Peak VRAM (MiB) | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`cohere-transcribe-03-2026`** | Cohere | **56/56 (100.0%)** | 56/56 (100.0%) | 53/56 (94.6%) | **0/5** | 3/5 | 5.33% | 0.0489 | 3079 | **PASS** |
| **`voxtral-mini-4b-realtime-2602`** | Mistral Voxtral | **56/56 (100.0%)** | 55/56 (98.2%) | 51/56 (91.1%) | **0/5** | **0/5** | 6.67% | 0.2094 | 4460 | **PASS** |
| `granite-speech-4.1-2b` | IBM Granite | 44/56 (78.6%) | 44/56 (78.6%) | 39/56 (69.6%) | 0/5 | 3/5 | 13.52% | 0.0867 | 3159 | **FAIL** |

- **Why Granite Speech 4.1 2B failed and was replaced by the third family (Voxtral):** Although Granite scored `26/26` exact monetary tuples on the owner's `call2` readings, its LLM-decoder ITN failed on `12/30` synthetic controls — dropping `"euros"` (`"52."`, `"18."`, `"52.40."`) or corrupting figures (`"42,000, 15 cents"`, `"52,040"`, `"52, 0.4 cents"`), and hallucinating Spanish sentences on `-50/-55 dBFS` noise floors.
- **Combined audit (`cohere-transcribe-03-2026` + `voxtral-mini-4b-realtime-2602`):**
  - **Planted wrong/stale monetary assertions detected:** **16/16 (100.0%, PASS)** across swapped cents, wrong entities, stale periods/amounts, and cut integers (including the real PCM-sliced cut `ctrl_cut_04_pcm`).
  - **Accepted non-silence controls under frozen rule:** `43/51 (84.3%)` — `43/43 (100.0%)` exact monetary tuples and `42/43 (97.7%)` exact full slots. The single shared error on an accepted clip was both unhinted models hearing the German merchant `"Rewe"` as `"railway"` on `owner_u10` (while matching `500 EUR` and `groceries` exactly) — illustrating why strong-model agreement is never labelled `human-verified`.

### 2. Strong-model references on 183 train+dev clips (86 sealed test clips untouched)

Corpus manifest SHA-256: `785766c836ca5dde1fa49a3ceaabbb4eb1fcdf14d4442fb8f5093f7ccc7f94d8` (`1076.3 s` total audio; `86` test clips excluded before audio open). Full aggregates in [corpus_summary.json](corpus_summary.json).

| Split | Total clips | Accepted (frozen rule) | Unresolved (kept in denominator) | Exact word match (of accepted) | Accepted w/ money | Accepted w/ correction | Monetary-tuple agreement (all clips) | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Train** | 143 | **108 (75.5%)** | 35 | 100 | 29 | 18 | 142/143 (99.3%) | — |
| **Dev** | 40 | **27 (67.5%)** | 13 | 21 | 11 | 5 | 40/40 (100.0%) | **27/40 vs ≥ 30/40 (missed by 3)** |
| **Overall** | **183** | **135 (73.8%)** | **48** | **121** | **40** | **23** | **182/183 (99.5%)** | **≥ 60/183 PASS** |

- **Referees & runtime on 183 clips:**
  - `cohere-transcribe-03-2026`: `0` failed, `74.8 s` decode (`RTF 0.0695`), peak VRAM `3183 MiB / 6144 MiB`.
  - `voxtral-mini-4b-realtime-2602`: `0` failed, `507.9 s` decode (`RTF 0.4719`, slowed partially during transient queue contention before duplicate process was stopped), peak VRAM `4416 MiB / 6144 MiB`.
- **Why dev missed ≥ 30/40 by 3 clips (honest diagnosis without relaxing the frozen rule):**
  - On the 40 `dev` clips, monetary tuples agree `40/40 (100.0%)`, categories agree `40/40`, and periods agree `40/40`.
  - `11` of the `13` unresolved `dev` clips fail on unhinted proper-noun merchants: `5` trigger `merchant_account_mismatch`, and `6` pass every financial slot and `≤ 10%` WER (`33/40` would pass without the entity-preposition guard) but are rejected solely by `entity_preposition_mismatch` — all `6` are genuine unhinted misrecognitions of the German supermarket name `"Rewe"` (`at rabi/reveille/rebbe/rab/ravine` vs `at rave/reve`) inside 12-to-82-word clips.
  - Keeping the frozen rule preserves reference integrity rather than admitting garbled merchant names. Note for Council Decision 2 (training moratorium): strict whole-clip dev acceptance is `27/40`, 3 clips below `30/40`; either a brief human spot-check of those 6 proper-noun dev clips or an explicit council decision to treat non-merchant/monetary strata separately is required before lifting the controller training moratorium.
- **Private exports (W1-ready, `evidence_level: "strong-model"`, unresolved rows retained):**
  - `audio/exports/strong-model-train.jsonl` (`143` rows, SHA-256 `14622360a9b5d2e8300b9aa6aaf16392a11f68d19d7719bcf7a2054355b1d10b`)
  - `audio/exports/strong-model-dev.jsonl` (`40` rows, SHA-256 `ec1adc181485ce1796532c841594a3ff5af59bd9ecb963ec3176e2911fbaf594`)

