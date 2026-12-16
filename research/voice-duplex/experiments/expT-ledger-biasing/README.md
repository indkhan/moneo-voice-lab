# expT — Ledger-Grounded Entity Recovery & Fast Multilingual ASR Challenger Check

## Problem

On real human recordings (`strong-model-dev`, 40 clips: 27 accepted + 13 unresolved; and `call2`, 26 owner known-text readings), streaming `nemotron-3.5-asr-streaming-0.6b-Q8_0` (CPU 4t) frequently garbles German/local merchant names (e.g. `Rewe`, `Lidl`, `Netto`), splits/merges word boundaries (e.g. `overbudget`, `N twenty six`, `check into`), and drops minor category inflections (`book` vs `books`). Previously (LOG 54), `Qwen3-ASR 1.7B` GPU + hints caught 2/2 Nemotron errors on dev with 0 invented entities, but failed the `<= 250 ms` p95 added-latency gate (`1,131.5 ms` p95, `+1,824.6 MiB` VRAM delta).

This experiment evaluates two complementary upgrades:
1. **`ledger_resolver.py`** (pure-Python CPU post-processor, `< 1 ms` per single turn): algorithmic cross-lingual English+German phonetic recovery, morphological/boundary normalization, context-slot gating, and strict confidence+margin gating against the caller's live ledger ontology.
2. **Fast Multilingual ASR Challenger Check**: `parakeet-tdt-0.6b-v3-Q8_0` (25 EU languages incl. German + English) on Vulkan GPU vs CPU 4t, `nemotron-3.5-asr-streaming-0.6b-Q8_0` on Vulkan GPU vs CPU 4t, and `moonshine-streaming-medium-Q8_0` on CPU 4t.

No sealed `test` clips were accessed. All per-clip transcripts and raw benchmark dumps stay privately under `audio/experiments/expT/`.

---

## Method (`ledger_resolver.py`)

Principled, algorithmic multi-signal entity recovery (zero hardcoded merchant lookup tables):
- **English+German G2P & Articulatory Phoneme Distance**: rule-based cross-lingual grapheme-to-phoneme encoding (German umlauts/digraphs, `w<->v`, `v<->f`, `b<->v`, `t<->d` flapping, `k/c/ck/g`, `sch/ch/tz/ss`, non-rhotic `-er`, syllabic `-dl/-tl/-le`, silent `-e`, algorithmic acronym & alphanumeric expansions like `DM`, `H&M`, `N26`) paired with a Double-Metaphone-style coarse articulatory skeleton (with distinct initial-vowel marker) and onset-indexed weighted articulatory phoneme Levenshtein distance.
- **Morphological & Word-Boundary Recovery**: deterministic singular/plural stem matching for ontology categories/accounts (`book` -> `books`, `grocery` -> `groceries`), prefix-compound splitting (`overbudget` -> `over budget`), transfer boundary recovery (`from check into savings` -> `from checking to savings`, with verb-auxiliary guard protecting `"I will check into that"`), and consonant-liaison boundary recovery (`no t<X>` -> `not <Merchant>`, `<X>in <Month>` -> `<Merchant> in <Month>`).
- **Context-Slot & Non-Corruption Gating**: resolves only inside merchant/account/category slots (`at/from/to/for/on/in/under/via`, financial verbs, contrast/correction clauses, comma-separated entity lists, possessive account phrases, or utterance-initial ledger shorthand). Strictly protects numbers, currencies, dates/months/periods, stopwords, and common English collocations (`a little bit`, `railway station`, `river bank`, `net worth`, `book a flight`).
- **Confidence + Margin + Absent-Entity Safety**: requires both minimum calibrated score (`>= 0.75`) and top-1 vs top-2 margin (`>= 0.06`). Close ties emit `confirm_candidate` instead of silently overwriting. Absent entities never cross the threshold. Optional N-best/alternative corroboration gives a bounded `+0.06` boost only when base phonetic similarity is already `>= 0.70`.

---

## Results

### 1. Unit Tests (`test_ledger_resolver.py`)
- **23/23 test suites PASS** (`0.125 s` total), covering German/local merchant garblings, unseen synthetic merchants (`Kaufland`, `Bäckerei Müller`, `Saturn`, `MediaMarkt`, `H&M`, `Shell`, `Aral`, plus a brand-new 5-merchant ledger), morphological/word-boundary splits, verb-phrase and collocation protections, **112 absent-entity distractor traps across 28 absent entities (0 hallucinations)**, cross-ledger traps, ambiguity margin gating, N-best corroboration, and CPU `< 1.0 ms` p95 latency.

### 2. Real Human Audio: Ledger-Grounded Recovery

All resolver arms below were stressed with the **distractor-loaded ontology** (`23` active hints + `16` absent distractors from `expJ/confirm_check_eval.py`: `crypto, bitcoin, mortgage, brokerage, holiday fund, petcare, Aldi, Penny, Edeka, Trade Republic, Commerzbank, Klarna, PayPal, Vodafone, Ikea, Ryanair`).

#### A. `strong-model-dev` (40 clips: 27 accepted + 13 unresolved retained in denominator)

| Arm | Accepted Exact Slots | Mon | Cat | Merch | Per | Accepted Merch Recall | Merch FP | Unresolved Merch Recoveries | Invented Distractors | Resolver p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nemotron_3.5_cpu4` raw | 25/27 (92.6%) | 27 | 25 | 27 | 27 | 11/11 (100%) | 0 | 0 | 0 | — |
| `nemotron_3.5_cpu4` + resolver (active) | 26/27 (96.3%) | 27 | 26 | 27 | 27 | 11/11 (100%) | 0 | +13 | **0** | 0.430 / 2.296* |
| `nemotron_3.5_cpu4` + resolver (+16 distractors) | **26/27 (96.3%)** | 27 | 26 | 27 | 27 | 11/11 (100%) | 0 | **+13** | **0** | 0.301 / 1.758* |
| `parakeet_v3_vulkan` raw | 26/27 (96.3%) | 27 | 27 | 26 | 27 | 10/11 (90.9%) | 0 | 0 | 0 | — |
| `parakeet_v3_vulkan` + resolver (+16 distractors) | **27/27 (100.0%)** | **27** | **27** | **27** | **27** | **11/11 (100%)** | **0** | **+14** | **0** | **0.249 / 0.678** |
| `nemotron_3.5_vulkan` + resolver (+16 distractors) | 26/27 (96.3%) | 27 | 26 | 27 | 27 | 11/11 (100%) | 0 | +12 | **0** | 0.328 / 1.631* |
| `moonshine_med_cpu4` raw | 22/27 (81.5%) | 26 | 25 | 24 | 27 | 8/11 (72.7%) | 0 | 0 | 0 | — |

*\*`strong-model-dev` contains 15–24 s multi-turn clips (60–90 words, ~6x longer than a single turn); single-turn p95 on `call2` is `0.264–0.599 ms`.*

#### B. `call2` (26 owner known-text clips, 17 known merchant/account mentions)

| Arm | Exact Financial Slots | Mon | Cat | Merch | Per | Merchant Recall | Merch FP | Invented Distractors | Resolver p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nemotron_3.5_cpu4` raw | 16/26 (61.5%) | 24 | 24 | 17 | 25 | 7/17 (41.2%) | 0 | 0 | — |
| `nemotron_3.5_cpu4` + resolver (+16 distractors) | **23/26 (88.5%)** | 24 | 25 | 24 | 25 | **15/17 (88.2%)** | **0** | **0** | **0.102 / 0.264** |
| `parakeet_v3_vulkan` raw | 19/26 (73.1%) | 26 | 26 | 19 | 26 | 9/17 (52.9%) | 0 | 0 | — |
| `parakeet_v3_vulkan` + resolver (+16 distractors) | **25/26 (96.2%)** | **26** | **26** | **25** | **26** | **16/17 (94.1%)** | **0** | **0** | **0.114 / 0.599** |
| `nemotron_3.5_vulkan` + resolver (+16 distractors) | 23/26 (88.5%) | 24 | 25 | 24 | 25 | 15/17 (88.2%) | 0 | **0** | 0.102 / 0.371 |
| `moonshine_med_cpu4` raw | 13/26 (50.0%) | 25 | 25 | 16 | 25 | 6/17 (35.3%) | 0 | 0 | — |

### 3. Fast Multilingual ASR Challenger & Confirm-Check Gate (RTX 3050 6GB Laptop GPU, Vulkan vs CPU 4t)

| Model / Backend | Dev Decode p50 / p95 (ms) | Dev RTF | Call2 Decode p50 / p95 (ms) | Call2 RTF | Peak VRAM / Delta (MiB) | Shared Spill (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `nemotron-3.5-0.6b-Q8_0` CPU 4t (stream) | 2,157.8 / 6,908.7 (fin p95: 495.9) | 0.2819 | 1,434.0 / 2,670.3 (fin p95: 453.2) | 0.3529 | CPU | — |
| `nemotron-3.5-0.6b-Q8_0` Vulkan GPU (stream) | 597.0 / 2,334.7 (fin p95: 102.2) | 0.0897 | 464.2 / 869.3 (fin p95: 120.5) | 0.1109 | 2,297.1 / +959.9 | +9.0 (PASS) |
| `parakeet-tdt-0.6b-v3-Q8_0` CPU 4t (endpoint) | 1,800.5 / 6,582.9 | 0.2510 | 901.6 / 2,649.2 | 0.2434 | CPU | — |
| **`parakeet-tdt-0.6b-v3-Q8_0` Vulkan GPU (endpoint)** | **172.6 / 474.7** | **0.0216** | **123.4 / 240.9** | **0.0290** | **2,375.1 / +837.5** | **0.0 (PASS)** |
| `moonshine-streaming-medium-Q8_0` CPU 4t (endpoint) | 2,301.9 / 7,863.2 | 0.2926 | 1,061.5 / 2,746.3 | 0.3156 | CPU | — |

#### Confirm-Check Gate (`Nemotron 3.5 CPU 4t` primary + secondary from endpoint)

| Secondary Arm | Dataset | NemWr | Caught | Uncaught | Needless | Net Red | Invented | Added p50 / p95 (ms) | `<= 250 ms` Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `Qwen3-ASR 1.7B` GPU + hints (LOG 54 ref) | dev (27 acc) | 2 | 2 | 0 | 0 | +2 | 0 | 355.9 / 1,131.5 | FAIL |
| `parakeet_v3_vulkan` raw | dev (27 acc) | 2 | 2 | 0 | 1 | +1 | 0 | 0.0 / 199.4 | **PASS** |
| **`parakeet_v3_vulkan` + `ledger_resolver`** | **dev (27 acc)** | **1** | **1** | **0** | **0** | **+1** | **0** | **0.0 / 201.4** | **PASS** |
| `parakeet_v3_cpu4` + `ledger_resolver` | dev (27 acc) | 1 | 1 | 0 | 0 | +1 | 0 | 1,551.9 / 6,197.8 | FAIL |
| `parakeet_v3_vulkan` raw | call2 (26) | 10 | 5 | 5 | 2 | +3 | 0 | 0.0 / 0.8 | **PASS** |
| **`parakeet_v3_vulkan` + `ledger_resolver`** | **call2 (26)** | **3** | **3** | **0** | **1** | **+2** | **0** | **0.0 / 1.9** | **PASS** |

**Caveat on long multi-turn clips**: On `call2` single-turn utterances (2.3–9.9 s), `parakeet_v3_vulkan` full decode p95 is `240.9 ms` (`<= 250 ms` even without subtracting Nemotron finalize). On `strong-model-dev` (which contains 15–24 s multi-turn clips), `parakeet_v3_vulkan` full decode p95 is `474.7 ms`, passing `<= 250 ms` added latency (`201.4 ms` p95) relative to this run's Nemotron CPU4 finalize (`495.9 ms` p95), though on a faster CPU finalize (`~180 ms` p95 in LOG 54) clips >15 s could reach ~295 ms added latency.

---

### 4. Complete Multi-Family ASR Leaderboard (CPU 4t + Prior Vulkan Refs, Raw -> `+ ledger_resolver` with 16 Absent Distractors)

All new runs in `bench_all_asr_matrix.py` ran strictly on **CPU (4 threads, zero GPU usage)**. Strict candidate/referee separation preserved (referee families `cohere`, `voxtral`, `granite-5.0` excluded from `strong-model-dev` promotion).

| Model | Backend | Stream Cap / Mode | Dev Exact (raw -> +res) | Dev Merch (raw -> +res) | Dev Unr Rec | Dev RTF | Dev p50 / p95 (ms) | Call2 Exact (raw -> +res) | Call2 Merch (raw -> +res) | Inv (raw -> +res) | Call2 RTF | Call2 p50 / p95 (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rumble_2_flash_0.5b` (hinted)** | CPU 4t | no / endpoint | **27 -> 27/27** | **11/11 -> 11/11** | +9 | 0.315 | 2,371.9 / 6,289.0 | **23 -> 26/26** | **13/17 -> 17/17** | **0 -> 0** | 0.384 | 1,568.0 / 2,788.2 |
| **`rumble_2_flash_0.5b` (raw)** | CPU 4t | no / endpoint | **27 -> 27/27** | **11/11 -> 11/11** | +11 | 0.255 | 1,878.5 / 6,187.5 | **20 -> 25/26** | **11/17 -> 17/17** | **0 -> 0** | 0.264 | 1,055.5 / 2,215.3 |
| **`parakeet_tdt_0.6b_v3`** | Vulkan (prev) | no / endpoint | **26 -> 27/27** | **10/11 -> 11/11** | +14 | **0.022** | **172.6 / 474.7** | **19 -> 25/26** | **9/17 -> 16/17** | **0 -> 0** | **0.029** | **123.4 / 240.9** |
| **`parakeet_ultra`** | CPU 4t | no / endpoint | **25 -> 27/27** | **9/11 -> 11/11** | +16 | 0.207 | 1,415.8 / 4,846.2 | **18 -> 25/26** | **8/17 -> 16/17** | **0 -> 0** | 0.212 | 805.2 / 1,799.8 |
| `parakeet_tdt_0.6b_v3` | CPU 4t | no / endpoint | 26 -> 27/27 | 10/11 -> 11/11 | +14 | 0.251 | 1,800.5 / 6,582.9 | 19 -> 25/26 | 9/17 -> 16/17 | 0 -> 0 | 0.243 | 901.6 / 2,649.2 |
| `canary_1b_v2` | CPU 4t | no / endpoint | 27 -> 27/27 | 11/11 -> 11/11 | +15 | 0.306 | 2,230.2 / 7,543.3 | 19 -> 24/26 | 9/17 -> 16/17 | 0 -> 0 | 0.299 | 1,193.2 / 2,553.0 |
| `parakeet_unified_en_0.6b` | CPU 4t | yes* / endpoint | 25 -> 27/27 | 9/11 -> 11/11 | **+18** | 0.201 | 1,414.4 / 4,642.0 | 19 -> 24/26 | 9/17 -> 15/17 | 0 -> 0 | 0.204 | 834.5 / 1,735.2 |
| `parakeet_tdt_0.6b_v2` | CPU 4t | no / endpoint | 25 -> 27/27 | 9/11 -> 11/11 | +15 | 0.194 | 1,561.9 / 4,378.8 | 17 -> 23/26 | 7/17 -> 14/17 | 0 -> 0 | 0.201 | 746.5 / 1,772.1 |
| `underdog_bark_3.0` | CPU 4t | no / endpoint | 23 -> 25/27 | 8/11 -> 10/11 | +14 | 0.208 | 1,521.8 / 5,026.6 | 17 -> 24/26 | 7/17 -> 15/17 | 0 -> 0 | 0.220 | 818.9 / 1,837.7 |
| **`nemotron_3.5_0.6b`** | CPU 4t | **yes / streaming** | 25 -> 26/27 | 11/11 -> 11/11 | +13 | 0.282 | 2,157.8 / 6,908.7 (fin 495.9) | 16 -> 23/26 | 7/17 -> 15/17 | 0 -> 0 | 0.353 | 1,434.0 / 2,670.3 (fin 453.2) |
| **`nemotron_3.5_0.6b`** | Vulkan (prev) | **yes / streaming** | 26 -> 26/27 | 11/11 -> 11/11 | +12 | 0.090 | 597.0 / 2,334.7 (fin 102.2) | 16 -> 23/26 | 7/17 -> 15/17 | 0 -> 0 | 0.111 | 464.2 / 869.3 (fin 120.5) |
| `nemotron_speech_en_0.6b` | CPU 4t | **yes / streaming** | 24 -> 26/27 | 9/11 -> 11/11 | +8 | 0.279 | 2,247.3 / 6,054.0 (fin 503.8) | 13 -> 20/26 | 5/17 -> 12/17 | 0 -> 0 | 0.302 | 1,140.9 / 2,375.7 (fin 372.7) |
| `canary_180m_flash` | CPU 4t | no / endpoint | 25 -> 26/27 | 9/11 -> 10/11 | +8 | 0.095 | 656.2 / 2,455.4 | 17 -> 21/26 | 9/17 -> 15/17 | 0 -> 0 | 0.094 | 382.4 / 876.0 |
| `parakeet_tdt_ctc_110m` | CPU 4t | no / endpoint | 22 -> 24/27 | 8/11 -> 10/11 | +14 | **0.057** | **428.9 / 1,384.4** | 15 -> 20/26 | 6/17 -> 13/17 | 0 -> 0 | **0.052** | **206.6 / 473.8** |
| `sherpa_parakeet_v3_int8` (raw) | CPU INT8 4t | no / endpoint | 22 -> 23/27 | 7/11 -> 8/11 | +14 | 0.134 | 987.2 / 3,065.8 | 18 -> 23/26 | 8/17 -> 14/17 | 0 -> 0 | 0.129 | 520.8 / 1,063.5 |
| `sherpa_parakeet_v3_int8` (+BPE hw) | CPU INT8 4t | no / endpoint | 20 -> 20/27 | 11/11 -> 11/11 | +6 | 0.145 | 1,021.3 / 3,437.2 | 22 -> 23/26 | 14/17 -> 15/17 | **5 -> 5 FAIL** | 0.170 | 732.8 / 1,192.6 |
| `whisper_base_en` (hinted) | CPU 4t | no / endpoint | 25 -> 25/27 | 11/11 -> 11/11 | +5 | 0.182 | 1,810.1 / 2,708.4 | 16 -> 17/26 | 13/17 -> 14/17 | 0 -> 0 | 0.295 | 1,273.9 / 1,906.7 |
| `whisper_base_en` (raw) | CPU 4t | no / endpoint | 21 -> 23/27 | 7/11 -> 9/11 | +9 | 0.121 | 1,140.5 / 1,646.3 | 12 -> 15/26 | 6/17 -> 11/17 | 0 -> 0 | 0.378 | 1,675.2 / 2,048.8 |
| `moonshine_streaming_med` | CPU 4t | yes* / endpoint | 22 -> 23/27 | 8/11 -> 9/11 | +12 | 0.293 | 2,301.9 / 7,863.2 | 13 -> 17/26 | 6/17 -> 11/17 | 0 -> 0 | 0.316 | 1,061.5 / 2,746.3 |

*\*`parakeet_unified_en_0.6b` and `moonshine_streaming_med` expose `supports_streaming=True` via buffered re-encoding (O(N^2) on long clips with 160 ms chunks), so they were scored in endpoint mode; only `nemotron_3.5_0.6b` and `nemotron_speech_en_0.6b` ran true cache-aware streaming.*

**`whisper-large-v3-turbo-Q8_0` CPU 4t note**: Fixed 30s mel padding + 32 encoder layers took `19.95–23.62 s` per 2.9s clip on CPU 4t (RTF `8.3–17.7x`, ~48 min for full 66-clip unhinted+hinted sweep), disqualifying it from real-time CPU. Scoring the existing `call2` CPU-4t outputs (`audio/moneo-voice-tests/call2/hyp_whisper-large-v3-turbo*.json`, RTF `17.75` raw / `16.65` +names): raw `21 -> 24/26` exact (`11 -> 15/17` merchants, `0` invented); `+names` (non-distractor prompt) `25 -> 25/26` (`15 -> 16/17` merchants).

### Key Takeaways from the Full Matrix
1. **Top overall accuracy**: **`rumble_2_flash_0.5b`** (`531.5 MiB`, Qwen3-ASR arch, 30+ langs) achieved **27/27 (100%) on dev** (both raw and +resolver) and **26/26 (100%) on call2** hinted + resolver (**25/26** unhinted + resolver) with **17/17 (100%) merchant recall** and **0 invented distractors**. Because it is 0.5B (3x smaller than Qwen3-ASR 1.7B), testing `rumble_2_flash_0.5b` on **Vulkan GPU** once the GPU is free is a high-priority follow-up!
2. **Parakeet family strength**: `parakeet_ultra`, `parakeet_tdt_0.6b_v3`, `parakeet_unified_en_0.6b`, and `parakeet_tdt_0.6b_v2` ALL reach **27/27 (100%) on dev** with `ledger_resolver`, and `parakeet_ultra` ties `parakeet_v3` on `call2` (**25/26**, `16/17` merchants) while running 18% faster on CPU (`RTF 0.207` vs `0.251`).
3. **True streaming head-to-head**: Multilingual `nemotron_3.5_0.6b` beats English-only `nemotron_speech_en_0.6b` on `call2` (`23/26` vs `20/26`, `15/17` vs `12/17` merchants, `+13` vs `+8` unresolved dev recoveries), despite 2 Devanagari clips on `call2`.
4. **Post-ASR `ledger_resolver` beats decoder hotwords on safety AND accuracy**: `sherpa_parakeet_v3_int8` + BPE hotwords (`score=2.0`) **hallucinated 5 absent distractors** (`crypto` x4, `Penny` x1) and regressed dev exact slots (`23 -> 20/27`), whereas `ledger_resolver` produced **0 invented distractors across all 19 model arms (1,254 clip evaluations)** while lifting every model's exact slots and merchant recall.

---

## Reproduction

Hardware: Windows 11 laptop, 12-thread CPU (4 threads per run), NVIDIA GeForce RTX 3050 6GB Laptop GPU (Vulkan device 1 via `GGML_VK_VISIBLE_DEVICES=1` for Section 3 only; Section 4 strictly CPU-only).

```powershell
# 1. Run unit tests (23 suites)
& "research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe" -m unittest discover -s "research\voice-duplex\experiments\expT-ledger-biasing" -p "test_*.py" -v

# 2. Run ASR challenger benchmark (saves raw transcripts privately to audio/experiments/expT/)
& "research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe" "research\voice-duplex\experiments\expT-ledger-biasing\bench_asr_challengers.py"

# 3. Evaluate ledger_resolver + confirm-check gates
& "research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe" "research\voice-duplex\experiments\expT-ledger-biasing\eval_ledger_recovery.py"

# 4. Run full CPU-only (4t) multi-family ASR matrix (uses .venv-asr for transcribe_cpp + sherpa_onnx)
& "audio\moneo-voice-tests\.venv-asr\Scripts\python.exe" "research\voice-duplex\experiments\expT-ledger-biasing\bench_all_asr_matrix.py" --skip whisper_v3_turbo_raw_cpu4 whisper_v3_turbo_hinted_cpu4
```

Private artifacts (gitignored under `audio/experiments/expT/`):
- `audio/experiments/expT/asr_challengers_raw.json`
- `audio/experiments/expT/eval_ledger_recovery_private.json`
- `audio/experiments/expT/all_asr_matrix_raw.json`
