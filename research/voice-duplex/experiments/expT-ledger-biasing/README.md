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

## Reproduction

Hardware: Windows 11 laptop, NVIDIA GeForce RTX 3050 6GB Laptop GPU (Vulkan device 1 via `GGML_VK_VISIBLE_DEVICES=1`), CPU 4 threads (`transcribe_cpp` in `expJ-live-call/.venv`).

```powershell
# 1. Run unit tests (23 suites)
& "research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe" -m unittest discover -s "research\voice-duplex\experiments\expT-ledger-biasing" -p "test_*.py" -v

# 2. Run ASR challenger benchmark (saves raw transcripts privately to audio/experiments/expT/)
& "research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe" "research\voice-duplex\experiments\expT-ledger-biasing\bench_asr_challengers.py"

# 3. Evaluate ledger_resolver + confirm-check gates
& "research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe" "research\voice-duplex\experiments\expT-ledger-biasing\eval_ledger_recovery.py"
```

Private artifacts (gitignored under `audio/experiments/expT/`):
- `audio/experiments/expT/asr_challengers_raw.json`
- `audio/experiments/expT/eval_ledger_recovery_private.json`
