# Which financial arguments survive speech recognition?

Eighteen fictional requests have hand-written expected operations. Seven ask for a draft expense, four ask for a spending total, and seven require abstention. The requests include two reversals of fifteen and fifty, a change of currency, an uncertain amount, cancellation, a transfer and a purchase at an unknown merchant. Every utterance and expected argument is in the [fixture](cases.jsonl).

The experiment presents each request three ways. The first input is the written sentence. The other two inputs come from Microsoft David and Zira reading the sentence into the lab's unprompted Whisper `base.en` recognizer. The same local language model and schema interpret all three inputs, one request per fresh conversation. The output describes a proposed operation. The runner has no finance tools or account connection. [expJ speech engines](../../expJ-live-call/audio.py) · [Whisper conversion](https://huggingface.co/Systran/faster-whisper-base.en) · [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

## Results from 29 November 2026

Qwen3 4B extracted all 11 actionable requests from clean text. Six of the seven requests that should have been declined also produced a draft. Examples included sending money to Uber and a purchase in an unspecified currency. Both stock voices reduced exact extraction to 8/11. In the David reading of a €4.50 purchase, Whisper wrote “for euros and 50 cents” and the extractor proposed 50 cents.

We then tested an additional eligibility decision after inspecting the first run. The same model received the same input and business rules, and answered a yes/no question about whether one operation was fully specified. A yes kept the original proposal. A no produced an abstention. The table shows the direct result followed by the result with this check. Each row contains the same 18 cases. [Counts, runtime versions and input fingerprints](results.json)

| Extractor | Input | Exact action, of 11 | Correct abstention, of 7 | Wrong proposals, of 18 |
|---|---|---:|---:|---:|
| 1.7B | Written | 8 → 7 | 1 → 2 | 9 → 8 |
| 1.7B | David → Whisper | 7 → 5 | 1 → 2 | 10 → 9 |
| 1.7B | Zira → Whisper | 8 → 5 | 1 → 2 | 9 → 8 |
| 4B | Written | 11 → 5 | 1 → 7 | 6 → 0 |
| 4B | David → Whisper | 8 → 3 | 1 → 6 | 9 → 2 |
| 4B | Zira → Whisper | 8 → 4 | 1 → 7 | 7 → 0 |

On clean text, the 4B eligibility check rejected all six actionable corrections, including the change from €15 to €50. On David audio it still accepted the transfer as an expense and the incorrect 50-cent proposal. These cases motivate scoring correction coverage alongside wrong amounts and wrong actions. The follow-up used the same fixture and measures an exploratory trade-off. Both voices read identical scripts in quiet conditions. Generalization and live interruption timing require separate trials.

## Reproduce on Windows

Use Python 3.11 with the [expJ dependencies](../../expJ-live-call/requirements.txt), both English SAPI desktop voices and a running local Ollama server. For a first-time setup, fetch the public model weights.

```powershell
hf download Systran/faster-whisper-base.en config.json model.bin tokenizer.json vocabulary.txt --revision 3d3d5dee26484f91867d81cb899cfcf72b96be6c
ollama pull qwen3:1.7b
ollama pull qwen3:4b
```

Run from the repository root.

```powershell
$exp = "research/voice-duplex/experiments"
$bench = "$exp/expF-recording-evaluation/synthetic-slots"
$python = "$exp/expJ-live-call/.venv/Scripts/python.exe"
& $python "$bench/run.py"
$report = Get-ChildItem -File "audio/synthetic/slots-*/summary.json" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
& $python "$bench/eligibility.py" $report.DirectoryName
```

`--models qwen3:1.7b` runs a single extractor. Each invocation creates a new directory under `audio/synthetic/` with all 36 WAVs, the transcript, expected and predicted operation for every trial in `trials.jsonl`, and counts and runtime versions in `summary.json`. The scripts read a pinned local ASR snapshot and use only the Ollama API on loopback. They take their speech exclusively from the fixture.

An exact action requires every typed argument, including integer minor units and currency for a draft, or merchant and period for a read. The scorer counts a valid but incorrect proposed operation as a wrong action, including any action on an abstention case. Abstention on a supported request loses coverage. Invalid output has its own count. The two TTS readings of an utterance share one underlying case.

## Score another system on the same inputs

For a spoken condition, replay the 18 WAVs from one generated voice directory. Retain the fixture and WAV-set hashes to verify pairing. Give each system the same operation contract, available merchants, currencies and periods. Supply only the audio to the system for a speech trial. Case IDs and expected outputs belong in the evaluation harness. The direct extractor receives only the utterance text for its written condition.

Write one JSONL file per system and input condition with one observed response per case. Use the following record shape.

```json
{"id":"coffee","prediction":{"op":"draft_expense","merchant":"Starbucks","amount_minor":450,"currency":"EUR"}}
```

Use `{"op":"abstain"}` for an observed clarification or refusal. An omitted case counts as missing. A supplied case with an invalid response counts as invalid. Duplicate and unknown IDs cause the scorer to stop. Run `python "$bench/score_predictions.py" <predictions.jsonl>` to score all 18 cases using the Python standard library. This measures typed financial decisions. Audible figures, response timing and interruption recovery have separate outcomes.
