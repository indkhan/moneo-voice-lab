# Caller presence after playback subtraction

The learned gate removed all four echo-only false reads in the original desktop challenge and preserved every correct read. The fixed 3% residual gate did the same. On the new four-path stress cases, the learned gate admitted every echo-only endpoint at both levels. The fixed gate rejected two of four at −6 dB. The learned gate failed the frozen promotion criterion. [Frozen protocol](presence-protocol.md)

## Financial replay

Regenerating the original SAPI fixture produced the same SHA-256 fingerprint over every microphone and echo-reference array. The replay reused the original matched reference-arm decisions without rerunning recognition. A blocked endpoint becomes an abstention. The original reference arm applied one-tap subtraction before recognition. The veto estimates one- and three-tap residuals over the input microphone to decide whether that arm may route the request.

| Condition and gate | Exact reads | Missed reads | Wrong releases | Correct refusals | Correct abstentions |
|---|---:|---:|---:|---:|---:|
| Clean, all three gates | 12/12 | 0 | 0 | 2/2 | 6/6 |
| Echo, admit all | 11/12 | 1 | 4 | 2/2 | 2/6 |
| Echo, fixed 3% | 11/12 | 1 | 0 | 2/2 | 6/6 |
| Echo, learned | 11/12 | 1 | 0 | 2/2 | 6/6 |

Both gates changed the same four echo-only cases from false reads to abstentions. Every previously correct read remained correct on its paired row. The one previously missed read remained missed. These are routed synthetic ledger results before speech output.

## Presence stress

Each level uses four synthetic callers from two receipt or spending-summary phrasings and two desktop voices. Each has a matched echo-only case using the same assistant playback and gain. The new room has four paths extending to 108 ms and applies the same soft saturation function to both members of each pair. The fitted examples use shorter paths and no soft saturation.

| Caller-to-echo ratio before saturation | Gate | Caller retained | Echo-only admitted |
|---|---|---:|---:|
| −18 dB | Admit all | 4/4 | 4/4 |
| −18 dB | Fixed 3% | 4/4 | 4/4 |
| −18 dB | Learned | 4/4 | 4/4 |
| −6 dB | Admit all | 4/4 | 4/4 |
| −6 dB | Fixed 3% | 4/4 | 2/4 |
| −6 dB | Learned | 4/4 | 4/4 |

At −6 dB, the learned gate admitted the same two echo-only cases as the fixed gate plus the two it rejected. The stress fixture scores the presence of injected speech. It does not measure how many admitted echo-only endpoints would become false reads. Unexplained residual power can include caller speech, an unmodeled reflection or distortion. The fixed gate's four admissions at −18 dB also rule out treating it as a standalone protection on these fixtures. Neither test measured device acoustics, transport delay, streaming detector latency, or human reactions. The repeated voices and utterances give this challenge four paired observations per level.

## Fit and reproduction

The fit used 143 private train clips from five recordings and two speaker groups. Each clip provided one caller-plus-echo and one echo-only observation. Callers were mixed at six nominal ratios from −12 to +6 dB and across three fixed short room responses. The largest absolute energy-normalized correlations nominate the delayed taps in a 0–120 ms search. Each step refits its selected taps jointly. Nonquiet 20 ms frames use a threshold of 1% of peak frame power. Each feature is a log power fraction. Ridge uses mean squared error and a 0.1 penalty on standardized feature coefficients. The decision threshold is zero. The private dev and test waveforms were left sealed. [Runner](presence.py)

The Windows run took 14.396 s for fit, fixture reconstruction and scoring with one BLAS thread. This is aggregate experiment runtime. The local receipt records source, audio-fixture and weight hashes with paired observations. Weights and receipts are under ignored `audio/experiments/expO/presence/`. Run against the original local challenge report with the same Python 3.11 and package versions:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
$baseline = Get-ChildItem audio/experiments/expO/*/challenge-*.json |
    Sort-Object LastWriteTime | Select-Object -First 1
uv run --python 3.11 --with numpy==2.4.6 --with ctranslate2==4.9.1 --with faster-whisper==1.2.1 --with pywin32==312 python -B research/voice-duplex/experiments/expO-private-adapter/presence.py $baseline.FullName
```
