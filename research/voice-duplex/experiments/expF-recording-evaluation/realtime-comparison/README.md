# OpenAI Realtime on the synthetic finance fixture

This comparator measures whether speech produces the right typed expense, spending query or abstention. It regenerates the same 18 fictional utterances with the same two Windows SAPI voices as the local experiment. The currency, merchant, period, amount and scoring rules come from the shared fixture. Each request starts a fresh session. [Fixture and local results](../synthetic-slots/README.md)

The **offline dry run** regenerated all 36 inputs and matched both 16 kHz WAV-set hashes in the local results. Resampled inputs totaled 73.202 seconds for David and 72.717 seconds for Zira. Live transport and model accuracy await an authenticated run. [Local fixture hashes](../synthetic-slots/results.json)

## Run from the repository root

Use the expJ Windows environment with Microsoft David Desktop and Microsoft Zira Desktop installed. The default mode generates stock speech in memory and prints the input fingerprints, configuration and duration.

```powershell
$python = "research/voice-duplex/experiments/expJ-live-call/.venv/Scripts/python.exe"
$bench = "research/voice-duplex/experiments/expF-recording-evaluation/realtime-comparison"
& $python "$bench/compare.py"
& $python -m unittest discover -s $bench -p test_protocol.py -v
```

**Live mode uses a paid API.** With `OPENAI_API_KEY` already in the environment, this command sends the 18 generated David utterances to OpenAI and captures function proposals. Omit `--voice david` to evaluate both voices in 36 sessions. The runner accepts the fixed public fixture as its sole source of speech. [Model and pricing](https://developers.openai.com/api/docs/models/gpt-realtime-2.1)

```powershell
uv pip install --python $python websocket-client
& $python "$bench/compare.py" --live --voice david
```

The printed directory under `audio/synthetic/realtime-*/` contains the trace for each attempted voice and `summary.json`. Compare `fixture_sha256` and the per-voice `wav_set_sha256` with the corresponding local run before pairing scores. Different stock-voice builds can produce different audio. Each trace includes the observed output, effective model ID and returned usage when available.

## What earns credit

The adapter resamples to 24 kHz mono PCM16, explicitly commits each complete utterance, requests text/function output and collects the final `response.done`. It asks `gpt-realtime-2.1` for one function proposal with low reasoning effort. A finished response with exactly one valid proposal goes to the common scorer. Accompanying text has no effect on the typed action. Extra calls, malformed arguments, unfinished responses and errors count as invalid. A session error stops the run and keeps every unattempted case in that voice's denominator as missing. The harness executes no financial operations. [Realtime conversations](https://developers.openai.com/api/docs/guides/realtime-conversations) · [Client events](https://developers.openai.com/api/reference/resources/realtime/client-events) · [Server events](https://developers.openai.com/api/reference/resources/realtime/server-events)

The fixture supplies the endpoint. Timing to a spoken figure, overlap, interruptibility and stale amounts require a separate playback trial. To compare another system, such as Gemini Live, replay the same stock-voice arm and export one observed `{id,prediction}` record per case to the shared scorer. [Prediction format and scoring](../synthetic-slots/README.md#score-another-system-on-the-same-inputs)
