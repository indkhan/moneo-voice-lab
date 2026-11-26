# Exp J · Local duplex finance call

This Windows CLI keeps the microphone and speaker open together through WASAPI. Faster Whisper `tiny.en` transcribes endpointed English audio on the CPU, the finance router reads in-memory sample data, and Windows SAPI renders the reply. Use headphones for a live call. The energy-based voice detector can treat speaker bleed or room noise as an interruption.

## Run it

Use 64-bit Python 3.11 on Windows, with the Microsoft David Desktop and Microsoft Zira Desktop English voices. Run these commands from this directory.

```powershell
uv venv --python 3.11
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe live_call.py devices
.\.venv\Scripts\python.exe live_call.py live
```

The CLI uses cached model files by default. If the model is missing, run `live_call.py replay --download-model` once with the same Python interpreter or pass `--model <local-model-directory>`. Use `--input-device` and `--output-device` with the WASAPI indices from `devices` to override the defaults. Live mode needs a microphone and speaker that can open together as a mono stream at the speaker's shared-mode rate. Press Ctrl+C to leave the call.

Try these phrases.

- “How much did I spend on groceries in November?” The sample total is €52.40.
- Interrupt the answer with “How much did I spend on transport in November?” The sample total is €18.20.
- “What’s my checking balance?” The sample balance is €1,245.60.
- “Transfer fifty euros to savings.” The app refuses.

The read tools accept October or November for groceries and transport, and checking or savings for balances. They calculate in integer cents. The router accepts a small set of complete phrases and has no write tool, credentials, or connection to Moneo. The CLI prints transcripts to the terminal and keeps audio in memory.

## Replay and tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe live_call.py replay
.\.venv\Scripts\python.exe live_call.py replay --hardware --input-device 12 --output-device 11
```

Replace the example device indices with the ones from your machine. Software replay requires no audio devices. It generates microphone fixtures with David, feeds 20 ms PCM blocks at real-time pace through the same call code as live mode, and collects Zira's synthesized output. The transport question starts after 500 ms of grocery reply output. The replay checks both fixture totals, the write refusal, completion of the replacement reply and refusal, and zero grocery reply blocks after the cut. Hardware replay injects the same user PCM on the real duplex callback and plays the real replies. It uses the microphone and WASAPI output loopback only to look for the emitted reply waveforms. The waveform comparison does not save a recording.

The detector confirms speech after three consecutive voiced blocks and endpoints after 18 quiet blocks (360 ms). On confirmed interruption, the callback clears unread speech and discards the pending reply. Recognition or synthesis already in progress may finish in the worker. The discarded output cannot enter the playback buffer. STT runs at the endpoint and SAPI buffers a complete utterance before playback. This experiment does not implement acoustic echo cancellation.

## What was exercised

The test host was Windows 11 with Python 3.11.9 and the Systran `faster-whisper-tiny.en` model revision `0d3d19a32d3338f10357c0889762bd8d64bbdeba`. Both replays used the cached model. Six unit tests exercised fixture reads, write and ambiguous request handling, rejection of brief noise, cut on the confirming frame, cancellation during recognition, overlong input, and capture timestamp matching. A separate offline check sent synthesized checking and savings questions through Whisper and the balance tool, then synthesized both replies. A run with an empty model cache exited with a setup hint.

The hardware run used the Realtek microphone array and Realtek speakers at 48 kHz. A separate two-second `live` smoke run opened that pair and processed 100 callbacks with zero PortAudio flags. The smoke run used `--threshold 0.99` to exercise capture without intending to recognize room speech. The replay tested synthesized inputs. Human-spoken microphone turns and echo tolerance remain unverified.

The replay measures elapsed time from the callback carrying the last voiced user block, including the endpoint wait. “Render” is the callback that first hands the reply PCM to the transport. “Digital output” is the callback that captures the first block matching a 180 ms reference in the WASAPI speaker mix. It includes loopback capture delay and has approximately one-block timing granularity. It measures the beginning of the spoken reply, before the financial amount. The microphone measurement requires a separate waveform match to confirm acoustic timing.

| Turn | Result | Software render | Hardware render | WASAPI digital output |
|---|---|---:|---:|---:|
| Grocery read | €52.40 fixture, reply interrupted | 820 ms | 682 ms | 826 ms |
| Transport read | €18.20 fixture, reply completed | 739 ms | 661 ms | 809 ms |
| Transfer | Refusal completed | 720 ms | 658 ms | 806 ms |

In these runs the first voiced interruption block reached the software cut in 40 ms in software replay and 42 ms on the hardware callback. Both rendered 560 ms of the grocery reply before the cut and emitted no further grocery frames. WASAPI captured the last matched block of the interrupted reply 146 ms after the hardware callback cut. The hardware run completed 1,239 duplex callbacks with zero PortAudio flags. Digital onset correlations ranged from 0.843 to 0.952. The microphone did not reach the 0.5 correlation threshold on any turn, so acoustic onset and stop times could not be established.
