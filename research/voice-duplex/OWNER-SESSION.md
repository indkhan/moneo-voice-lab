# Owner 1-Hour Laptop Voice Session · Checklist

A single ~60-minute session on your Windows laptop to test the frozen CPU-only voice stack (**Nemotron 3.5 + Q3 student + SAVA turn-end + rules + SAPI**) with a real human voice and real speakers/mic. Because your voice is in the training corpus, this is a **seen-speaker device feasibility test** (everything saves privately under `audio/`).

## 1. Audio Setup: Speakers or Headphones?

- **Part A (Device Test, ~25 min): USE LAPTOP SPEAKERS + BUILT-IN MIC — NO HEADPHONES.**
  Part A measures real speaker-to-mic echo and Windows double-talk suppression. Headphones prevent echo and would invalidate the test. Set speaker volume to a comfortable normal level (~50–60%) in a quiet room.
- **Part B (12 Guided Live Calls, ~30 min): STAY ON LAPTOP SPEAKERS + BUILT-IN MIC (recommended).**
  This tests the full-duplex call the way it will actually be used on a laptop. Switch to **wired headphones** only if speakers cause repeated false cuts or echo trouble (avoid Bluetooth hands-free headsets, which drop mic audio to narrowband 8 kHz).
- **Before starting:** Close heavy GPU apps/games (leaves VRAM headroom) and mute desktop notification sounds.

## 2. Timeline (~60 min total)

| Window | Step | Duration | What happens |
|---|---|---:|---|
| 0:00–0:03 | **Preflight** | 3 min | Checks devices, Q3 lock hash, model loads, disk space, GPU budget, and runs a 2 s play+record test. |
| 0:03–0:28 | **Part A · Device test** | 25 min | 24 short takes (~10 s each): 8 prompts × (`alone`, `overlap`, `echo`). Auto-labelled (Silero VAD v6) and scored automatically. |
| 0:28–0:30 | **Break** | 2 min | Quick water/stretch break. |
| 0:30–1:00 | **Part B · 12 Live calls** | 30 min | 12 short scripted scenarios (~2 min each). Follow the `>>>` cues on screen. |
| After you leave | **Part C · Offline scoring** | ~10–15 min | Runs unattended after Part B (Granite 5.0 + Cohere + MMS_FA referees) and writes `report.md`. |

## 3. Exact Commands (run from repo root)

```powershell
# 1. Preflight check (run first; note device indices if you need to override defaults)
research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe research\voice-duplex\experiments\expJ-live-call\owner_session.py check

# 2. One-command full session (Part A -> break -> Part B -> unattended Part C)
research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe research\voice-duplex\experiments\expJ-live-call\owner_session.py run

# Optional: pass explicit WASAPI device indices from `check`
# ... owner_session.py run --input-device 12 --output-device 11

# Resume if you paused or stopped early
research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe research\voice-duplex\experiments\expJ-live-call\owner_session.py run --resume audio\experiments\owner-session\<UTC>

# Run Part C offline scoring by itself (if you ran with --no-score)
research\voice-duplex\experiments\expJ-live-call\.venv\Scripts\python.exe research\voice-duplex\experiments\expJ-live-call\owner_session.py score audio\experiments\owner-session\<UTC>
```

## 4. What to Say

### Part A (24 takes — frozen `device.py` protocol)
For each of the 8 on-screen prompts, the script records three ~10 s takes (`alone`, `overlap`, `echo`):
- **`echo`**: stay completely silent while the laptop speaks.
- **`alone` & `overlap`**: press `Enter`, wait for **`Speak now.`**, and say the **same short natural phrase** for both takes:
  - *Floor prompts (odd trials 1, 3, 5, 7)*: short interruption in your own words (e.g., *"Hold on, change the milestone to the second deposit."*, *"Wait, send it to Berlin instead."*).
  - *Backchannel prompts (even trials 2, 4, 6, 8)*: short casual acknowledgement (e.g., *"Mm-hmm."*, *"Got it."*, *"Right."*, *"Sure."*).

### Part B (12 guided live calls — just follow the `>>>` cues on screen)
You don't need to memorize anything; every line and timing cue appears live on screen:

| # | Scenario | What you do |
|---|---|---|
| B01 | Two requests, slow first read | Ask groceries in Nov, then immediately ask checking balance without waiting. |
| B02 | Correction during a slow read | Ask groceries in Nov → say *"Actually, make that October."* while it thinks → ask transport in Nov. |
| B03 | Two referents (clarification) | Ask groceries & dining → *"Actually, make that October."* → when it asks which one, say *"Dining."* |
| B04 | Revision while speaking (EUR) | Ask savings, then groceries → **interrupt mid-answer** with *"Actually, make that October."* |
| B05 | Revision while speaking (USD) | Ask checking, then utilities → **interrupt mid-answer** with *"Sorry, I meant October."* |
| B06 | Backchannel while speaking | Ask dining → say a casual *"Mm-hmm."* while it talks (don't try to stop it) → then ask transport. |
| B07 | Ledger change mid-call | Ask checking, then groceries → ledger updates automatically mid-call; just listen for both updated amounts. |
| B08 | Pause inside a request | Speak two questions with a deliberate **~0.7 s pause** at `[pause]` to test turn-end hold. |
| B09 | Self-correction in one turn | Say *"How much did I spend on groceries, sorry, transport in November?"* smoothly in one sentence. |
| B10 | Unsupported + small talk + read | Ask crypto balance (must decline) → brief small talk → ask dining in November. |
| B11 | Sandbox write — approve | Ask to transfer €50 + check savings → confirm (*"Yes, confirm."*). |
| B12 | Sandbox write — decline | Ask to transfer €200 + check checking → decline (*"No, cancel that."*). |

## 5. How to Retake, Skip, Stop, or Resume

- **End a Part B scenario:** Press **`Enter`** once the assistant finishes its final answer (or let it auto-finish after 6 s idle).
- **After each scenario:** Press **`Enter`** for next, **`r`** to retake (your prior attempt is archived in `retakes/`, never deleted), or **`q`** to save progress and pause.
- **Skip a scenario:** Press **`s`** before starting it.
- **Emergency stop:** `Ctrl+C` safely closes the audio stream. Everything finished so far is already saved on disk; resume anytime with `--resume audio\experiments\owner-session\<UTC>`.
