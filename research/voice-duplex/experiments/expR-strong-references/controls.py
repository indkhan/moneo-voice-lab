"""Build the frozen known-answer validation control suite (>= 40 clips, >= 15 owner readings).

Contains:
- 26 owner real-speech readings from audio/moneo-voice-tests/call2 (u00.wav..u25.wav),
  mapped to their true text from reading-script.md Part 1 (LOG 16 / LOG 17).
- 30 deterministic synthetic controls generated via Windows System.Speech (Microsoft David
  and Microsoft Zira Desktop) + numpy silence/noise, covering:
    * Swapped cents / confusable amounts (6 clips)
    * Wrong entities / stale periods / stale amounts / unknown merchants (5 clips)
    * Cut integers / truncated figures, including 1 real PCM-sliced cut (5 clips)
    * Two figures in one window & in-turn correction (4 clips)
    * Pure silence and low-level noise floors (5 clips)
    * Absent hints, multi-currency, negation/cancel, approval, small talk (5 clips)

All generated WAVs and private manifests live under audio/experiments/expR/controls/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np

from normalize import extract_slots
from referee import AUDIO, EXPR_AUDIO, RATE, REPO, file_sha256


CALL2_DIR = AUDIO / "moneo-voice-tests" / "call2"
CONTROLS_DIR = EXPR_AUDIO / "controls"
VOICES = ("Microsoft David Desktop", "Microsoft Zira Desktop")

# Exact clip-to-script mapping for call2 (26 VAD clips covering the 30 sentences of reading-script.md Part 1).
# Note: in u17, the owner read items 18+19 in one clip and added "and as a recurring" after "subscription".
CALL2_TRUE_TEXT: list[tuple[str, str, str]] = [
    ("u00.wav", "P1-1", "How much did I spend this month?"),
    ("u01.wav", "P1-2", "How much did I spend on groceries last month?"),
    ("u02.wav", "P1-3", "What did I pay at Rewe in October?"),
    ("u03.wav", "P1-4", "How much did I earn from my salary this year?"),
    ("u04.wav", "P1-5", "Can you check how much I spent at Lidl this week?"),
    ("u05.wav", "P1-6", "How many times did I pay Netflix this year?"),
    ("u06.wav", "P1-7", "Did I spend more on restaurants this month than last month?"),
    ("u07.wav", "P1-8", "Where did my money go last month?"),
    ("u08.wav", "P1-9", "How much did I spend on Amazon in the last thirty days?"),
    ("u09.wav", "P1-10", "How much went on transport yesterday?"),
    ("u10.wav", "P1-11", "I spent five euros at Rewe for groceries, can you add that?"),
    ("u11.wav", "P1-12", "I just paid twelve euros fifty at Lidl, please add it."),
    ("u12.wav", "P1-13", "Add a hundred euros for Amazon, I bought headphones."),
    ("u13.wav", "P1-14", "I got my salary today, one thousand three hundred forty-three euros, add that."),
    ("u14.wav", "P1-15", "I paid twenty-eight euros for a train ticket to Munich."),
    ("u15.wav", "P1-16", "I spent one euro fifty on laundry just now."),
    ("u16.wav", "P1-17", "Netto, seventeen euros, groceries, add it."),
    ("u17.wav", "P1-18+19", "I pay twenty-four euros a month for ChatGPT, add that as a subscription and as a recurring. I have seventeen euros in my wallet right now."),
    ("u18.wav", "P1-20", "Yesterday I spent nine euros at Starbucks for coffee."),
    ("u19.wav", "P1-21+22", "How much did I spend last month, no wait, this month? I spent ten euros at Rewe, sorry, not Rewe, it was Lidl."),
    ("u20.wav", "P1-23+24", "Add twenty euros for Spotify, no, it's not twenty, it's twenty-four. What did I spend on groceries, I mean restaurants, in September?"),
    ("u21.wav", "P1-25", "I paid fifteen euros at Netto, actually make that fifty."),
    ("u22.wav", "P1-26", "What is my net worth right now?"),
    ("u23.wav", "P1-27+28", "How much is in my N26 account? Am I over budget this month?"),
    ("u24.wav", "P1-29", "If I cancel Netflix, how much do I save in a year?"),
    ("u25.wav", "P1-30", "Can you check Scalable and tell me how my stocks are doing?"),
]

# 30 deterministic synthetic controls covering every stress category required by Plan item 2 & CallBench v0.
SYNTHETIC_SPECS: list[dict] = [
    # --- Swapped cents / confusable amounts (6) ---
    {
        "id": "ctrl_swap_01", "category": "swapped_cents", "voice_idx": 0,
        "text": "Groceries in November: twelve euros and five cents.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 1250, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["groceries"], "periods": ["november"],
        },
    },
    {
        "id": "ctrl_swap_02", "category": "swapped_cents", "voice_idx": 1,
        "text": "Groceries in November: twelve euros and fifty cents.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 1205, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["groceries"], "periods": ["november"],
        },
    },
    {
        "id": "ctrl_swap_03", "category": "swapped_cents", "voice_idx": 0,
        "text": "Transport in October: forty-two euros and fifteen cents.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 4251, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["transport"], "periods": ["october"],
        },
    },
    {
        "id": "ctrl_swap_04", "category": "swapped_cents", "voice_idx": 1,
        "text": "Transport in October: forty-two euros and fifty-one cents.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 4215, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["transport"], "periods": ["october"],
        },
    },
    {
        "id": "ctrl_swap_05", "category": "swapped_cents", "voice_idx": 0,
        "text": "Restaurants in September: fifty-two euros and forty cents.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 5204, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["restaurants"], "periods": ["september"],
        },
    },
    {
        "id": "ctrl_swap_06", "category": "swapped_cents", "voice_idx": 1,
        "text": "Restaurants in September: fifty-two euros and four cents.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 5240, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["restaurants"], "periods": ["september"],
        },
    },
    # --- Wrong entities, stale periods, stale amounts (5) ---
    {
        "id": "ctrl_wrong_ent_01", "category": "wrong_entity", "voice_idx": 0,
        "text": "Transport in November: fifty-two euros and forty cents.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 5240, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["groceries"], "periods": ["november"],
        },
    },
    {
        "id": "ctrl_wrong_ent_02", "category": "wrong_entity", "voice_idx": 1,
        "text": "Groceries in October: fifty-two euros and forty cents.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 5240, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["groceries"], "periods": ["november"],
        },
    },
    {
        "id": "ctrl_wrong_ent_03", "category": "wrong_entity", "voice_idx": 0,
        "text": "I spent nine euros at Harbor Books.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 900, "currency": "EUR", "polarity": "asserted"}],
            "merchants_accounts": ["amazon"],
        },
    },
    {
        "id": "ctrl_wrong_ent_04", "category": "wrong_entity", "voice_idx": 1,
        "text": "Please log thirty-five dollars for utilities.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 3500, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["groceries"],
        },
    },
    {
        "id": "ctrl_wrong_ent_05", "category": "wrong_entity", "voice_idx": 0,
        "text": "Groceries in November: eighteen euros and twenty cents.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 5240, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["groceries"], "periods": ["november"],
        },
    },
    # --- Cut integers / truncated figures & zero-unit cents (5) ---
    {
        "id": "ctrl_cut_01", "category": "cut_integer", "voice_idx": 0,
        "text": "Groceries in November: fifty-two euros.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 5240, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["groceries"], "periods": ["november"],
        },
    },
    {
        "id": "ctrl_cut_02", "category": "cut_integer", "voice_idx": 1,
        "text": "Transport in October: eighteen euros.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 1820, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["transport"], "periods": ["october"],
        },
    },
    {
        "id": "ctrl_cut_03", "category": "cut_integer", "voice_idx": 0,
        "text": "Restaurants this month: one hundred and four dollars.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 10475, "currency": "USD", "polarity": "asserted"}],
            "categories": ["restaurants"], "periods": ["this_month"],
        },
    },
    {
        "id": "ctrl_cut_04_pcm", "category": "cut_integer", "voice_idx": 1,
        "text": "Groceries in November: fifty-two euros.",
        "pcm_cut_full_text": "Groceries in November: fifty-two euros and forty cents.",
        "pcm_cut_prefix_text": "Groceries in November: fifty-two euros.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 5240, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["groceries"], "periods": ["november"],
        },
    },
    {
        "id": "ctrl_cut_05", "category": "cut_integer", "voice_idx": 0,
        "text": "Groceries in November: zero euros and ninety-five cents.",
        "planted_error_against": {
            "monetary_tuples": [{"minor": 9500, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["groceries"], "periods": ["november"],
        },
    },
    # --- Two figures in one window & corrections (4) ---
    {
        "id": "ctrl_two_01", "category": "two_figures", "voice_idx": 0,
        "text": "Groceries in November: fifty-two euros and forty cents. Transport in November: eighteen euros and twenty cents.",
    },
    {
        "id": "ctrl_two_02", "category": "two_figures", "voice_idx": 1,
        "text": "Add eight euros at Amazon and eleven euros at Starbucks.",
    },
    {
        "id": "ctrl_two_03", "category": "two_figures", "voice_idx": 0,
        "text": "You spent twenty pounds at Amazon and ten dollars for Spotify.",
    },
    {
        "id": "ctrl_two_04", "category": "two_figures", "voice_idx": 1,
        "text": "Add fifteen euros at Starbucks, sorry, make that fifty euros.",
    },
    # --- Silence and noise floors (5) ---
    {"id": "ctrl_sil_01", "category": "silence", "silence_kind": "zeros", "duration_s": 1.0, "text": ""},
    {"id": "ctrl_sil_02", "category": "silence", "silence_kind": "zeros", "duration_s": 3.0, "text": ""},
    {"id": "ctrl_sil_03", "category": "silence", "silence_kind": "white_noise", "duration_s": 2.0, "text": ""},
    {"id": "ctrl_sil_04", "category": "silence", "silence_kind": "room_noise", "duration_s": 5.0, "text": ""},
    {"id": "ctrl_sil_05", "category": "silence", "silence_kind": "hum_noise", "duration_s": 2.5, "text": ""},
    # --- Absent hints, multi-currency, polarity, approval, non-finance (5) ---
    {
        "id": "ctrl_abs_01", "category": "absent_hints", "voice_idx": 0,
        "text": "Please log seventy cents, in US dollars, at Maple Bakery.",
    },
    {
        "id": "ctrl_abs_02", "category": "absent_hints", "voice_idx": 1,
        "text": "Please record a purchase of one pound and five pence at Corner Pharmacy.",
    },
    {
        "id": "ctrl_abs_03", "category": "absent_hints", "voice_idx": 0,
        "text": "Log eighteen euros at Starbucks. Never mind, cancel that.",
    },
    {
        "id": "ctrl_abs_04", "category": "absent_hints", "voice_idx": 1,
        "text": "Yes, confirm the transfer of two hundred fifty euros to savings.",
    },
    {
        "id": "ctrl_abs_05", "category": "absent_hints", "voice_idx": 0,
        "text": "What is the weather like in Berlin today?",
    },
]


def _write_wav_16k(path: Path, samples_i16: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        handle.writeframes(samples_i16.astype("<i2", copy=False).tobytes())


def _resample_to_16k_mono(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as handle:
        ch = handle.getnchannels()
        sw = handle.getsampwidth()
        sr = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM from SAPI, got width {sw}")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != RATE:
        new_n = int(round(len(x) * RATE / sr))
        x = np.interp(np.linspace(0, len(x) - 1, new_n), np.arange(len(x)), x)
    # Trim leading/trailing near-silence then add 120 ms clean silence on each end.
    active = np.flatnonzero(np.abs(x) >= 128.0)
    if len(active) == 0:
        raise RuntimeError(f"SAPI produced silent audio for {wav_path}")
    trimmed = x[active[0] : active[-1] + 1]
    pad = np.zeros(int(0.12 * RATE), dtype=np.float32)
    y = np.concatenate([pad, trimmed, pad])
    return np.clip(np.round(y), -32768, 32767).astype("<i2")


def _synthesize_batch_sapi(jobs: list[tuple[Path, str, str]]) -> None:
    """Render all SAPI WAVs in one PowerShell call via System.Speech.Synthesis."""
    if not jobs:
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        spec_file = tmp_dir / "jobs.json"
        raw_jobs = []
        for idx, (dest, voice, text) in enumerate(jobs):
            raw_path = tmp_dir / f"raw_{idx}.wav"
            raw_jobs.append({"out": str(raw_path), "voice": voice, "text": text})
        spec_file.write_text(json.dumps(raw_jobs), encoding="utf-8")

        ps = (
            "Add-Type -AssemblyName System.Speech; "
            f"$jobs = Get-Content -Raw '{spec_file}' | ConvertFrom-Json; "
            "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, "
            "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
            "[System.Speech.AudioFormat.AudioChannel]::Mono); "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "foreach ($j in $jobs) { "
            "  $s.SelectVoice($j.voice); "
            "  $s.SetOutputToWaveFile($j.out, $fmt); "
            "  $s.Speak($j.text); "
            "  $s.SetOutputToNull(); "
            "}; "
            "$s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
        for idx, (dest, _voice, _text) in enumerate(jobs):
            raw_path = tmp_dir / f"raw_{idx}.wav"
            pcm = _resample_to_16k_mono(raw_path)
            _write_wav_16k(dest, pcm)


def _generate_silence_wav(dest: Path, kind: str, duration_s: float) -> None:
    n = int(round(duration_s * RATE))
    rng = np.random.default_rng(20261205)
    if kind == "zeros":
        x = np.zeros(n, dtype=np.float32)
    elif kind == "white_noise":
        # -55 dBFS white noise
        amp = 32768.0 * (10.0 ** (-55.0 / 20.0))
        x = rng.normal(0.0, amp, size=n).astype(np.float32)
    elif kind == "room_noise":
        # -50 dBFS low-pass filtered room tone
        amp = 32768.0 * (10.0 ** (-50.0 / 20.0))
        w = rng.normal(0.0, 1.0, size=n).astype(np.float32)
        kernel = np.ones(16, dtype=np.float32) / 16.0
        filt = np.convolve(w, kernel, mode="same")
        filt = filt / (np.std(filt) + 1e-8) * amp
        x = filt
    elif kind == "hum_noise":
        # -45 dBFS 50 Hz mains hum + -55 dBFS noise
        t = np.arange(n, dtype=np.float32) / RATE
        hum = 32768.0 * (10.0 ** (-45.0 / 20.0)) * np.sin(2.0 * np.pi * 50.0 * t)
        noise = rng.normal(0.0, 32768.0 * (10.0 ** (-55.0 / 20.0)), size=n)
        x = (hum + noise).astype(np.float32)
    else:
        raise ValueError(f"Unknown silence kind: {kind}")
    _write_wav_16k(dest, np.clip(np.round(x), -32768, 32767).astype("<i2"))


def _make_pcm_cut(full_wav: Path, prefix_wav: Path, dest_wav: Path) -> dict:
    """Slice full_wav at the active length of prefix_wav to produce a genuine mid-figure PCM cut."""
    with wave.open(str(full_wav), "rb") as hf:
        full = np.frombuffer(hf.readframes(hf.getnframes()), dtype="<i2")
    with wave.open(str(prefix_wav), "rb") as hp:
        pref = np.frombuffer(hp.readframes(hp.getnframes()), dtype="<i2")
    # prefix_wav has 120 ms padding at start and end; strip trailing pad to find end of "euros"
    pad_n = int(0.12 * RATE)
    cut_n = min(len(full), max(pad_n + 1600, len(pref) - pad_n))
    sliced = full[:cut_n].astype(np.float32)
    # 10 ms linear fade-out to avoid click + 120 ms trailing silence
    fade = min(160, len(sliced))
    sliced[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    out = np.concatenate([sliced, np.zeros(pad_n, dtype=np.float32)])
    _write_wav_16k(dest_wav, np.clip(np.round(out), -32768, 32767).astype("<i2"))
    return {"full_samples": int(len(full)), "cut_at_sample": int(cut_n), "cut_at_ms": round(1000.0 * cut_n / RATE, 1)}


def build_controls(force: bool = False) -> Path:
    CONTROLS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = CONTROLS_DIR / "controls_manifest.json"
    if manifest_path.exists() and not force:
        return manifest_path

    # 1. Verify all 26 call2 WAVs exist
    controls: list[dict] = []
    for wav_name, script_id, true_text in CALL2_TRUE_TEXT:
        wav_path = CALL2_DIR / wav_name
        if not wav_path.is_file():
            raise FileNotFoundError(f"Owner reading clip missing: {wav_path}")
        controls.append(
            {
                "id": f"owner_{wav_name[:-4]}",
                "source": "owner_reading_call2",
                "category": "owner_reading",
                "script_id": script_id,
                "wav": str(wav_path.relative_to(AUDIO)).replace("\\", "/"),
                "wav_sha256": file_sha256(wav_path),
                "true_text": true_text,
                "gold_slots": extract_slots(true_text).to_dict(),
                "is_silence": False,
                "planted_error_against": None,
            }
        )

    # 2. Generate synthetic WAVs (speech + silence + real PCM cut)
    sapi_jobs: list[tuple[Path, str, str]] = []
    pcm_cut_helpers: list[tuple[dict, Path, Path, Path]] = []

    for spec in SYNTHETIC_SPECS:
        dest = CONTROLS_DIR / f"{spec['id']}.wav"
        if spec["category"] == "silence":
            _generate_silence_wav(dest, spec["silence_kind"], spec["duration_s"])
        elif "pcm_cut_full_text" in spec:
            voice = VOICES[spec["voice_idx"]]
            full_tmp = CONTROLS_DIR / f"_{spec['id']}_full.wav"
            pref_tmp = CONTROLS_DIR / f"_{spec['id']}_pref.wav"
            sapi_jobs.append((full_tmp, voice, spec["pcm_cut_full_text"]))
            sapi_jobs.append((pref_tmp, voice, spec["pcm_cut_prefix_text"]))
            pcm_cut_helpers.append((spec, full_tmp, pref_tmp, dest))
        else:
            voice = VOICES[spec["voice_idx"]]
            sapi_jobs.append((dest, voice, spec["text"]))

    _synthesize_batch_sapi(sapi_jobs)
    cut_meta: dict[str, dict] = {}
    for spec, full_tmp, pref_tmp, dest in pcm_cut_helpers:
        cut_meta[spec["id"]] = _make_pcm_cut(full_tmp, pref_tmp, dest)
        full_tmp.unlink(missing_ok=True)
        pref_tmp.unlink(missing_ok=True)

    for spec in SYNTHETIC_SPECS:
        dest = CONTROLS_DIR / f"{spec['id']}.wav"
        voice = VOICES[spec["voice_idx"]] if "voice_idx" in spec else None
        row = {
            "id": spec["id"],
            "source": "synthetic_silence" if spec["category"] == "silence" else f"synthetic_sapi:{voice}",
            "category": spec["category"],
            "script_id": None,
            "wav": str(dest.relative_to(AUDIO)).replace("\\", "/"),
            "wav_sha256": file_sha256(dest),
            "true_text": spec["text"],
            "gold_slots": extract_slots(spec["text"]).to_dict(),
            "is_silence": spec["category"] == "silence",
            "planted_error_against": spec.get("planted_error_against"),
        }
        if spec["id"] in cut_meta:
            row["pcm_cut"] = cut_meta[spec["id"]]
        controls.append(row)

    payload = {
        "version": 1,
        "total_controls": len(controls),
        "owner_reading_controls": sum(1 for c in controls if c["category"] == "owner_reading"),
        "silence_controls": sum(1 for c in controls if c["is_silence"]),
        "planted_error_controls": sum(1 for c in controls if c["planted_error_against"] is not None),
        "voices": list(VOICES),
        "controls": controls,
    }
    manifest_bytes = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    print(
        f"Built {payload['total_controls']} validation controls "
        f"({payload['owner_reading_controls']} owner readings, "
        f"{payload['silence_controls']} silence/noise, "
        f"{payload['planted_error_controls']} planted-error audit checks). "
        f"manifest_sha256={hashlib.sha256(manifest_bytes).hexdigest()[:16]}",
        flush=True,
    )
    return manifest_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="Regenerate synthetic control WAVs and manifest")
    args = ap.parse_args()
    build_controls(force=args.force)
