"""Measure this laptop's speaker-to-microphone echo path through the same WASAPI duplex stream the live call uses.

Plays an exponential sine sweep three times (Farina method), records the microphone in the same callback, and
deconvolves the impulse response. Windows audio processing on the capture path is included, as in a live call.
Keep the room quiet while it runs (about 30 s). Saves only the impulse response and summary numbers, never the raw
recording, under the ignored audio/experiments/echo/<timestamp>/.

Usage: python echo_ir.py [--input-device N] [--output-device N] [--level-db -12]
"""

import argparse
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "audio" / "experiments" / "echo"
F0, F1, SWEEP_S, GAP_S, REPEATS, NOISE_S = 50.0, 7_500.0, 5.0, 2.0, 3, 4.0


def sweep(rate, level_db):
    t = np.arange(int(SWEEP_S * rate)) / rate
    k = np.log(F1 / F0)
    x = np.sin(2 * np.pi * F0 * SWEEP_S / k * (np.exp(t * k / SWEEP_S) - 1))
    fade = int(0.02 * rate)
    x[:fade] *= np.linspace(0, 1, fade)
    x[-fade:] *= np.linspace(1, 0, fade)
    inverse = x[::-1] * np.exp(-t * k / SWEEP_S)  # amplitude-compensated time reversal
    return (x * 10 ** (level_db / 20)).astype(np.float32), inverse.astype(np.float32)


def main():
    import pyaudiowpatch as pa

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-device", type=int)
    ap.add_argument("--output-device", type=int)
    ap.add_argument("--level-db", type=float, default=-12.0, help="sweep level in dBFS")
    args = ap.parse_args()

    with pa.PyAudio() as driver:
        host = driver.get_host_api_info_by_type(pa.paWASAPI)
        inp = driver.get_device_info_by_index(host["defaultInputDevice"] if args.input_device is None else args.input_device)
        out = driver.get_device_info_by_index(host["defaultOutputDevice"] if args.output_device is None else args.output_device)
        rate = int(out["defaultSampleRate"])
        x, inverse = sweep(rate, args.level_db)
        silence = np.zeros(int(GAP_S * rate), np.float32)
        play = np.concatenate([np.zeros(int(NOISE_S * rate), np.float32)] + [np.concatenate([x, silence])] * REPEATS)
        play = np.concatenate([np.zeros(rate // 2, np.float32), play, silence])
        rec = np.zeros(len(play), np.float32)
        pos = [0]
        done = threading.Event()
        frame = rate // 50

        def duplex(data, frames, _times, flags):
            i = pos[0]
            n = min(frames, len(play) - i)
            if n > 0:
                rec[i:i + n] = (np.frombuffer(data, "<i2")[:n].astype(np.float32) / 32768)
            chunk = np.zeros(frames, np.float32)
            chunk[:max(n, 0)] = play[i:i + max(n, 0)]
            pos[0] += frames
            if pos[0] >= len(play):
                done.set()
                return (chunk * 32767).astype("<i2").tobytes(), pa.paComplete
            return (chunk * 32767).astype("<i2").tobytes(), pa.paContinue

        print(f"Playing sweeps on '{out['name']}', recording '{inp['name']}' at {rate} Hz. Stay quiet for "
              f"{len(play) / rate:.0f} s...", flush=True)
        stream = driver.open(format=pa.paInt16, channels=1, rate=rate, frames_per_buffer=frame, input=True,
                             input_device_index=inp["index"], output=True, output_device_index=out["index"],
                             stream_callback=duplex)
        done.wait(len(play) / rate + 10)
        stream.stop_stream()
        stream.close()

    lead = rate // 2
    noise = rec[lead + rate // 4: lead + int(NOISE_S * rate) - rate // 4]
    noise_dbfs = 20 * np.log10(np.sqrt(np.mean(noise ** 2)) + 1e-12)
    start = lead + int(NOISE_S * rate)
    seg = int((SWEEP_S + GAP_S) * rate)
    irs, peak_mic = [], []
    for r in range(REPEATS):
        y = rec[start + r * seg: start + (r + 1) * seg]
        peak_mic.append(float(np.abs(y).max()))
        h = np.convolve(y, inverse)[len(inverse) - 1:]  # causal part: lag 0 = sweep start
        irs.append(h)
    # Calibrate: deconvolving the played sweep itself gives the response of a direct 1:1 path.
    ref = np.convolve(x, inverse)[len(inverse) - 1:]
    scale = 1.0 / np.abs(ref).max()
    irs = [h * scale for h in irs]
    h = np.mean(irs, 0)
    peak = int(np.argmax(np.abs(h[: int(0.5 * rate)])))
    first = max(0, peak - int(0.005 * rate))
    ir = h[first: first + int(0.4 * rate)]
    energy = np.cumsum(ir[::-1] ** 2)[::-1]
    edc = 10 * np.log10(energy / energy[0] + 1e-12)
    t20 = np.flatnonzero(edc <= -20)
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(rate, 16_000)
    ir16 = resample_poly(ir, 16_000 // g, rate // g).astype(np.float32)
    repeat_corr = float(np.corrcoef(irs[0][first: first + int(0.2 * rate)], irs[-1][first: first + int(0.2 * rate)])[0, 1])
    summary = dict(
        measured=datetime.now(timezone.utc).isoformat(timespec="seconds"), input=inp["name"], output=out["name"],
        device_rate=rate, sweep_level_dbfs=args.level_db, sweep_hz=[F0, F1], repeats=REPEATS,
        delay_ms=round(1_000 * peak / rate, 1),
        echo_gain_db=round(10 * np.log10(np.sum(ir ** 2) + 1e-12), 1),
        decay_20db_ms=round(1_000 * t20[0] / rate, 1) if len(t20) else None,
        mic_peak_during_sweep_dbfs=round(20 * np.log10(max(peak_mic) + 1e-12), 1),
        noise_floor_dbfs=round(float(noise_dbfs), 1),
        repeat_correlation=round(repeat_corr, 3),
        clipped=max(peak_mic) > 0.98,
    )
    d = OUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "ir.npz", ir16=ir16, ir_device=ir.astype(np.float32), rate=rate)
    (d / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    print("saved", d.relative_to(ROOT))


if __name__ == "__main__":
    main()
