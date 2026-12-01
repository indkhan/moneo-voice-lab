"""Record real speaker-to-microphone echo of assistant speech on this laptop, for controller training and tests.

The Realtek microphone array's Windows capture path is not a fixed linear echo path (the sweep in expJ/echo_ir.py
gave uncorrelated repeats), so instead of an impulse response this records what the microphone actually captures
while the assistant's own Phonon answers play. Each pair is (clean own channel, captured microphone) on one sample
clock, from the same WASAPI duplex stream the live call uses. One clip per voice: 20 training voices, 5 dev voices.

Run with the expJ venv (PyAudioWPatch, scipy). Keep the room quiet (~4 min). Saves only under the ignored
audio/experiments/echo/. Usage: python echo_pairs.py [--input-device N] [--output-device N]
"""
import argparse
import json
import sys
import threading
from datetime import datetime, timezone
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

GAP_S, NOISE_S = 1.5, 4.0


def main():
    import pyaudiowpatch as pa

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-device", type=int)
    ap.add_argument("--output-device", type=int)
    args = ap.parse_args()
    tts = np.load(C.PRIVATE / "tts.npz")
    picks = []
    for v in C.EN_VOICES:
        k = sorted(k for k in tts.files if k.startswith(f"assistant|{v}|"))[0]
        picks.append((v, tts[k].astype(np.float32)))

    with pa.PyAudio() as driver:
        host = driver.get_host_api_info_by_type(pa.paWASAPI)
        inp = driver.get_device_info_by_index(host["defaultInputDevice"] if args.input_device is None else args.input_device)
        out = driver.get_device_info_by_index(host["defaultOutputDevice"] if args.output_device is None else args.output_device)
        rate = int(out["defaultSampleRate"])
        g = gcd(rate, C.RATE)
        up = lambda x: resample_poly(x, rate // g, C.RATE // g).astype(np.float32)
        parts, spans, t = [np.zeros(int(NOISE_S * rate), np.float32)], [], int(NOISE_S * rate)
        for v, x in picks:
            y = up(x / max(1e-6, np.abs(x).max()) * 0.5)  # -6 dBFS peak, as a reply would play
            spans.append((v, t, t + len(y)))
            parts += [y, np.zeros(int(GAP_S * rate), np.float32)]
            t += len(y) + int(GAP_S * rate)
        play = np.concatenate(parts)
        rec = np.zeros(len(play), np.float32)
        pos, done = [0], threading.Event()

        def duplex(data, frames, _times, _flags):
            i = pos[0]
            n = max(0, min(frames, len(play) - i))
            rec[i:i + n] = np.frombuffer(data, "<i2")[:n].astype(np.float32) / 32768
            chunk = np.zeros(frames, np.float32)
            chunk[:n] = play[i:i + n]
            pos[0] += frames
            if pos[0] >= len(play):
                done.set()
                return (chunk * 32767).astype("<i2").tobytes(), pa.paComplete
            return (chunk * 32767).astype("<i2").tobytes(), pa.paContinue

        print(f"Playing {len(picks)} answers on '{out['name']}', recording '{inp['name']}'. Stay quiet for "
              f"{len(play) / rate:.0f} s...", flush=True)
        stream = driver.open(format=pa.paInt16, channels=1, rate=rate, frames_per_buffer=rate // 50, input=True,
                             input_device_index=inp["index"], output=True, output_device_index=out["index"],
                             stream_callback=duplex)
        done.wait(len(play) / rate + 15)
        stream.stop_stream()
        stream.close()

    down = lambda x: resample_poly(x, C.RATE // g, rate // g).astype(np.float32)
    db = lambda x: round(float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)), 1)
    noise = rec[rate // 2: int(NOISE_S * rate) - rate // 4]
    pairs, rows = {}, []
    for v, a, b in spans:
        own, mic = down(play[a:b + int(GAP_S * rate)]), down(rec[a:b + int(GAP_S * rate)])
        lag = np.argmax(np.abs(np.correlate(mic[: 4 * C.RATE], own[: 3 * C.RATE], "valid"))) if len(mic) > 4 * C.RATE else 0
        pairs[f"own|{v}"], pairs[f"mic|{v}"] = own, mic
        n = min(len(own) - lag, len(mic) - lag)
        corr = float(np.corrcoef(own[:n], mic[lag:lag + n])[0, 1]) if n > C.RATE else None
        rows.append(dict(voice=v, split="dev" if v in C.DEV_VOICES else "train", own_dbfs=db(own), mic_dbfs=db(mic),
                         echo_re_own_db=round(db(mic) - db(own), 1), lag_ms=round(1000 * lag / C.RATE),
                         linear_corr=None if corr is None else round(corr, 3)))
    summary = dict(measured=datetime.now(timezone.utc).isoformat(timespec="seconds"), input=inp["name"], output=out["name"],
                   device_rate=rate, noise_floor_dbfs=db(noise), clips=rows,
                   echo_re_own_db_median=float(np.median([r["echo_re_own_db"] for r in rows])),
                   mic_clipped=bool(np.abs(rec).max() > 0.98))
    d = C.AUDIO / "experiments" / "echo" / ("pairs-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "pairs.npz", noise=down(noise), **pairs)
    (d / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=2, default=float))
    for r in rows:
        print(r)
    print("saved", d.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
