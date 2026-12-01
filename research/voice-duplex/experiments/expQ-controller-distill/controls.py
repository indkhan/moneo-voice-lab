"""Screen eight loaded expJ cells; keep the individual replay output private."""
import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

from q_paths import HEAD, J, RIGHTNOW, RUN, receipt, save_json, sha

WORDS = ("Okay.", "Right.", "Yeah.", "Mm-hmm.")


def host_ticks():
    ticks = [ctypes.c_ulonglong() for _ in range(3)]
    if not ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(x) for x in ticks)):
        raise ctypes.WinError()
    return ticks[0].value, ticks[1].value + ticks[2].value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", choices=("head-int8", "head-gpu", "head"))
    args = parser.parse_args()
    out = RUN / "controls" / args.control
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HOME=str(Path.home() / ".cache" / "huggingface"), PYTHONUTF8="1")
    rows = []
    info = receipt()
    info.update(weights=sha(HEAD), encoder=sha(RIGHTNOW / "checkpoints" / "encoder.safetensors"),
                controller_threads=2, asr_threads=4)
    for word in WORDS:
        for echo in (None, -30):
            cmd = [sys.executable, "-B", str(J / "live_call.py"), "replay", "--overlap", "--asr", "nemotron",
                   "--controller", args.control, "--controller-threads", "2", "--backchannel", word]
            if echo is not None:
                cmd += ["--echo-db", str(echo)]
            before = host_ticks()
            log = out / f"cell-{len(rows)}.log"
            with log.open("w", encoding="utf-8") as stream:
                try:
                    rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, timeout=160).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            after = host_ticks()
            events = [json.loads(line) for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                      if line.startswith('{"event":')]
            summary = next((e for e in events if e["event"].startswith("overlap_replay_")), None)
            row = dict(word=word, echo=echo, rc=rc, cpu_percent=round(100 * (1 - (after[0] - before[0]) /
                       max(1, after[1] - before[1])), 1), summary=summary)
            rows.append(row)
            save_json(out / "receipt.json", dict(**info, cells=rows))
            if summary is None:
                raise RuntimeError(f"No replay summary. Inspect {log.name} in the private control directory")
            print(args.control, word, echo, summary["event"], summary["controller"]["step_ms_p95"],
                  summary["controller"]["decision_lag_ms_p95"], row["cpu_percent"], flush=True)


if __name__ == "__main__":
    main()
