"""Lock exactly one dev-qualified export before opening downstream diagnostics. Run with expJ Python."""
import json
import subprocess
import sys

from q_paths import J, RUN, receipt, save_json, sha


def main():
    out = RUN / "lock.json"
    if out.exists():
        print("Existing lock retained")
        return
    fit = json.loads((RUN / "fit" / "receipt.json").read_text())
    eligible = {k: v for k, v in fit["arms"].items() if v["qualified"]}
    timing = {}
    winner = None
    if eligible:
        size = min(v["parameters"] for v in eligible.values())
        tied = sorted(k for k, v in eligible.items() if v["parameters"] == size)
        if len(tied) > 1:
            for arm in tied:
                p95 = []
                for i, echo in enumerate(([], ["--echo-db", "-30"])):
                    path = RUN / "fit" / f"{arm}.pt"
                    args = [sys.executable, "-B", str(J / "live_call.py"), "replay", "--overlap", "--asr", "nemotron",
                            "--controller", f"student:{path}", "--controller-threads", "2", "--backchannel", "I see.", *echo]
                    log = RUN / f"calibration-{arm}-{i}.log"
                    with log.open("w", encoding="utf-8") as stream:
                        subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, timeout=160)
                    events = [json.loads(line) for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                              if line.startswith('{"event": "overlap_replay_')]
                    if len(events) != 1 or not events[0]["controller"]["steps"]:
                        raise RuntimeError(f"Missing timing in {log.name}")
                    p95.append(events[0]["controller"]["step_ms_p95"])
                timing[arm] = p95
        winner = min(tied, key=lambda a: (max(timing.get(a, [0.])), a))
        if sha(RUN / "fit" / f"{winner}.pt") != fit["arms"][winner]["sha"]:
            raise RuntimeError("Export fingerprint changed since training")
    save_json(out, dict(**receipt(), arm=winner, sha=eligible[winner]["sha"] if winner else None,
                        eligible=list(eligible), tie_calibration=timing))
    print("locked" if winner else "no dev-qualified export", winner or "")


if __name__ == "__main__":
    main()
