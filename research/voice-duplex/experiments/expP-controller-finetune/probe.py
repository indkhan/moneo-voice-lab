"""Score each arm's selected controller on the fixed expM SAPI overlap probe (new voices, never trained on).

Runs expM's rightnow.overlap() unchanged with the controller weights swapped. Writes aggregate counts only to
research/.../expP-controller-finetune/results.json. Usage: probe.py <run id>
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TURN = HERE.parent / "expM-model-candidates" / "turn-taking"
sys.path.insert(0, str(TURN))
import rightnow  # noqa: E402  (imports expM's common, not expP's)
import torch  # noqa: E402


def main():
    run = sys.argv[1]
    runs = rightnow.common.ROOT / "audio" / "experiments" / "expP" / "runs" / run
    results_path = HERE / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    entry = results.setdefault(run, {})
    for arm in ("frozen", "head", "full"):
        d = runs / arm
        if not (d / "receipt.json").exists():
            continue
        receipt = json.loads((d / "receipt.json").read_text())
        rn = rightnow.RightNow(4)
        if (d / "best.pt").exists():
            rn.ctl.load_state_dict(torch.load(d / "best.pt", map_location="cpu", weights_only=True))
        rn.ctl.eval()
        probe = rightnow.overlap(rn)
        keep = {k: {p: v[p] for p in ("rightnow_stop_thr0.5_persist1", "rightnow_stop_thr0.7_persist1", "naive_energy_gt200ms")}
                for k, v in probe["results"].items()}
        entry[arm] = dict(dev=receipt.get("best", receipt.get("final")), steps=receipt.get("steps"), minutes=receipt.get("minutes"),
                          peak_gpu_mb=receipt.get("peak_gpu_mb"), code=receipt.get("code"), git=receipt.get("git"),
                          sapi_probe=keep, sapi_by_utterance=probe["by_utterance_thr0_5"],
                          sapi_echo_only_max_stop=probe["echo_only_max_stop_probability"])
        results_path.write_text(json.dumps(results, indent=2))
        s = keep["no-echo|user0dB"]["rightnow_stop_thr0.5_persist1"]
        print(arm, "SAPI no-echo floor", s["floor_caught"], "bc talked through", s["backchannel_talked_through"],
              "echo false", s["echo_only_false_stops"], flush=True)


if __name__ == "__main__":
    main()
