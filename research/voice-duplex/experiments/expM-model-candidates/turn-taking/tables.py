"""Print the README result tables from results.json."""
import json
from pathlib import Path

d = json.loads((Path(__file__).parent / "results.json").read_text())
R = d["endpointing"]["results"]
ROWS = ["energy_silence_360ms", "energy_silence_850ms", "silero_silence_360ms", "silero_silence_850ms",
        "sava_policy_T0.5_m0", "sava_policy_T0.7_m0", "sava_policy_T0.9_m0", "sava_policy_T0.97_m0",
        "sava_policy_T0.7_m200", "sava_policy_T0.7_m360", "sava_policy_T0.97_m200",
        "energy_silence160_AND_sava_turn0.7", "energy_silence360_AND_sava_turn0.7",
        "energy_silence160_AND_smartturn0.5", "energy_silence360_AND_smartturn0.5", "energy_silence160_AND_smartturn0.8",
        "energy_silence160_AND_lexical", "energy_silence360_AND_lexical",
        "energy_silence160_AND_sava_turn0.7_AND_lexical", "energy_silence160_AND_smartturn0.5_AND_lexical",
        "energy_silence160_AND_sava_turn0.7_AND_smartturn0.5"]


def f(x):
    return "-" if x is None else str(x)


for title, get in (("expF fixture (separately synthesized pieces)", lambda r: r),
                   ("Continuous-prosody fixture (one synthesis, split at the boundary)", lambda r: r["continuous_prosody"])):
    print(f"\n### {title}\n")
    print("| Config | Premature cuts /12 | Missed boundaries /12 | Missed phrases /48 | Boundary latency median (max) ms | Final latency median (max) ms | Forced finals |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for n in ROWS:
        r = get(R[n])
        print(f"| `{n}` | {r['premature_cuts']} | {r['missed_boundaries']} | {r['missed_phrases']} | "
              f"{f(r['boundary_latency_ms_median'])} ({f(r['boundary_latency_ms_max'])}) | "
              f"{f(r['final_latency_ms_median'])} ({f(r['final_latency_ms_max'])}) | {r['final_decisions_forced']} |")
    print("\nPer gap (premature cuts /4, missed boundaries /4, missed phrases /16):\n")
    print("| Config | 200 ms | 600 ms | 1200 ms |")
    print("| --- | --- | --- | --- |")
    for n in ROWS:
        g = get(R[n])["by_gap"]
        print(f"| `{n}` | " + " | ".join(f"{g[k]['premature_cuts']} / {g[k]['missed_boundaries']} / {g[k]['missed_phrases']}" for k in ("200", "600", "1200")) + " |")
print("\n", json.dumps(d["endpointing"]["cost"], indent=1))
B = d["backchannel"]["results"]
print("\n### backchannel\n")
print("| Mic condition | Policy | Floor-takes caught (<=700 ms) /48 | Median catch ms | Stopped before user spoke (floor) | Backchannels talked through /48 | Backchannels that stopped bot | Stopped before user spoke (bc) | Echo-only false stops /2 |")
print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for c, v in B.items():
    for n, m in v.items():
        if ("stop=1.0" in n and "persist1" in n) or "naive" in n:
            print(f"| {c} | {n.replace('pipecat_bc_stop=1.0_', 'pipecat ')} | {m['floor_caught']} ({m['floor_caught_within_700ms']}) | {f(m['time_to_catch_ms_median'])} | "
                  f"{m['floor_stopped_before_user_spoke']} | {m['backchannel_talked_through']} | {m['backchannel_stopped_bot']} | {m['backchannel_stopped_before_user_spoke']} | {m['echo_only_false_stops']} |")
