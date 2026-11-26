"""Replay early read-intent gates on the saved, rounded routing trace."""
import json
from pathlib import Path
from statistics import median

rows = json.loads(Path(__file__).with_name("e2e.json").read_text(encoding="utf-8"))
print("threshold consecutive correct_read_starts false_starts median_lead_ms")
for threshold in (0, 0.4, 0.6):
    for consecutive in (1, 2):
        leads = []
        false_starts = 0
        for row in rows:
            streak = 0
            for timestamp, route, score in row["route_trace"]:
                if timestamp >= row["speech_end"]:
                    break
                if route == "DELEGATE_READ" and score >= threshold:
                    streak += 1
                else:
                    streak = 0
                if streak == consecutive:
                    if row["label"] == "DELEGATE_READ":
                        leads.append(1000 * (row["speech_end"] - timestamp))
                    else:
                        false_starts += 1
                    break
        print(threshold, consecutive, len(leads), false_starts,
              round(median(leads)) if leads else "-")
