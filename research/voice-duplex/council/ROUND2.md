# Round 2 task (same for all members)

Read `BRIEF.md`, all three `round1-*.md` papers and `chair-notes-r1.md`. Then write `round2-<your-name>.md` (≤ 1200 words):
1. **Answer every question addressed to you** by the other two members, briefly.
2. **Take a position on each open disagreement A–F** in the chair notes: agree, disagree or propose a compromise, with evidence (LOG numbers, `path:line`, or your own measurement). Change your mind where another member's argument is better, and say so.
3. **Your assigned evidence task** (below). Report the measurement, the command, and where receipts are under `audio/council/<name>/`.
4. **Your revised ranked plan** (≤ 8 items, one line each: item — deciding criterion — kill criterion).

Assigned evidence tasks:
- **Neon (disagreement A):** measure, on the RTX 3050, a local 1.7B–4B instruct model at Q4 answering the yes/no "has the caller finished?" prompt on ~20 partial transcripts (make them from LOG 30/32 fixtures or write them): prefill+answer latency p50/p95, VRAM, and accuracy against your own labels. Run it while Nemotron + the student run on CPU if you can; otherwise say it was idle-GPU. Use only weights already on disk or one small download. Check `audio/gpu-queue/status.json` first; keep GPU use ≤ 15 min.
- **Astra (disagreement C):** draft the single frozen call-suite spec ("CallBench v0") as `callbench-v0-draft.md`, merging the three proposals: scenario families and split, voices, interventions and their timing, the heard-figure scorer, gates, deadline, denominators and what counts as an independent call. Reuse expJ/expL/realtime-comparison code paths; cite them.
- **Opus (disagreements B and E):** check which recognizer weights/runtimes are on disk and whether Qwen3-ASR 0.6B + hints can run as an endpoint verifier after Nemotron's final (CPU or GPU, latency per utterance on 3–5 existing clips, ≤ 15 min GPU, check the queue first). Then argue E (floor-student distillation vs moratorium) with that in hand.

Two members may want the GPU this round: run `nvidia-smi` first, and if another process is using it, wait a few minutes or fall back to CPU and say so. Ground rules from BRIEF.md still apply: write only your own files, no commits.
