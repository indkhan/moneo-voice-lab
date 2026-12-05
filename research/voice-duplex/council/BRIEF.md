# Research council — brief (opened 2026-12-05)

Members: **Astra** (GPT-6.2 Astra), **Opus** (Claude Opus 5.5), **Neon** (Gemini 4 Neon). Chair: the main Claude session, which reads every round, checks claims against the repo, and runs further rounds until the plan holds up.

## Mandate
Take stock of where Moneo Voice Lab stands and decide where the research should go next. Plan as openly as you like: the current architecture, workstreams, incumbents and even parts of plan.md's framing may be changed if the evidence or a better idea justifies it. Nothing is sacred except the laptop baseline (i5-12450HX, RTX 3050 6 GB, Windows 11: the default call must run there in real time) and keeping private audio/derived data under `audio/`.

## Read first
- `plan.md` (goal, architecture, model philosophy)
- `research/voice-duplex/WORKSTREAMS.md` (W1–W7 status)
- `research/voice-duplex/LOG.md` (47 entries; recent ones 35–47 matter most)
- `research/voice-duplex/ROADMAP.md`, `architecture-review.md`, `gate-review.md`, `scheduling-audit.md`
- experiment READMEs under `research/voice-duplex/experiments/` as needed (expJ live call, expL session engine, expP/expQ controller, expM candidates)

## Ground rules for members
- Write only your own council file(s) named in your task, plus scratch under `audio/council/<your-name>/`. Do not edit other repo files, do not commit, do not push.
- You may run quick tests (CPU scripts, small probes) to check a claim. The GPU runs one job at a time: check `audio/gpu-queue/status.json` and keep any GPU use short (< 10 min) or describe the job instead of running it.
- Cite evidence as LOG numbers or `path:line`. Mark anything you did not verify as an assumption.
- Be concrete: each proposal names the caller-facing failure it fixes, the experiment that would decide it, its success criterion, cost on the laptop, and what would make us drop it.
