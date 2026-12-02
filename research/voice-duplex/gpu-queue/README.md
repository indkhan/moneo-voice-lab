# GPU queue

The laptop GPU (RTX 3050, 6 GB) runs one job at a time. Any session can add jobs to this queue. A detached runner works through them in order and keeps going after the session that added them ends. Long GPU time is fine: the owner has allowed runs of 20 hours or more.

```powershell
python -B research/voice-duplex/gpu-queue/enqueue.py my-job.json   # add a job (--front to go next)
powershell -File research/voice-duplex/gpu-queue/launch.ps1        # start the runner if it isn't running
Get-Content audio/gpu-queue/status.json                            # what is running and queued
```

A job is a JSON file with `name`, `why`, `expected_minutes`, and `steps`, a list of `{"cmd": [...]}` entries. A path starting with `@/` resolves against the repository root. Steps run in order, and a job stops at its first failed step. Logs go to `audio/gpu-queue/logs/<name>.log`. Finished jobs move to `done/` or `failed/` with timestamps. After a reboot, run `launch.ps1` again. The interrupted job then goes back to the front of the queue and restarts.

Rules:
- Freeze the protocol of the experiment a job runs, in its README, before you queue it.
- Don't start GPU work outside the queue. While a job is running, CPU timing measurements are noisy, so report the load.
- Each job writes its outputs under `audio/` and its aggregates into its own experiment folder. A session reads the results and writes the LOG entry; the queue only runs the jobs.

**Recovery.**
- The scheduled task `MoneoGpuQueue` runs `launch.ps1` every 10 minutes. If the runner has died, the task starts a new one, which requeues the interrupted job and resumes it at its first unfinished step. The interrupted step reruns from its start.
- Jobs run in their own process group without a console. On 2026-12-01 at 23:06 a console Ctrl+C reached the old `cmd.exe` wrapper and killed both the runner and expP run 2's first step, 81 minutes into training. That step was rerun, and its partial output is kept as `full-mix.interrupted-2306`.
- Remove the task with `Unregister-ScheduledTask MoneoGpuQueue`.
