# expQ · An 88k-parameter interruption controller

**Keep both channels and the 80 ms decision. Distil the entire path.** A late STOP lets a stale answer keep playing. At two CPU threads the encoder alone took 51 ms p95. A small GRU with explicit playback-delay cues took **1.08 ms p95** untrained. Its deciding test is whether it hears a quiet correction through echo and lets “mm-hmm” pass.

## Where the deadline goes

Four 20 ms callbacks supply one 1,280-sample pair. The shared 12 × 512 encoder batches both channels, producing four 40 ms tokens in total. The 12 × 768 controller projects and sums both channels into one token. Dense layers require ~155M and ~89M multiply-accumulates respectively. Each step can stream ~511 MB of distinct fp32 weights. Both KV caches allocate their full shapes on first use (249 past tokens/channel and 374 for the controller, 10 and 30 s windows). Concatenating and rereading ~50 MiB of cache recurs every step. Long-call lag accumulates in the worker queue. [LOG 39](../../LOG.md#39-the-controller-in-the-live-call-first-software-replays-2026-12-01)

| CPU synthetic timing, ms | Encoder p50 / p95 | Controller p50 / p95 | Combined p50 / p95 | Host CPU |
|---|---:|---:|---:|---:|
| Head, 1 thread | 63 / 125 | 62 / 155 | 127 / 285 | 91% |
| Head, 2 threads | 30 / 51 | 33 / 57 | 64 / 105 | 72% |
| Untrained student, 1 thread | | | 0.53 / 1.08 | 49% |

Windows 11, i5-12450HX, torch 2.15.0+cpu, expP run 2 active. Loads differed between runs. Nemotron also needs four threads. LOG 39 measured worker calls of up to eight frames, reaching 772 ms p95.

| Candidate | Expected speed and cost | Risk to caller behavior |
|---|---|---|
| Keep encoder, tiny head | ≤~2× at two threads. Easy accuracy control. | Preserves acoustic representation. |
| Halve both stacks / shorten KV | Up to ~2× on block work. Shorter windows save cache traffic. Medium effort. | Removing layers needs retraining. A ring cache retains context. |
| Dynamic / static int8 | ~4× smaller dense weights, estimated 1–3× wall speed. Low / medium effort. | Check STOP crossings. Calibrate static on quiet echo and double-talk from train only. Keep mel and softmax fp32. |
| ONNX Runtime / torch.compile | Estimate 1–1.5× from fusion. Medium effort, fixed state and warm-up. | Check chunk parity and numerical drift. |
| Precompute playback / 160 ms batches | At most half the encoder arithmetic saved / ~1.7× throughput measured (61 vs 52 ms per call). Medium / low effort. | Playback state must follow silence, cuts and resumes. Batching adds up to 80 ms to STOP delivery. |
| Replace both stacks on causal mel | GRU timed above. Alternatives are a 4 × 128 transformer (~0.8M) or six width-64 dilated conv blocks (<0.2M). Target <5 ms warm. Medium effort. | All relearn echo rejection. Transformer retains richer context, conv has finite history. |
| GPU fp32 head | 24 ms median, **41 ms p95**, ~595 MiB in LOG 34. Medium integration effort. | Same weights. Include transfers and contention in replay. |

## Student and teacher

Keep RightNow’s causal 128-bin mel, 10 ms hop and 240-sample tail. Project each hop to 32 features, sharing weights. Stack eight hops/channel and append 17 correlations comparing the mic’s last 80 ms with playback delayed 0–160 ms in 10 ms steps, using mean-centred, normalized 16-band envelopes. Project 529→64, then two 64-wide GRU layers and four logits. Total 88,228 parameters (~345 KiB fp32 plus mel bank). Feed actual played PCM continuously. Compare with lag features zeroed and with shuffled playback to detect shortcuts.

Use expP `head` as teacher. Released weights anchor the echo margin. Substitute run 2 only if it passes its existing promotion rule and matches head on the dev and SAPI gates below. Cache four causal logits/frame on deterministic expP 12 s train mixtures (35/30/35% floor/backchannel/no caller). Pair the same echo with and without a caller. Vary rooms, clipping, nasal backchannels and delays beyond 160 ms. For fresh evaluation, assign each contributor, source utterance and scenario family wholly to one split. Reserve SAPI for evaluation. Combine equal parts temperature-2 KL (scaled by 4) and hard-label cross-entropy (WAIT weight 0.5). Honor expP’s onset/post-STOP masks. START has only a soft target.

## Decision and budget

Freeze threshold 0.5 and one-frame persistence. Reuse expP `score()` and `rightnow.overlap()` through a student probability adapter. Check offline/streaming parity, backlog chunks and a 10-minute repeated call. Select checkpoints on the fixed 480-episode dev set (seed 12345) by expP’s head objective. Among dev-qualified exports lock the smallest, breaking ties by loaded timing on separate calibration calls, before SAPI and scored replay.

| Gate | Required result |
|---|---|
| Dev, 160/kind | ≥150 floor catches by 700 ms (head 152), ≥60 backchannels through, median catch ≤246 ms (head 206). Early floor/backchannel stops ≤1/2, no-caller stops ≤6. LOG 38’s 150/160 and 116 ms are historical only. Keep that test speaker closed. |
| Synthetic SAPI probe | Zero echo-only and pre-onset stops in every cell. ≥30/48 backchannels through without echo. Elsewhere allow one fewer talk-through or catch per cell, including ≥44/48 clean and ≥24/48 at −20 dB for floor-takes. Median catch ≤head +80 ms. Require zero stops in 300 fresh echo-only episodes and ≥head −2 percentage points recall on matched double-talk. |
| Timed financial replay | Alternate head/student on expJ `live_call.py replay --overlap --asr nemotron --controller head --controller-threads 2` (swap adapter). Four backchannels × no echo/−30 dB × five repeats under matched ASR/background load. Preserve seven passing LOG 39 cells in ≥4/5 runs each, ≥35/40 overall. Per-run p95 worker time <30 ms at ≤2 threads, capture-to-decision p95 <80 ms, successful cuts ≤700 ms. Zero wrong/stale amounts, no increase in missed requests, p95 time from request end to completed replacement figure ≤head +80 ms. Score rendered PCM separately because overlap replay bypasses the amount audit. |

A synthetic pass earns a fresh, family-disjoint device capture with real speaker-to-mic echo and labeled human overlaps. Before deployment, independently score zero echo-only cuts and the same paired catch, talk-through and timing margins.

**GPU queue, after expP.** Budget 2 h to label up to 32k train mixtures (time 256 first), 4 h GRU plus lag ablation, 3 h half-width GRU and hard-label control, 4 h transformer if GRU misses quality, 2 h second seed/export checks, 1 h GPU head replay. Total cap **16 GPU-hours**. Store audio, logits, split manifests, weights, fingerprints and failed-run receipts under `audio/`. [Queue protocol](../../gpu-queue/README.md)

**Recent evidence.** A 432k-parameter residual echo suppressor with delay alignment motivates the delay bank and shifted-reference test. Frame-level backchannel prediction found English sensitive to prosody and silence, supporting 10 ms features. Smart Turn v3 demonstrates compact int8 inference for mono end-of-turn prediction. Its benchmark does not measure echo-conditioned STOP. [Jiang & Tian, Aug 2025](https://arxiv.org/html/2508.07561v1) · [Inoue et al., Feb 2026](https://aclanthology.org/2026.iwsds-1.23/) · [Smart Turn v3, Sep 2025](https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/)

<details>
<summary>Reproduce the two CPU timings from the repository root</summary>

Code revision `e84b1b17`, RightNow `559402811c93894cdf7f4ddcebf7f5061bc61daa`. SHA-256 prefixes: encoder `8be66a92e105`, released controller `b3db116d71d6`, head `61427ee24a59`. Head used five warm-ups then 32 timed silent steps per setting. Student used 20 warm-ups then 500 repetitions of seeded noise. Percentages include the probe. Run each Python block in its own CPU process:

```powershell
$proposal = Get-Content -Raw research/voice-duplex/experiments/expQ-controller-distill/PROPOSAL-astra.md
foreach ($block in [regex]::Matches($proposal, '(?ms)^```python\r?\n(.*?)^```')) {
    $block.Groups[1].Value | audio/experiments/expM/venv/Scripts/python.exe -B -
}
```

```python
import sys, torch, psutil, numpy as np
from pathlib import Path
from time import perf_counter as clock
r=Path('audio/experiments/expM/hf/RightNowAI-duplex-v0')
sys.path.insert(0,str(r))
from controller.encoder.student import load_student
from controller.model.model import load_controller
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
e=load_student(r/'checkpoints/encoder.safetensors')
c=load_controller(r/'checkpoints/controller.safetensors')
c.load_state_dict(torch.load('audio/experiments/expP/runs/20261130T202415Z/head/best.pt',map_location='cpu',weights_only=True))
x=torch.zeros(2,1280)
with torch.inference_mode():
    for n in (1,2):
        torch.set_num_threads(n)
        es=e.init_state(2,'cpu')
        cs=c.init_state()
        rows=[]
        psutil.cpu_percent()
        for i in range(37):
            if i==5: psutil.cpu_percent()
            a=clock()
            f,es=e.step(x,es)
            b=clock()
            y,cs=c.step(f[:1],f[1:],cs)
            y.softmax(-1)
            d=clock()
            if i>=5: rows.append([b-a,d-b,d-a])
        print(n,np.round(1000*np.percentile(rows,[50,95],axis=0),1),'host CPU%',psutil.cpu_percent(),flush=True)
```

```python
import sys, torch, psutil, numpy as np
from pathlib import Path
from time import perf_counter as clock
r=Path('audio/experiments/expM/hf/RightNowAI-duplex-v0')
sys.path.insert(0,str(r))
from controller.encoder.student import load_student
from torch import nn
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(2026)
mel=load_student(r/'checkpoints/encoder.safetensors').mel
proj=nn.Linear(128,32)
mix=nn.Linear(529,64)
gru=nn.GRU(64,64,2)
head=nn.Linear(64,4)
print('parameters',sum(p.numel() for m in (proj,mix,gru,head) for p in m.parameters()))
x=torch.randn(2,1280)*.05
xh=torch.zeros(16,16)
def norm(z):
    z=z-z.mean(dim=-2,keepdim=True)
    return z.flatten(-2)/z.flatten(-2).norm(dim=-1,keepdim=True).clamp_min(1.e-6)
with torch.inference_mode():
    h=torch.zeros(2,1,64)
    tail=None
    rows=[]
    for i in range(520):
        if i==20: psutil.cpu_percent()
        a=clock()
        s,tail=mel(x,tail)
        coarse=s.reshape(2,8,16,8).mean(-1)
        own=torch.cat((xh,coarse[1]),dim=0)
        xh=own[-16:]
        pairs=own.unfold(0,8,1).transpose(1,2)
        corr=norm(pairs)@norm(coarse[0])
        v=torch.cat((proj(s).relu().flatten(),corr))
        y,h=gru(mix(v).relu().view(1,1,64),h)
        head(y).softmax(-1)
        if i>=20: rows.append(clock()-a)
    print('one thread ms p50/p95',np.round(np.percentile(rows,[50,95])*1e3,2),'host CPU%',psutil.cpu_percent())
```

</details>
