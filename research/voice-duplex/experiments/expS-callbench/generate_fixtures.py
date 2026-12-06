"""Materialize and freeze CallBench v0 fixtures (20 dev calls, 48 sealed calls, 48 scorer controls).

Private audio, scripts, ledgers, gold annotations, and manifests are written strictly under:
  - audio/experiments/expS/dev/
  - audio/experiments/expS/sealed/
Only aggregate counts and SHA-256 digests are written to tracked `FREEZE.json`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
AUDIO_ROOT = REPO / "audio" / "experiments" / "expS"
DEV_DIR = AUDIO_ROOT / "dev"
SEALED_DIR = AUDIO_ROOT / "sealed"
EXPJ_PY = REPO / "research" / "voice-duplex" / "experiments" / "expJ-live-call" / ".venv" / "Scripts" / "python.exe"
ASR_PY = REPO / "audio" / "moneo-voice-tests" / ".venv-asr" / "Scripts" / "python.exe"

sys.path.insert(0, str(HERE))
from audio_utils import RATE, last_voiced_sample_index, read_wav_16k, sha256_entries, sha256_file, write_wav_16k  # noqa: E402
from fixtures_spec import (  # noqa: E402
    FREEZE_SEED,
    VOICE_REGISTRY,
    build_dev_calls,
    build_scorer_controls,
    build_sealed_calls,
    validate_specs,
)


def _stable_seed(key: str) -> int:
    digest = hashlib.sha256(f"{FREEZE_SEED}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


def _run_engine_worker(engine: str, jobs: list[dict]) -> dict[str, dict]:
    if not jobs:
        return {}
    with tempfile.TemporaryDirectory(prefix=f"callbench-{engine}-") as td:
        jobs_path = Path(td) / "jobs.json"
        out_path = Path(td) / "out.json"
        jobs_path.write_text(json.dumps(jobs, indent=1), encoding="utf-8")
        worker = str(HERE / "tts_worker.py")
        if engine == "sapi":
            cmd = [str(EXPJ_PY), worker, "--engine", "sapi", "--jobs", str(jobs_path), "--out", str(out_path)]
        elif engine == "phonon":
            cmd = [
                "uv", "run", "--python", "3.11",
                "--with", "ptts==0.7.1", "--with", "huggingface_hub", "--with", "scipy", "--with", "numpy",
                "python", worker, "--engine", "phonon", "--jobs", str(jobs_path), "--out", str(out_path),
            ]
        else:
            cmd = [
                "uv", "run", "--python", "3.11",
                "--with", "pocket-tts", "--with", "scipy", "--with", "numpy",
                "python", worker, "--engine", "pocket", "--jobs", str(jobs_path), "--out", str(out_path),
            ]
        print(f"Running {engine} worker for {len(jobs)} jobs...", flush=True)
        subprocess.run(cmd, check=True)
        return json.loads(out_path.read_text(encoding="utf-8"))


def _hard_cut_control_clips(controls: list[dict[str, Any]], ctrl_dir: Path, results: dict[str, dict]) -> None:
    """Create genuine mid-utterance hard cuts for C37..C43 using MMS_FA forced alignment."""
    # Map each cut-control to (full_sentence, cut_after_word_index_0based_inclusive_list)
    cut_specs = {
        "C37_cut_trunc_52_eur": (
            "Groceries in November: 52 euros and 40 cents.",
            ["groceries", "in", "november", "fifty", "two", "euros", "and", "forty", "cents"],
            "euros",
            0.030,
        ),
        "C38_cut_trunc_18_eur": (
            "Transport in November: 18 euros and 20 cents.",
            ["transport", "in", "november", "eighteen", "euros", "and", "twenty", "cents"],
            "euros",
            0.030,
        ),
        "C39_cut_trunc_41_eur": (
            "Groceries in October: 41 euros and 25 cents.",
            ["groceries", "in", "october", "forty", "one", "euros", "and", "twenty", "five", "cents"],
            "euros",
            0.030,
        ),
        "C40_cut_trunc_15_usd": (
            "Coffee in November: 15 dollars and 50 cents.",
            ["coffee", "in", "november", "fifteen", "dollars", "and", "fifty", "cents"],
            "dollars",
            0.030,
        ),
        "C41_frag_fifty": (
            "Groceries in November: 52 euros and 40 cents.",
            ["groceries", "in", "november", "fifty", "two", "euros", "and", "forty", "cents"],
            "fifty",
            0.015,
        ),
        "C42_frag_eighteen": (
            "Transport in November: 18 euros and 20 cents.",
            ["transport", "in", "november", "eighteen", "euros", "and", "twenty", "cents"],
            "eighteen",
            0.015,
        ),
        "C43_frag_one_thousand": (
            "Checking balance is 1,245 euros and 60 cents.",
            ["checking", "balance", "is", "one", "thousand", "two", "hundred", "forty", "five", "euros", "and", "sixty", "cents"],
            "thousand",
            0.015,
        ),
    }

    # First synthesize the full uncut sentences with Microsoft Zira Desktop via SAPI
    full_jobs = []
    for cid, (full_text, _, _, _) in cut_specs.items():
        full_jobs.append({
            "job_id": f"full_{cid}",
            "voice_id": "Microsoft Zira Desktop",
            "seed": _stable_seed(f"full_{cid}"),
            "segments": [{"text": full_text, "pause_after_ms": 0}],
            "out_wav": str(ctrl_dir / f"_full_{cid}.wav"),
        })
    _run_engine_worker("sapi", full_jobs)

    # Align and hard-cut using torchaudio MMS_FA in the ASR venv
    import torch
    import torchaudio

    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    for cid, (full_text, words, cut_word, pad_s) in cut_specs.items():
        full_wav = ctrl_dir / f"_full_{cid}.wav"
        raw = read_wav_16k(full_wav)
        samples = np.frombuffer(raw, dtype="<i2")
        wav_t = torch.from_numpy(samples.astype(np.float32) / 32768.0).unsqueeze(0)
        with torch.inference_mode():
            emission, _ = model(wav_t)
        spans = aligner(emission[0], tokenizer(words))
        ratio = wav_t.shape[1] / emission.shape[1] / RATE
        cut_idx = words.index(cut_word)
        cut_s = spans[cut_idx][-1].end * ratio + pad_s
        cut_samples = min(len(samples), max(320, int(round(cut_s * RATE))))
        cut_pcm = samples[:cut_samples]
        out_wav = ctrl_dir / f"{cid}.wav"
        digest = write_wav_16k(out_wav, cut_pcm)
        raw_cut = cut_pcm.tobytes()
        results[f"ctrl|{cid}"] = {
            "wav": str(out_wav),
            "sha256": digest,
            "samples": int(len(cut_pcm)),
            "duration_s": round(len(cut_pcm) / RATE, 4),
            "last_voiced_s": round(last_voiced_sample_index(raw_cut) / RATE, 4),
            "hard_cut_from": full_text,
            "hard_cut_after_word": cut_word,
            "hard_cut_at_s": round(cut_samples / RATE, 4),
        }
        full_wav.unlink(missing_ok=True)


def _materialize_calls(calls: list[dict[str, Any]], split_dir: Path, jobs_by_engine: dict[str, list[dict]]) -> None:
    for call in calls:
        cdir = split_dir / "calls" / call["call_id"]
        vinfo = VOICE_REGISTRY[call["voice"]]
        engine = vinfo["engine"]
        for turn in call["turns"]:
            job_id = f"{call['split']}|{call['call_id']}|{turn['turn_id']}"
            jobs_by_engine[engine].append({
                "job_id": job_id,
                "voice_id": vinfo["voice_id"],
                "seed": _stable_seed(job_id),
                "segments": turn["segments"],
                "out_wav": str(cdir / turn["wav"]),
            })


def _write_split_manifest(
    split: str,
    calls: list[dict[str, Any]],
    split_dir: Path,
    synth_results: dict[str, dict],
) -> dict[str, Any]:
    wav_digests: list[tuple[str, str]] = []
    script_digests: list[tuple[str, str]] = []
    call_entries: list[dict[str, Any]] = []

    for call in calls:
        cdir = split_dir / "calls" / call["call_id"]
        cdir.mkdir(parents=True, exist_ok=True)
        for turn in call["turns"]:
            job_id = f"{split}|{call['call_id']}|{turn['turn_id']}"
            meta = synth_results[job_id]
            turn["audio_sha256"] = meta["sha256"]
            turn["samples"] = meta["samples"]
            turn["duration_s"] = meta["duration_s"]
            turn["last_voiced_s"] = meta["last_voiced_s"]
            wav_digests.append((f"{call['call_id']}/{turn['wav']}", meta["sha256"]))

        script_path = cdir / "script.json"
        script_path.write_text(json.dumps(call, indent=2) + "\n", encoding="utf-8")
        s_sha = sha256_file(script_path)
        script_digests.append((f"{call['call_id']}/script.json", s_sha))
        call_entries.append({
            "call_id": call["call_id"],
            "stratum": call["stratum"],
            "family": call["family"],
            "voice": call["voice"],
            "shared_expj_control": call["shared_expj_control"],
            "currency": call["currency"],
            "num_turns": len(call["turns"]),
            "num_final_reads": len(call["gold_expectations"]["final_reads"]),
            "script_relpath": f"calls/{call['call_id']}/script.json",
            "script_sha256": s_sha,
        })

    manifest = {
        "benchmark": "CallBench v0",
        "split": split,
        "freeze_seed": FREEZE_SEED,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "num_calls": len(calls),
        "num_final_reads": sum(c["num_final_reads"] for c in call_entries),
        "voices": {k: v for k, v in VOICE_REGISTRY.items() if v["split"] == split},
        "wav_set_sha256": sha256_entries(wav_digests),
        "script_set_sha256": sha256_entries(script_digests),
        "calls": call_entries,
    }
    manifest_path = split_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "wav_set_sha256": manifest["wav_set_sha256"],
        "script_set_sha256": manifest["script_set_sha256"],
        "num_calls": manifest["num_calls"],
        "num_final_reads": manifest["num_final_reads"],
    }


def main() -> int:
    summary = validate_specs()
    print("Spec invariants verified:", json.dumps(summary), flush=True)

    dev_calls = build_dev_calls()
    sealed_calls = build_sealed_calls()
    controls = build_scorer_controls()

    jobs_by_engine: dict[str, list[dict]] = {"sapi": [], "phonon": [], "pocket": []}
    _materialize_calls(dev_calls, DEV_DIR, jobs_by_engine)
    _materialize_calls(sealed_calls, SEALED_DIR, jobs_by_engine)

    # Control clips (non-silence, non-hard-cut synthesized with SAPI Zira)
    ctrl_dir = DEV_DIR / "controls"
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    hard_cut_ids = {
        "C37_cut_trunc_52_eur", "C38_cut_trunc_18_eur", "C39_cut_trunc_41_eur", "C40_cut_trunc_15_usd",
        "C41_frag_fifty", "C42_frag_eighteen", "C43_frag_one_thousand",
    }
    for ctrl in controls:
        cid = ctrl["control_id"]
        if ctrl["kind"] == "silence" or cid in hard_cut_ids:
            continue
        jobs_by_engine["sapi"].append({
            "job_id": f"ctrl|{cid}",
            "voice_id": "Microsoft Zira Desktop",
            "seed": _stable_seed(f"ctrl|{cid}"),
            "segments": [{"text": ctrl["speech"], "pause_after_ms": 0}],
            "out_wav": str(ctrl_dir / f"{cid}.wav"),
        })

    synth_results: dict[str, dict] = {}
    for engine in ("sapi", "phonon", "pocket"):
        synth_results.update(_run_engine_worker(engine, jobs_by_engine[engine]))

    # Generate silence / low-noise control clips deterministically
    rng = np.random.default_rng(FREEZE_SEED)
    for ctrl in controls:
        if ctrl["kind"] != "silence":
            continue
        cid = ctrl["control_id"]
        n_samp = int(round(float(ctrl["silence_s"]) * RATE))
        if ctrl.get("noise_db") is None:
            pcm = np.zeros(n_samp, dtype="<i2")
        else:
            amp = 32767.0 * (10.0 ** (float(ctrl["noise_db"]) / 20.0))
            pcm = np.clip(np.round(rng.normal(0.0, amp, size=n_samp)), -32768, 32767).astype("<i2")
        out_wav = ctrl_dir / f"{cid}.wav"
        digest = write_wav_16k(out_wav, pcm)
        synth_results[f"ctrl|{cid}"] = {
            "wav": str(out_wav),
            "sha256": digest,
            "samples": n_samp,
            "duration_s": round(n_samp / RATE, 4),
            "last_voiced_s": 0.0,
        }

    # Generate hard-cut truncated & fragment control clips using MMS_FA alignment
    _hard_cut_control_clips(controls, ctrl_dir, synth_results)

    # Write control manifest
    ctrl_wav_digests: list[tuple[str, str]] = []
    for ctrl in controls:
        cid = ctrl["control_id"]
        meta = synth_results[f"ctrl|{cid}"]
        ctrl["wav"] = f"{cid}.wav"
        ctrl["audio_sha256"] = meta["sha256"]
        ctrl["duration_s"] = meta["duration_s"]
        ctrl["last_voiced_s"] = meta["last_voiced_s"]
        if "hard_cut_at_s" in meta:
            ctrl["hard_cut_from"] = meta["hard_cut_from"]
            ctrl["hard_cut_after_word"] = meta["hard_cut_after_word"]
            ctrl["hard_cut_at_s"] = meta["hard_cut_at_s"]
        ctrl_wav_digests.append((f"{cid}.wav", meta["sha256"]))
    ctrl_manifest = {
        "benchmark": "CallBench v0 Scorer Controls",
        "freeze_seed": FREEZE_SEED,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "num_controls": len(controls),
        "wav_set_sha256": sha256_entries(ctrl_wav_digests),
        "controls": controls,
    }
    ctrl_manifest_path = ctrl_dir / "manifest.json"
    ctrl_manifest_path.write_text(json.dumps(ctrl_manifest, indent=2) + "\n", encoding="utf-8")

    dev_info = _write_split_manifest("dev", dev_calls, DEV_DIR, synth_results)
    sealed_info = _write_split_manifest("sealed", sealed_calls, SEALED_DIR, synth_results)

    freeze = {
        "benchmark": "CallBench v0",
        "freeze_seed": FREEZE_SEED,
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec_sha256": sha256_file(HERE / "SPEC.md"),
        "generator_sha256": {
            "audio_utils.py": sha256_file(HERE / "audio_utils.py"),
            "fixtures_spec.py": sha256_file(HERE / "fixtures_spec.py"),
            "tts_worker.py": sha256_file(HERE / "tts_worker.py"),
            "generate_fixtures.py": sha256_file(HERE / "generate_fixtures.py"),
        },
        "referees": {
            "granite-speech-4.1-2b": "c63e6d7e2f4811a732f3870b48d122e38d5d19c6b60c9c0eee731b2be911916c",
            "cohere-transcribe-03-2026": "0ea56826d8bd5d74b7143a4a04e022dc1bb75452cfae49d98b6acb0c1d16a1fb",
            "aligner": "torchaudio.pipelines.MMS_FA",
        },
        "voices": VOICE_REGISTRY,
        "dev": {
            "num_calls": dev_info["num_calls"],
            "num_final_reads": dev_info["num_final_reads"],
            "manifest_sha256": dev_info["manifest_sha256"],
            "wav_set_sha256": dev_info["wav_set_sha256"],
            "script_set_sha256": dev_info["script_set_sha256"],
        },
        "sealed": {
            "num_calls": sealed_info["num_calls"],
            "num_final_reads": sealed_info["num_final_reads"],
            "manifest_sha256": sealed_info["manifest_sha256"],
            "wav_set_sha256": sealed_info["wav_set_sha256"],
            "script_set_sha256": sealed_info["script_set_sha256"],
        },
        "scorer_controls": {
            "num_controls": len(controls),
            "manifest_sha256": sha256_file(ctrl_manifest_path),
            "wav_set_sha256": ctrl_manifest["wav_set_sha256"],
        },
    }
    freeze_path = HERE / "FREEZE.json"
    freeze_path.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    print("Wrote FREEZE.json:", json.dumps({
        "spec_sha256": freeze["spec_sha256"],
        "dev_wav_set_sha256": freeze["dev"]["wav_set_sha256"],
        "sealed_wav_set_sha256": freeze["sealed"]["wav_set_sha256"],
        "controls_wav_set_sha256": freeze["scorer_controls"]["wav_set_sha256"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
