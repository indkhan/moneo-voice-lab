"""Referee ASR registry, family-independence guard, fingerprinting, and unhinted decoding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from typing import Any
import wave

import numpy as np


REPO = Path(__file__).resolve().parents[4]
AUDIO = REPO / "audio"
MODELS_DIR = AUDIO / "moneo-voice-tests" / "models"
EXPR_AUDIO = AUDIO / "experiments" / "expR"
RATE = 16_000

# Candidate/disallowed ASR families that must NEVER act as referees (Council plan item 2).
FORBIDDEN_FAMILY_TOKENS = (
    "nemotron", "parakeet", "canary", "nemo",
    "qwen", "whisper", "moonshine", "whistle",
)


@dataclass(frozen=True)
class RefereeSpec:
    name: str
    family: str
    hf_repo: str
    hf_revision: str
    rel_path: str
    expected_sha256: str
    quantization: str
    params: str
    license: str
    known_shared_sources: str

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.rel_path

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


REFEREES: dict[str, RefereeSpec] = {
    "cohere-transcribe-03-2026": RefereeSpec(
        name="cohere-transcribe-03-2026",
        family="cohere",
        hf_repo="handy-computer/cohere-transcribe-03-2026-gguf",
        hf_revision="7353b6040bdc1be9e5a3823d99d5fe12afe88264",
        rel_path="cohere-transcribe-03-2026/cohere-transcribe-03-2026-Q4_K_M.gguf",
        expected_sha256="0ea56826d8bd5d74b7143a4a04e022dc1bb75452cfae49d98b6acb0c1d16a1fb",
        quantization="Q4_K_M",
        params="2B",
        license="Apache-2.0",
        known_shared_sources="Public English ASR corpora (e.g. LibriSpeech, CommonVoice, GigaSpeech, VoxPopuli, People's Speech) may overlap with other open ASR models.",
    ),
    "granite-speech-4.1-2b": RefereeSpec(
        name="granite-speech-4.1-2b",
        family="granite",
        hf_repo="handy-computer/granite-speech-4.1-2b-gguf",
        hf_revision="6c6a92dfc36d2b9eda767ef2fb2320237672c4b6",
        rel_path="granite-speech-4.1-2b/granite-speech-4.1-2b-Q4_K_M.gguf",
        expected_sha256="c63e6d7e2f4811a732f3870b48d122e38d5d19c6b60c9c0eee731b2be911916c",
        quantization="Q4_K_M",
        params="2B",
        license="Apache-2.0",
        known_shared_sources="Public English ASR corpora (e.g. LibriSpeech, CommonVoice, GigaSpeech, VoxPopuli, People's Speech) may overlap with other open ASR models.",
    ),
    "voxtral-mini-4b-realtime-2602": RefereeSpec(
        name="voxtral-mini-4b-realtime-2602",
        family="voxtral",
        hf_repo="handy-computer/voxtral-mini-4b-realtime-2602-gguf",
        hf_revision="7fd3d424fc558edca2c53808578b0541ef52a81a",
        rel_path="voxtral-mini-4b-realtime-2602/Voxtral-Mini-4B-Realtime-2602-Q4_K_M.gguf",
        expected_sha256="39dc1f65539373a406edea7490505822d77c12edff521744678717eef4da4723",
        quantization="Q4_K_M",
        params="4B",
        license="Apache-2.0",
        known_shared_sources="Public English/multilingual speech corpora may overlap with other open ASR models.",
    ),
    "granite-speech-5.0-470m-turboctc": RefereeSpec(
        name="granite-speech-5.0-470m-turboctc",
        family="granite",
        hf_repo="handy-computer/granite-speech-5.0-470m-turboctc-gguf",
        hf_revision="0cf5be9f4bcd479989e6a24d34d552daa",
        rel_path="granite-speech-5.0-470m-turboctc/granite-speech-5.0-470m-turboctc-Q8_0.gguf",
        expected_sha256="0408fe0b33be19af5be423d8ba6b43768608b6f065e1ac97b78c84b55c140738",
        quantization="Q8_0",
        params="470M",
        license="Apache-2.0",
        known_shared_sources="Public English ASR corpora may overlap with other open ASR models.",
    ),
}


def validate_referee_name(name: str) -> RefereeSpec:
    low = name.lower()
    for bad in FORBIDDEN_FAMILY_TOKENS:
        if bad in low:
            raise ValueError(f"Disallowed referee model {name!r}: family token {bad!r} is excluded from referee duty.")
    if name not in REFEREES:
        raise ValueError(f"Unknown referee {name!r}. Allowed: {sorted(REFEREES)}")
    spec = REFEREES[name]
    for bad in FORBIDDEN_FAMILY_TOKENS:
        if bad in spec.rel_path.lower() or bad in spec.family.lower():
            raise ValueError(f"Disallowed referee path/family for {name!r}.")
    return spec


def validate_referee_pair(ref_a: str, ref_b: str) -> tuple[RefereeSpec, RefereeSpec]:
    sa = validate_referee_name(ref_a)
    sb = validate_referee_name(ref_b)
    if sa.family == sb.family:
        raise ValueError(
            f"Referees must come from two distinct ASR families; both {sa.name} and {sb.name} are family {sa.family!r}."
        )
    return sa, sb


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_model_file(spec: RefereeSpec) -> dict[str, Any]:
    path = spec.path
    if not path.is_file():
        raise FileNotFoundError(f"Referee weights missing at {path}")
    actual = file_sha256(path)
    if actual != spec.expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {spec.name}: expected {spec.expected_sha256}, got {actual}")
    return {
        **spec.to_dict(),
        "size_bytes": path.stat().st_size,
        "verified_sha256": actual,
    }


def read_wav_16k(path: Path) -> tuple[np.ndarray, bytes]:
    with wave.open(str(path), "rb") as handle:
        if (handle.getframerate(), handle.getsampwidth(), handle.getnchannels()) != (RATE, 2, 1):
            raise ValueError(f"Expected 16 kHz mono PCM16 WAV: {path}")
        raw = handle.readframes(handle.getnframes())
    if len(raw) == 0 or len(raw) % 2 != 0:
        raise ValueError(f"Invalid PCM payload in {path}")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return samples, raw


def query_gpu_mem_mib() -> dict[str, int] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        used_s, total_s = out.splitlines()[0].split(",")
        return {"used_mib": int(used_s.strip()), "total_mib": int(total_s.strip())}
    except Exception:
        return None


def hardware_info() -> dict[str, Any]:
    gpu_name = None
    driver = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        gpu_name, driver = parts[0], parts[1]
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "gpu": gpu_name,
        "gpu_driver": driver,
    }


def _run_unhinted(session: Any, tc: Any, pcm: np.ndarray) -> str:
    """Strictly unhinted decoding: never passes vocabulary, prompt, or prefix."""
    for language in ("en", None):
        try:
            res = session.run(pcm, language=language, timestamps="none")
            return (res.text or "").strip()
        except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
            if language is None:
                raise
    return ""


def decode_clips_with_referee(
    spec: RefereeSpec,
    items: list[tuple[str, Path]],
    *,
    backend: str = "vulkan",
    threads: int = 4,
    cache_root: Path | None = None,
    fresh: bool = False,
) -> dict[str, Any]:
    """Decode a list of (clip_id, wav_path) pairs with one referee, unhinted and cached."""
    import transcribe_cpp as tc

    model_info = verify_model_file(spec)
    cache_dir = None
    if cache_root is not None:
        cfg_hash = hashlib.sha256(
            json.dumps(
                {
                    "model": spec.name,
                    "sha256": spec.expected_sha256,
                    "backend": backend,
                    "runtime": tc.__version__,
                    "hints": None,
                    "language": "en",
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        cache_dir = cache_root / f"{spec.name}-{cfg_hash}"
        cache_dir.mkdir(parents=True, exist_ok=True)

    # Check which clips are already cached
    prepared: list[tuple[str, Path, np.ndarray, str, float]] = []
    results: dict[str, dict[str, Any]] = {}
    to_run: list[tuple[str, np.ndarray, str, float]] = []

    for cid, wav_path in items:
        samples, raw = read_wav_16k(wav_path)
        pcm_hash = hashlib.sha256(raw).hexdigest()
        dur_s = len(samples) / RATE
        cfile = (cache_dir / f"{pcm_hash}.json") if cache_dir else None
        if not fresh and cfile is not None and cfile.exists():
            row = json.loads(cfile.read_text(encoding="utf-8"))
            results[cid] = {**row, "cached": True, "duration_s": round(dur_s, 4), "pcm_sha256": pcm_hash}
        else:
            to_run.append((cid, samples, pcm_hash, dur_s))
        prepared.append((cid, wav_path, samples, pcm_hash, dur_s))

    gpu_before = query_gpu_mem_mib()
    gpu_after_load = None
    gpu_peak_used = gpu_before["used_mib"] if gpu_before else None
    failed = 0
    total_decode_s = 0.0
    ran_audio_s = 0.0
    load_s = 0.0

    if to_run:
        t_load = perf_counter()
        model = tc.Model(str(spec.path), backend=backend)
        load_s = perf_counter() - t_load
        gpu_after_load = query_gpu_mem_mib()
        if gpu_after_load and (gpu_peak_used is None or gpu_after_load["used_mib"] > gpu_peak_used):
            gpu_peak_used = gpu_after_load["used_mib"]
        try:
            with model.session(n_threads=threads) as session:
                # Warmup on 1 s silence (unscored)
                try:
                    _run_unhinted(session, tc, np.zeros(RATE, dtype=np.float32))
                except Exception:
                    pass
                for idx, (cid, samples, pcm_hash, dur_s) in enumerate(to_run, 1):
                    t0 = perf_counter()
                    error_msg = None
                    try:
                        text = _run_unhinted(session, tc, samples)
                    except Exception as exc:
                        text = ""
                        error_msg = f"{type(exc).__name__}: {exc}"
                        failed += 1
                    dt = perf_counter() - t0
                    total_decode_s += dt
                    ran_audio_s += dur_s
                    if idx == 1 or idx % 10 == 0 or idx == len(to_run):
                        gm = query_gpu_mem_mib()
                        if gm and (gpu_peak_used is None or gm["used_mib"] > gpu_peak_used):
                            gpu_peak_used = gm["used_mib"]
                    row = {
                        "text": text,
                        "decode_s": round(dt, 4),
                        "error": error_msg,
                        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                    if cache_dir is not None and error_msg is None:
                        (cache_dir / f"{pcm_hash}.json").write_text(
                            json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8"
                        )
                    results[cid] = {**row, "cached": False, "duration_s": round(dur_s, 4), "pcm_sha256": pcm_hash}
                    if idx % 20 == 0 or idx == len(to_run):
                        print(
                            f"[{spec.name}] decoded {idx}/{len(to_run)} clips "
                            f"(cum {total_decode_s:.1f}s for {ran_audio_s:.1f}s audio, failed={failed})",
                            flush=True,
                        )
        finally:
            model.close()

    gpu_after_close = query_gpu_mem_mib()
    total_audio_s = sum(d for _, _, _, _, d in prepared)
    all_decode_s = sum(results[cid]["decode_s"] for cid, _ in items)

    return {
        "referee": model_info,
        "runtime": {
            "library": "transcribe_cpp",
            "version": tc.__version__,
            "backend": backend,
            "threads": threads,
            "hints": None,
            "language": "en",
        },
        "gpu_memory": {
            "before_mib": gpu_before["used_mib"] if gpu_before else None,
            "after_load_mib": gpu_after_load["used_mib"] if gpu_after_load else None,
            "peak_used_mib": gpu_peak_used,
            "after_close_mib": gpu_after_close["used_mib"] if gpu_after_close else None,
            "total_mib": gpu_before["total_mib"] if gpu_before else None,
        },
        "stats": {
            "clips": len(items),
            "decoded_now": len(to_run),
            "cached": len(items) - len(to_run),
            "failed": failed,
            "load_s": round(load_s, 3),
            "total_audio_s": round(total_audio_s, 3),
            "total_decode_s": round(all_decode_s, 3),
            "rtf": round(all_decode_s / total_audio_s, 4) if total_audio_s > 0 else None,
        },
        "clips": {cid: results[cid] for cid, _ in items},
    }
