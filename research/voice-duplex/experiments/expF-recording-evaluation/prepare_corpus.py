"""Prepare private recordings from audio/originals/{train,dev,test}/<speaker>/.

Run from the repo root with Python 3.11 and faster-whisper==1.2.1. The bundled
Silero VAD runs offline. All source paths and generated files stay under audio/.
"""

import argparse
import hashlib
import io
import json
import os
import sys
import wave
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import av
import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps
from filelock import FileLock


RATE = 16_000
SPLITS = {"train", "dev", "test"}
VAD = {
    "threshold": 0.5,
    "min_speech_duration_ms": 150,
    "min_silence_duration_ms": 850,
    "max_speech_duration_s": 25,
    "speech_pad_ms": 200,
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_snapshot(originals):
    files = {}
    for path in originals.rglob("*"):
        parts = path.relative_to(originals).parts
        if any(part.startswith(".") for part in parts) or path.name.lower() in {"thumbs.db", "desktop.ini"}:
            continue
        if path.is_file():
            if len(parts) < 3 or parts[0] not in SPLITS:
                raise ValueError("Place each source under originals/{train,dev,test}/<speaker>/.")
            stat = path.stat()
            files[path] = (stat.st_size, stat.st_mtime_ns)
    if not files:
        raise ValueError("No recordings found under originals/{train,dev,test}/<speaker>/.")
    return files


def decode(data):
    resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
    chunks = []
    with av.open(io.BytesIO(data)) as container:
        if not container.streams.audio:
            raise ValueError("A source contains no audio stream.")
        stream = container.streams.audio[0]
        codec = stream.codec_context
        source_format = {
            "container": container.format.name,
            "codec": codec.name,
            "sample_rate": codec.sample_rate,
            "channels": codec.channels,
            "audio_streams": len(container.streams.audio),
        }
        for frame in container.decode(stream):
            chunks.extend(out.to_ndarray().ravel() for out in resampler.resample(frame))
        chunks.extend(out.to_ndarray().ravel() for out in resampler.resample(None))
    if not chunks:
        raise ValueError("A source decoded to zero samples.")
    return np.concatenate(chunks).astype("<i2", copy=False), source_format


def atomic_write(path, data):
    """A reader sees either complete version, including after a failed rerun."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_bytes(data)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_wav(path, pcm):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes(pcm)
    atomic_write(path, buffer.getvalue())


def dbfs(level):
    return round(float(20 * np.log10(level)), 2) if level else None


def prepare_recording(root, recording_id, pcm):
    signal = pcm.astype(np.float32) / 32768
    stamps = get_speech_timestamps(signal, VadOptions(**VAD), sampling_rate=RATE)
    # A changed segmentation gets its own clip directory. Existing readers
    # and expG's u*.wav glob can still read a coherent set from the old one.
    bounds = [(int(stamp["start"]), int(stamp["end"])) for stamp in stamps]
    cuts = digest(json.dumps(bounds).encode())[:16]
    folder = Path("prepared") / recording_id
    wav = folder / "full.wav"
    write_wav(root / wav, pcm)
    segments = []
    previous_end = 0
    for start, end in bounds:
        if not previous_end <= start < end <= len(pcm):
            raise ValueError("VAD returned overlapping or invalid sample bounds.")
        previous_end = end
        clip = folder / cuts / f"u{start:010}-{end:010}.wav"
        write_wav(root / clip, pcm[start:end])
        segments.append({
            "id": f"{recording_id}-{start}-{end}",
            "wav": clip.as_posix(),
            "start": start,
            "end": end,
        })
    peak = np.max(np.abs(signal))
    rms = np.sqrt(np.mean(np.square(signal), dtype=np.float64))
    full_scale = int(np.count_nonzero((pcm == -32768) | (pcm == 32767)))
    flags = []
    if not segments:
        flags.append("no_detected_speech")
    if rms < 0.01:
        flags.append("rms_below_minus_40_dbfs")
    if full_scale:
        flags.append("pcm_reached_full_scale")
    return {
        "id": recording_id,
        "wav": wav.as_posix(),
        "samples": len(pcm),
        "quality": {
            "peak_dbfs": dbfs(peak),
            "rms_dbfs": dbfs(rms),
            "full_scale_samples": full_scale,
            "flags": flags,
        },
        "segments": segments,
    }


def build_manifest(root):
    originals = root / "originals"
    snapshot = source_snapshot(originals)
    manifest_path = root / "manifest.json"
    speaker_splits = {}
    assignments = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["version"] != 1:
            raise ValueError("Unknown corpus manifest version.")
        for row in previous["recordings"]:
            speaker_splits[row["speaker"]] = row["split"]
            assignments[row["id"]] = (row["speaker"], row["split"])

    records = {}
    for path in sorted(snapshot):
        split, folder = path.relative_to(originals).parts[:2]
        speaker = folder.casefold()
        if speaker_splits.setdefault(speaker, split) != split:
            raise ValueError("A speaker appears in more than one split, including prior assignments.")
        data = path.read_bytes()
        pcm, source_format = decode(data)
        recording_id = digest(pcm)
        if assignments.setdefault(recording_id, (speaker, split)) != (speaker, split):
            raise ValueError("Identical decoded audio has conflicting speaker or split assignments.")
        source = {
            "source": path.relative_to(root).as_posix(),
            "source_sha256": digest(data),
            "source_format": source_format,
        }
        if recording_id in records:
            records[recording_id]["aliases"].append(source)
            continue
        row = prepare_recording(root, recording_id, pcm)
        if source_format["audio_streams"] > 1:
            row["quality"]["flags"].append("first_audio_stream_only")
        records[recording_id] = {**row, **source, "speaker": speaker, "split": split, "aliases": []}

    manifest = {
        "version": 1,
        "sample_rate": RATE,
        "encoding": "pcm_s16le_mono",
        "vad": VAD,
        "packages": {pkg: version(pkg) for pkg in ("av", "faster-whisper", "onnxruntime", "numpy")},
        "recordings": list(records.values()),
    }
    if source_snapshot(originals) != snapshot:
        raise ValueError("The source inventory changed during preparation. Rerun when copying is complete.")
    atomic_write(manifest_path, (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def prepare(root):
    if not (root / "originals").is_dir():
        raise ValueError("Place recordings under originals/{train,dev,test}/<speaker>/.")
    prepared = root / "prepared"
    prepared.mkdir(exist_ok=True)
    # Serialize snapshots so an older run cannot replace a newer inventory.
    with FileLock(prepared / ".prepare.lock"):
        return build_manifest(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, default=Path("audio"))
    args = parser.parse_args()
    try:
        rows = prepare(args.audio_root)["recordings"]
    except (OSError, ValueError, KeyError, av.FFmpegError) as exc:
        sys.exit(f"Corpus preparation failed: {exc}")
    segments = [s for row in rows for s in row["segments"]]
    print(json.dumps({
        "sources": sum(1 + len(row["aliases"]) for row in rows),
        "recordings": len(rows),
        "speaker_groups": len({row["speaker"] for row in rows}),
        "recordings_per_split": dict(Counter(row["split"] for row in rows)),
        "recording_seconds": round(sum(row["samples"] for row in rows) / RATE, 2),
        "segments": len(segments),
        "segment_seconds_including_padding": round(sum(s["end"] - s["start"] for s in segments) / RATE, 2),
        "quality_flags": dict(Counter(flag for row in rows for flag in row["quality"]["flags"])),
    }, indent=2))


if __name__ == "__main__":
    main()
