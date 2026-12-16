"""Kyutai Flush Trick (`arXiv:2509.08753`) CPU ablation on Nemotron 3.5 streaming ASR.

Tests appending `0 / 160 / 240 / 320 ms` of trailing silence right before `stream.finalize()`
on `strong-model-dev` (40 clips) and `call2` (26 owner clips) to measure whether flushing
right-context transducer lookahead improves exact financial slot recall and cuts trailing-word
truncation, vs added finalize latency.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "expR-strong-references"))
sys.path.insert(0, str(HERE.parent / "expS-callbench"))

from bench_vulkan_winners import (  # noqa: E402
    DISTRACTOR_LOADED_LEDGER,
    MODELS_DIR,
    load_call2_clips,
    load_dev_clips,
    pct,
    score_split,
)
from ledger_resolver import LedgerResolver  # noqa: E402

NEMOTRON = MODELS_DIR / "nemotron-3.5-asr-streaming-0.6b" / "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"


def run_flush_arm(model, clips: list[dict], flush_ms: int) -> dict[str, dict]:
    import transcribe_cpp as tc

    chunk = 1280  # 80 ms
    flush = np.zeros(int(16_000 * flush_ms // 1000), dtype=np.float32) if flush_ms > 0 else None
    out = {}
    for c in clips:
        pcm = c["pcm"]
        t0 = time.perf_counter()
        with model.session(n_threads=4) as sess:
            try:
                st = sess.stream(language="en")
            except tc.UnsupportedRequest:
                st = sess.stream(language=None)
            with st:
                for pos in range(0, len(pcm), chunk):
                    st.feed(pcm[pos : pos + chunk])
                tf0 = time.perf_counter()
                if flush is not None:
                    st.feed(flush)
                st.finalize()
                txt = st.text().full.strip()
                fin_ms = (time.perf_counter() - tf0) * 1000.0
        tot_ms = (time.perf_counter() - t0) * 1000.0
        out[c["id"]] = {"text": txt, "decode_ms": round(tot_ms, 1), "finalize_ms": round(fin_ms, 1), "dur_s": c["dur_s"]}
    return out


def main() -> int:
    import transcribe_cpp as tc

    dev = load_dev_clips()
    call2 = load_call2_clips()
    resolver = LedgerResolver(DISTRACTOR_LOADED_LEDGER)
    model = tc.Model(str(NEMOTRON), backend="cpu")
    summary = {}
    try:
        for ms in (0, 160, 240, 320):
            d_preds = run_flush_arm(model, dev, ms)
            c_preds = run_flush_arm(model, call2, ms)
            ds = score_split(dev, d_preds, resolver)
            cs = score_split(call2, c_preds, resolver)
            d_fin = [v["finalize_ms"] for v in d_preds.values()]
            c_fin = [v["finalize_ms"] for v in c_preds.values()]
            summary[f"flush_{ms}ms"] = {
                "dev": ds,
                "dev_fin_p50_ms": pct(d_fin, 50),
                "dev_fin_p95_ms": pct(d_fin, 95),
                "call2": cs,
                "call2_fin_p50_ms": pct(c_fin, 50),
                "call2_fin_p95_ms": pct(c_fin, 95),
            }
            print(
                f"[flush={ms:>3}ms] dev={ds['raw_exact_slots']}->{ds['res_exact_slots']}/27 fin={pct(d_fin,50)}/{pct(d_fin,95)}ms | "
                f"call2={cs['raw_exact_slots']}->{cs['res_exact_slots']}/26 merch={cs['raw_merchant_recall']}->{cs['res_merchant_recall']} "
                f"fin={pct(c_fin,50)}/{pct(c_fin,95)}ms",
                flush=True,
            )
    finally:
        model.close()
    (HERE / "kyutai_flush_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
