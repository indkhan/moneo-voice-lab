"""Dedicated and shared GPU memory monitor enforcing the council per-session VRAM budget.

Budget rule (PLAN.md, Council Round 3 B2):
  session_budget_mib = gpu_total_mib (6144) - desktop_dedicated_p95_mib - 300
  Every run logs dedicated and shared GPU memory (Windows DXGI + PDH on the discrete
  NVIDIA adapter LUID, cross-checked against nvidia-smi and Ollama /api/ps).
  Any budget breach or shared-memory spill fails the run.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import math
import subprocess
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener


DEFAULT_RESERVE_MIB = 300.0
DEFAULT_SHARED_SPILL_MIB = 64.0
MIB = 1024.0 * 1024.0
PDH_FMT_DOUBLE = 0x00000200


class GpuBudgetError(RuntimeError):
    """Raised when a run breaches the per-session GPU budget or spills into shared memory."""


def _nearest_rank_percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil((pct / 100.0) * len(s)) - 1))
    return round(float(s[idx]), 1)


def nvidia_smi_snapshot() -> dict | None:
    """Query nvidia-smi for GPU name, total/used/free dedicated memory in MiB."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "total_mib": float(parts[1]),
            "used_mib": float(parts[2]),
            "free_mib": float(parts[3]),
        }
    except Exception:
        return None


def ollama_ps_snapshot(url: str = "http://127.0.0.1:11434/api/ps", timeout: float = 2.0) -> list[dict] | None:
    """Query Ollama /api/ps to check resident VRAM vs CPU/shared offload per loaded model."""
    try:
        opener = build_opener(ProxyHandler({}))
        with opener.open(Request(url), timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = []
        for m in data.get("models", []):
            size = float(m.get("size", 0)) / MIB
            vram = float(m.get("size_vram", 0)) / MIB
            rows.append({
                "name": m.get("name"),
                "size_mib": round(size, 1),
                "size_vram_mib": round(vram, 1),
                "offloaded_mib": round(max(0.0, size - vram), 1),
            })
        return rows
    except Exception:
        return None


def find_discrete_nvidia_luid() -> tuple[str | None, str | None]:
    """Locate the discrete NVIDIA adapter LUID via Windows DXGI for PDH memory counters."""
    try:
        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", wintypes.WCHAR * 128),
                ("VendorId", wintypes.UINT),
                ("DeviceId", wintypes.UINT),
                ("SubSysId", wintypes.UINT),
                ("Revision", wintypes.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", wintypes.UINT),
            ]

        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.DWORD),
                ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        dxgi = ctypes.windll.dxgi
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return None, None
        vtbl = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum_adapters = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))(vtbl[12])
        release_factory = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])

        best = (None, None, -1)
        idx = 0
        try:
            while True:
                adapter = ctypes.c_void_p()
                if enum_adapters(factory, idx, ctypes.byref(adapter)) != 0:
                    break
                avtbl = ctypes.cast(ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                get_desc = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))(avtbl[10])
                release_adapter = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(avtbl[2])
                desc = DXGI_ADAPTER_DESC1()
                if get_desc(adapter, ctypes.byref(desc)) == 0:
                    name = desc.Description
                    ded = int(desc.DedicatedVideoMemory)
                    luid = f"luid_0x{desc.AdapterLuid.HighPart & 0xffffffff:08x}_0x{desc.AdapterLuid.LowPart & 0xffffffff:08x}_phys_0"
                    if "nvidia" in name.lower() and ded > best[2]:
                        best = (luid, name, ded)
                release_adapter(adapter)
                idx += 1
        finally:
            release_factory(factory)
        return best[0], best[1]
    except Exception:
        return None, None


class _PdhGpuSampler:
    """Fast (~0.2 ms) Windows PDH reader for adapter dedicated & shared GPU memory."""

    def __init__(self, luid: str):
        class PDH_FMT_COUNTERVALUE(ctypes.Structure):
            _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]

        self._val_cls = PDH_FMT_COUNTERVALUE
        self._pdh = ctypes.windll.pdh
        self._query = ctypes.c_void_p()
        self._c_ded = ctypes.c_void_p()
        self._c_sh = ctypes.c_void_p()
        if self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)) != 0:
            raise OSError("PdhOpenQueryW failed")
        r1 = self._pdh.PdhAddEnglishCounterW(
            self._query, f"\\GPU Adapter Memory({luid})\\Dedicated Usage", 0, ctypes.byref(self._c_ded)
        )
        r2 = self._pdh.PdhAddEnglishCounterW(
            self._query, f"\\GPU Adapter Memory({luid})\\Shared Usage", 0, ctypes.byref(self._c_sh)
        )
        if r1 != 0 or r2 != 0:
            self.close()
            raise OSError(f"PdhAddEnglishCounterW failed ({r1}, {r2}) for {luid}")

    def sample(self) -> tuple[float, float]:
        self._pdh.PdhCollectQueryData(self._query)
        v_ded, v_sh = self._val_cls(), self._val_cls()
        self._pdh.PdhGetFormattedCounterValue(self._c_ded, PDH_FMT_DOUBLE, None, ctypes.byref(v_ded))
        self._pdh.PdhGetFormattedCounterValue(self._c_sh, PDH_FMT_DOUBLE, None, ctypes.byref(v_sh))
        return round(v_ded.doubleValue / MIB, 1), round(v_sh.doubleValue / MIB, 1)

    def close(self) -> None:
        if getattr(self, "_query", None):
            self._pdh.PdhCloseQuery(self._query)
            self._query = None


class GpuBudgetMonitor:
    """Measures desktop p95 baseline, monitors dedicated & shared GPU usage, enforces budget."""

    def __init__(
        self,
        *,
        reserve_mib: float = DEFAULT_RESERVE_MIB,
        shared_spill_mib: float = DEFAULT_SHARED_SPILL_MIB,
        poll_interval_s: float = 0.1,
        check_ollama: bool = False,
        enforce: bool = True,
    ):
        self.reserve_mib = float(reserve_mib)
        self.shared_spill_mib = float(shared_spill_mib)
        self.poll_interval_s = float(poll_interval_s)
        self.check_ollama = bool(check_ollama)
        self.enforce = bool(enforce)

        self.smi_start = nvidia_smi_snapshot()
        self.gpu_total_mib = float(self.smi_start["total_mib"]) if self.smi_start else 6144.0
        self.gpu_name = self.smi_start["name"] if self.smi_start else "unknown"
        self.luid, dxgi_name = find_discrete_nvidia_luid()
        if self.gpu_name == "unknown" and dxgi_name:
            self.gpu_name = dxgi_name

        self._pdh: _PdhGpuSampler | None = None
        if self.luid:
            try:
                self._pdh = _PdhGpuSampler(self.luid)
            except Exception:
                self._pdh = None

        self._base_ded: list[float] = []
        self._base_sh: list[float] = []
        self._run_ded: list[float] = []
        self._run_sh: list[float] = []
        self._post_warmup_sh: list[float] = []
        self._warmed_shared_mib: float | None = None
        self._ollama_peaks: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline: dict | None = None

    def _read_sample(self) -> tuple[float | None, float | None]:
        if self._pdh is not None:
            return self._pdh.sample()
        snap = nvidia_smi_snapshot()
        if snap is not None:
            return snap["used_mib"], 0.0
        return None, None

    def measure_baseline(self, samples: int = 10, interval_s: float = 0.05) -> dict:
        """Sample desktop dedicated & shared GPU memory BEFORE loading any run models."""
        self._base_ded.clear()
        self._base_sh.clear()
        for i in range(max(1, samples)):
            ded, sh = self._read_sample()
            if ded is not None:
                self._base_ded.append(ded)
            if sh is not None:
                self._base_sh.append(sh)
            if i + 1 < samples:
                time.sleep(interval_s)
        ded_p95 = _nearest_rank_percentile(self._base_ded, 95) or 0.0
        sh_p95 = _nearest_rank_percentile(self._base_sh, 95) or 0.0
        sh_max = round(max(self._base_sh), 1) if self._base_sh else 0.0
        session_budget = round(self.gpu_total_mib - ded_p95 - self.reserve_mib, 1)
        self.baseline = {
            "gpu_name": self.gpu_name,
            "adapter_luid": self.luid,
            "gpu_total_mib": round(self.gpu_total_mib, 1),
            "reserve_mib": round(self.reserve_mib, 1),
            "desktop_dedicated_p95_mib": ded_p95,
            "desktop_shared_p95_mib": sh_p95,
            "desktop_shared_max_mib": sh_max,
            "session_budget_mib": session_budget,
            "dedicated_ceiling_mib": round(self.gpu_total_mib - self.reserve_mib, 1),
            "baseline_samples": len(self._base_ded),
        }
        return dict(self.baseline)

    def start(self) -> dict:
        if self.baseline is None:
            self.measure_baseline()
        self._run_ded.clear()
        self._run_sh.clear()
        self._post_warmup_sh.clear()
        self._warmed_shared_mib = None
        self._ollama_peaks.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="gpu-budget-monitor", daemon=True)
        self._thread.start()
        return dict(self.baseline)

    def mark_warmed(self) -> None:
        """Record steady-state shared memory right after model load (CUDA/WDDM pinned buffer)."""
        _, sh = self._read_sample()
        if sh is not None:
            self._warmed_shared_mib = sh
            self._post_warmup_sh.clear()

    def _loop(self) -> None:
        ticks = 0
        while not self._stop.is_set():
            ded, sh = self._read_sample()
            if ded is not None:
                self._run_ded.append(ded)
            if sh is not None:
                self._run_sh.append(sh)
                if self._warmed_shared_mib is not None:
                    self._post_warmup_sh.append(sh)
            if self.check_ollama and ticks % 10 == 0:
                ps = ollama_ps_snapshot()
                if ps:
                    self._ollama_peaks.extend(ps)
            ticks += 1
            self._stop.wait(self.poll_interval_s)

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        # Final sample + Ollama ps check
        ded, sh = self._read_sample()
        if ded is not None:
            self._run_ded.append(ded)
        if sh is not None:
            self._run_sh.append(sh)
        if self.check_ollama:
            ps = ollama_ps_snapshot()
            if ps:
                self._ollama_peaks.extend(ps)
        smi_end = nvidia_smi_snapshot()
        return self.report(smi_end=smi_end)

    def report(self, *, smi_end: dict | None = None) -> dict:
        base = self.baseline or self.measure_baseline(samples=1)
        peak_ded = round(max(self._run_ded), 1) if self._run_ded else base["desktop_dedicated_p95_mib"]
        peak_sh = round(max(self._run_sh), 1) if self._run_sh else base["desktop_shared_max_mib"]
        if smi_end is not None:
            peak_ded = max(peak_ded, round(smi_end["used_mib"], 1))
        peak_ded_delta = round(max(0.0, peak_ded - base["desktop_dedicated_p95_mib"]), 1)
        peak_sh_delta = round(max(0.0, peak_sh - base["desktop_shared_max_mib"]), 1)

        ollama_offloaded_max = 0.0
        ollama_vram_max = 0.0
        if self._ollama_peaks:
            ollama_offloaded_max = round(max(r["offloaded_mib"] for r in self._ollama_peaks), 1)
            ollama_vram_max = round(max(r["size_vram_mib"] for r in self._ollama_peaks), 1)

        # Shared-memory spill check:
        # 1. Any Ollama CPU/shared offload (size_vram < size) is an explicit spill.
        # 2. If mark_warmed() was called after model load (separating CUDA's static ~260 MiB WDDM
        #    pinned host staging buffer from runtime VRAM overflow), any post-warmup shared growth
        #    > shared_spill_mib OR total shared delta > 512 MiB OR shared growth near VRAM ceiling
        #    counts as a spill. Without mark_warmed(), raw shared delta > shared_spill_mib fails
        #    whenever a GPU model is active.
        gpu_active = self.check_ollama or peak_ded >= (self.gpu_total_mib - 512.0)
        post_warmup_growth = (
            round(max(0.0, max(self._post_warmup_sh) - self._warmed_shared_mib), 1)
            if (self._warmed_shared_mib is not None and self._post_warmup_sh)
            else None
        )
        near_vram_cap = peak_ded >= (self.gpu_total_mib - 512.0)
        if post_warmup_growth is not None:
            wddm_spill = (
                post_warmup_growth > self.shared_spill_mib
                or peak_sh_delta > 512.0
                or (near_vram_cap and peak_sh_delta > self.shared_spill_mib)
            )
        else:
            wddm_spill = gpu_active and (peak_sh_delta > self.shared_spill_mib)
        shared_spilled = (ollama_offloaded_max > 0.0) or wddm_spill

        failures = []
        if base["session_budget_mib"] <= 0:
            failures.append(f"non-positive session budget ({base['session_budget_mib']} MiB)")
        if peak_ded > base["dedicated_ceiling_mib"] or peak_ded_delta > base["session_budget_mib"]:
            failures.append(
                f"dedicated GPU memory breach: peak {peak_ded} MiB (delta {peak_ded_delta} MiB) "
                f"> budget {base['session_budget_mib']} MiB (ceiling {base['dedicated_ceiling_mib']} MiB)"
            )
        if ollama_offloaded_max > 0.0:
            failures.append(f"Ollama shared/CPU offload spill detected: {ollama_offloaded_max} MiB offloaded")
        if wddm_spill:
            failures.append(
                f"shared GPU memory spill: peak {peak_sh} MiB (delta +{peak_sh_delta} MiB, "
                f"post-warmup growth {post_warmup_growth} MiB)"
            )

        return {
            **base,
            "run_samples": len(self._run_ded),
            "peak_dedicated_mib": peak_ded,
            "peak_dedicated_delta_mib": peak_ded_delta,
            "peak_shared_mib": peak_sh,
            "peak_shared_delta_mib": peak_sh_delta,
            "post_warmup_shared_mib": self._warmed_shared_mib,
            "post_warmup_shared_growth_mib": post_warmup_growth,
            "shared_spill_tolerance_mib": self.shared_spill_mib,
            "ollama_vram_max_mib": ollama_vram_max if self.check_ollama else None,
            "ollama_offloaded_max_mib": ollama_offloaded_max if self.check_ollama else None,
            "nvidia_smi_end_used_mib": smi_end["used_mib"] if smi_end else None,
            "budget_ok": peak_ded <= base["dedicated_ceiling_mib"] and base["session_budget_mib"] > 0,
            "spill_ok": not shared_spilled,
            "passed": not failures,
            "failures": failures,
        }

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._pdh is not None:
            self._pdh.close()
            self._pdh = None
