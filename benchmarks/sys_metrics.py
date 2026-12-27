#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Shared System RAM (RSS + Worker Processes), GPU VRAM Breakdown, Latency Percentiles,
Runtime Environment Disclosure, and Deployment Cost Telemetry Harness.

Zero external dependencies beyond Python stdlib, NumPy, and PyTorch.
Measures:
  - System RAM: current & peak process RSS (MiB) across Windows (Win32 psapi + toolhelp32
    child tree) and Linux (/proc/<pid>/status VmRSS/VmHWM + children), plus phase snapshots
    for loading, data preparation, training, and inference.
  - GPU Memory (CUDA): separately tracks `allocated_mib`, `max_allocated_mib`,
    `reserved_mib`, and `max_reserved_mib`, plus explicit parameter/gradient/optimizer/
    activation/transport-buffer/KV-cache byte decomposition.
  - Timing & Cost: median, mean, std, p95 latency; tokens/s; GPU-hours and USD per 1M tokens
    at explicit configurable cloud hardware hourly rates.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

MIB = float(1024 ** 2)


# ---------------------------------------------------------------------------
# Cross-Platform Process + Child-Worker System RAM (RSS) Measurement (in MiB)
# ---------------------------------------------------------------------------
def _win32_process_rss_bytes(pid: int) -> Tuple[int, int]:
    """Return (working_set_bytes, peak_working_set_bytes) for a Windows PID via psapi."""
    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid))
    if not h:
        h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return 0, 0
    try:
        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(pmc)
        if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize), int(pmc.PeakWorkingSetSize)
        return 0, 0
    finally:
        kernel32.CloseHandle(h)


def _win32_descendant_pids(root_pid: int) -> List[int]:
    """Enumerate all live descendant PIDs (worker processes) via CreateToolhelp32Snapshot."""
    TH32CS_SNAPPROCESS = 0x00000002
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        return []
    children_map: Dict[int, List[int]] = {}
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(pe)
        ok = kernel32.Process32FirstW(snap, ctypes.byref(pe))
        while ok:
            children_map.setdefault(int(pe.th32ParentProcessID), []).append(int(pe.th32ProcessID))
            ok = kernel32.Process32NextW(snap, ctypes.byref(pe))
    finally:
        kernel32.CloseHandle(snap)

    desc: List[int] = []
    stack = list(children_map.get(root_pid, []))
    seen = {root_pid}
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        desc.append(p)
        stack.extend(children_map.get(p, []))
    return desc


def _linux_process_rss_bytes(pid: int) -> Tuple[int, int]:
    status = Path(f"/proc/{pid}/status")
    if not status.exists():
        return 0, 0
    rss_kb, hwm_kb = 0, 0
    try:
        for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = int(line.split()[1])
    except Exception:
        return 0, 0
    return rss_kb * 1024, max(hwm_kb, rss_kb) * 1024


def _linux_descendant_pids(root_pid: int) -> List[int]:
    children_map: Dict[int, List[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            for line in (entry / "status").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("PPid:"):
                    ppid = int(line.split()[1])
                    children_map.setdefault(ppid, []).append(pid)
                    break
        except Exception:
            continue
    desc: List[int] = []
    stack = list(children_map.get(root_pid, []))
    seen = {root_pid}
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        desc.append(p)
        stack.extend(children_map.get(p, []))
    return desc


def get_system_free_ram_gib() -> Optional[float]:
    """Return current OS free/available physical RAM in GiB (Windows GlobalMemoryStatusEx / Linux /proc/meminfo)."""
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
        k32.GlobalMemoryStatusEx.restype = wintypes.BOOL
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if k32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return round(float(st.ullAvailPhys) / float(1024 ** 3), 3)
        return None
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / float(1024 ** 2), 3)
        except Exception:
            return None
    return None


def sample_process_tree_rss_mib(pid: Optional[int] = None) -> Dict[str, Any]:
    """Measure current & OS-reported peak RSS (MiB) for this process plus any child worker processes."""
    root = os.getpid() if pid is None else int(pid)
    if sys.platform == "win32":
        self_cur, self_peak = _win32_process_rss_bytes(root)
        desc = _win32_descendant_pids(root)
        child_cur = sum(_win32_process_rss_bytes(c)[0] for c in desc)
        child_peak = sum(_win32_process_rss_bytes(c)[1] for c in desc)
    elif sys.platform.startswith("linux"):
        self_cur, self_peak = _linux_process_rss_bytes(root)
        desc = _linux_descendant_pids(root)
        child_cur = sum(_linux_process_rss_bytes(c)[0] for c in desc)
        child_peak = sum(_linux_process_rss_bytes(c)[1] for c in desc)
    else:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; POSIX others report KiB
        scale = 1 if sys.platform == "darwin" else 1024
        self_cur = int(ru * scale)
        self_peak = self_cur
        desc = []
        child_cur = 0
        child_peak = 0

    return {
        "pid": root,
        "worker_process_count": len(desc),
        "self_rss_mib": round(self_cur / MIB, 2),
        "self_os_peak_rss_mib": round(self_peak / MIB, 2),
        "workers_rss_mib": round(child_cur / MIB, 2),
        "total_tree_rss_mib": round((self_cur + child_cur) / MIB, 2),
        "total_tree_peak_est_mib": round((self_peak + child_peak) / MIB, 2),
    }


class PhaseResourceMonitor:
    """Context manager sampling process-tree RSS (including child workers) & CUDA allocated/reserved MiB."""

    def __init__(self, phase_name: str, *, poll_interval_s: float = 0.05) -> None:
        self.phase_name = phase_name
        self.poll_interval_s = poll_interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.start_rss: Dict[str, Any] = {}
        self.end_rss: Dict[str, Any] = {}
        self.peak_tree_rss_mib: float = 0.0
        self.max_workers_seen: int = 0
        self.wall_s: float = 0.0
        self.gpu_stats: Dict[str, Any] = {}

    def _poll(self) -> None:
        while not self._stop.is_set():
            snap = sample_process_tree_rss_mib()
            self.peak_tree_rss_mib = max(self.peak_tree_rss_mib, snap["total_tree_rss_mib"])
            self.max_workers_seen = max(self.max_workers_seen, snap["worker_process_count"])
            self._stop.wait(self.poll_interval_s)

    def __enter__(self) -> "PhaseResourceMonitor":
        self.start_rss = sample_process_tree_rss_mib()
        self.peak_tree_rss_mib = self.start_rss["total_tree_rss_mib"]
        self.max_workers_seen = self.start_rss["worker_process_count"]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.wall_s = time.perf_counter() - self._t0
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.end_rss = sample_process_tree_rss_mib()
        self.peak_tree_rss_mib = max(self.peak_tree_rss_mib, self.end_rss["total_tree_rss_mib"])
        self.max_workers_seen = max(self.max_workers_seen, self.end_rss["worker_process_count"])
        if torch.cuda.is_available():
            self.gpu_stats = snapshot_cuda_memory_mib()

    def summary(self) -> Dict[str, Any]:
        return {
            "phase": self.phase_name,
            "wall_s": round(self.wall_s, 4),
            "start_tree_rss_mib": self.start_rss.get("total_tree_rss_mib", 0.0),
            "end_tree_rss_mib": self.end_rss.get("total_tree_rss_mib", 0.0),
            "phase_peak_tree_rss_mib": round(self.peak_tree_rss_mib, 2),
            "os_lifetime_peak_rss_mib": self.end_rss.get("self_os_peak_rss_mib", 0.0),
            "max_worker_processes": self.max_workers_seen,
            "cuda_memory_mib": self.gpu_stats if self.gpu_stats else None,
        }


# ---------------------------------------------------------------------------
# GPU Memory Allocated vs Reserved + Explicit Component Breakdown (in MiB)
# ---------------------------------------------------------------------------
def snapshot_cuda_memory_mib(device: Optional[torch.device] = None) -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    dev = device if device is not None else torch.device("cuda")
    return {
        "allocated_mib": round(torch.cuda.memory_allocated(dev) / MIB, 2),
        "max_allocated_mib": round(torch.cuda.max_memory_allocated(dev) / MIB, 2),
        "reserved_mib": round(torch.cuda.memory_reserved(dev) / MIB, 2),
        "max_reserved_mib": round(torch.cuda.max_memory_reserved(dev) / MIB, 2),
    }


def model_component_memory_mib(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    *,
    kv_caches: Optional[Sequence[Any]] = None,
    transport_buffer_bytes: int = 0,
    peak_total_allocated_mib: Optional[float] = None,
) -> Dict[str, Any]:
    """Decompose memory into weights, gradients, optimizer states, transport buffers, KV cache,
    and residual activation/workspace footprint (all reported in exact MiB).
    """
    seen_data_ptrs = set()
    weight_bytes = 0
    grad_bytes = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen_data_ptrs:
            seen_data_ptrs.add(ptr)
            weight_bytes += p.numel() * p.element_size()
        if p.grad is not None:
            grad_bytes += p.grad.numel() * p.grad.element_size()
    for b in model.buffers():
        ptr = b.data_ptr()
        if ptr not in seen_data_ptrs:
            seen_data_ptrs.add(ptr)
            weight_bytes += b.numel() * b.element_size()

    opt_bytes = 0
    if optimizer is not None:
        seen_opt = set()
        for state in optimizer.state.values():
            if isinstance(state, dict):
                for val in state.values():
                    if isinstance(val, torch.Tensor) and val.data_ptr() not in seen_opt:
                        seen_opt.add(val.data_ptr())
                        opt_bytes += val.numel() * val.element_size()

    kv_alloc_bytes = 0
    kv_active_bytes = 0
    kv_transport_state_bytes = 0
    if kv_caches:
        for c in kv_caches:
            if c is None:
                continue
            if hasattr(c, "memory_breakdown"):
                mb = c.memory_breakdown()
                kv_alloc_bytes += int(mb["kv_allocated_bytes"])
                kv_active_bytes += int(mb["kv_active_bytes"])
                kv_transport_state_bytes += int(mb["transport_state_bytes"])
            elif isinstance(c, tuple) and len(c) == 2:
                k, v = c
                kv_alloc_bytes += k.numel() * k.element_size() + v.numel() * v.element_size()
                kv_active_bytes = kv_alloc_bytes

    w_mib = weight_bytes / MIB
    g_mib = grad_bytes / MIB
    o_mib = opt_bytes / MIB
    tb_mib = (transport_buffer_bytes + kv_transport_state_bytes) / MIB
    kv_mib = kv_alloc_bytes / MIB
    known_mib = w_mib + g_mib + o_mib + tb_mib + kv_mib
    act_est_mib = max(0.0, peak_total_allocated_mib - known_mib) if peak_total_allocated_mib is not None else None

    return {
        "weights_and_buffers_mib": round(w_mib, 3),
        "gradients_mib": round(g_mib, 3),
        "optimizer_states_mib": round(o_mib, 3),
        "transport_buffers_and_state_mib": round(tb_mib, 4),
        "kv_cache_allocated_mib": round(kv_mib, 3),
        "kv_cache_active_mib": round(kv_active_bytes / MIB, 3),
        "activations_and_workspace_est_mib": round(act_est_mib, 3) if act_est_mib is not None else None,
        "peak_total_allocated_mib": round(peak_total_allocated_mib, 3) if peak_total_allocated_mib is not None else None,
    }


def estimate_spin4_training_transport_buffer_mib(
    batch_size: int,
    seq_len: int,
    n_layers: int,
    n_spin4_kv_heads: int,
    head_dim: int,
) -> float:
    """Exact analytical FP32 saved transport buffers per forward pass: (gen[6] + U_L[4] + U_R[4]) * 4 bytes."""
    n_blocks = head_dim // 4
    # Saved per layer for exact Lie-algebra reverse-cumsum backward: gen (6), U_L (4), U_R (4) in FP32
    floats_per_layer = batch_size * n_spin4_kv_heads * n_blocks * seq_len * (6 + 4 + 4)
    return round((n_layers * floats_per_layer * 4) / MIB, 3)


# ---------------------------------------------------------------------------
# Latency Percentiles, Runtime Environment Disclosure & Deployment Cost
# ---------------------------------------------------------------------------
def latency_summary_ms(samples_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        return {"n_trials": 0, "median_ms": 0.0, "mean_ms": 0.0, "std_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "n_trials": int(arr.size),
        "median_ms": round(float(np.median(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def deployment_cost_metrics(
    tokens_per_second: float,
    *,
    hourly_rates_usd: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute GPU/CPU-hours and USD per 1M tokens at transparent published reference rates."""
    rates = hourly_rates_usd or {
        "cpu_4vcpu_ref_0.16_hr": 0.16,
        "nvidia_t4_ref_0.35_hr": 0.35,
        "nvidia_l4_ref_0.80_hr": 0.80,
        "nvidia_a100_80gb_ref_2.20_hr": 2.20,
    }
    if tokens_per_second <= 0.0:
        return {"hours_per_1m_tokens": None, "usd_per_1m_tokens": {k: None for k in rates}}
    hrs_per_1m = 1_000_000.0 / (tokens_per_second * 3600.0)
    return {
        "hours_per_1m_tokens": round(hrs_per_1m, 6),
        "usd_per_1m_tokens": {k: round(hrs_per_1m * r, 4) for k, r in rates.items()},
    }


def compute_config_hash(config: Dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of a canonical JSON benchmark configuration."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def collect_environment_disclosure(
    repo_root: Optional[Path] = None,
    *,
    require_clean_git: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Capture complete software, hardware, git commit, config hash, and attention-backend disclosure.

    Always fails if ``repo_root`` is provided and ``git_commit`` resolves to ``"unknown"`` when
    ``require_clean_git=True`` (or if the working tree has uncommitted changes).
    """
    git_sha = "unknown"
    git_dirty = None
    if repo_root is not None:
        if not isinstance(repo_root, (Path, str)):
            raise TypeError(
                f"repo_root must be a pathlib.Path or str, got {type(repo_root).__name__}"
            )
        root_p = Path(repo_root)
        try:
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=str(root_p), text=True, stderr=subprocess.DEVNULL
            ).strip()
            st = subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=str(root_p),
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            git_dirty = bool(st)
        except Exception:
            # Support cryptographically verified exported bundles (e.g., Colab GPU zip)
            prov_path = root_p / "PROVENANCE.json"
            if prov_path.exists():
                prov = json.loads(prov_path.read_text(encoding="utf-8"))
                hashes = prov.get("file_sha256", {})
                all_match = bool(hashes)
                for rel, expected in hashes.items():
                    fp = root_p / rel
                    if not fp.exists():
                        all_match = False
                        break
                    actual = hashlib.sha256(fp.read_bytes()).hexdigest()
                    if actual != expected:
                        all_match = False
                        break
                if all_match and len(str(prov.get("git_commit", ""))) >= 7:
                    git_sha = str(prov["git_commit"])
                    git_dirty = bool(prov.get("git_dirty", False))

    if git_sha == "unknown" or len(git_sha) < 7:
        if repo_root is not None or require_clean_git:
            raise RuntimeError("Reproducibility check failed: git_commit is 'unknown'.")
    if require_clean_git and git_dirty:
        raise RuntimeError(
            f"Reproducibility check failed: git working tree is dirty at commit {git_sha}."
        )

    def _pkg_ver(name: str) -> Optional[str]:
        try:
            mod = __import__(name)
            return str(getattr(mod, "__version__", "installed"))
        except Exception:
            return None

    triton_ver = _pkg_ver("triton")
    ort_ver = _pkg_ver("onnxruntime")
    scipy_ver = _pkg_ver("scipy")
    transformers_ver = _pkg_ver("transformers")
    datasets_ver = _pkg_ver("datasets")
    pytest_ver = _pkg_ver("pytest")

    cuda_avail = torch.cuda.is_available()
    sdpa_flags = {}
    if hasattr(torch.backends, "cuda"):
        for fn_name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled"):
            fn = getattr(torch.backends.cuda, fn_name, None)
            if callable(fn):
                try:
                    sdpa_flags[fn_name] = bool(fn())
                except Exception:
                    pass

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_sha,
        "git_dirty": git_dirty,
        "config_hash_sha256": compute_config_hash(config) if config is not None else None,
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_processor": platform.processor() or platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy_ver,
        "transformers_version": transformers_ver,
        "datasets_version": datasets_ver,
        "pytest_version": pytest_ver,
        "triton_version": triton_ver,
        "onnxruntime_version": ort_ver,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_avail else None,
        "gpu_total_vram_mib": round(torch.cuda.get_device_properties(0).total_memory / MIB, 1) if cuda_avail else None,
        "sdpa_backend_flags": sdpa_flags,
    }
