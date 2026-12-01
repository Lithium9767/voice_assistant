"""Measure one offline model in a fresh process; report resident memory in MiB."""

import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter

from .profiles import MODELS, open_profile


def memory_mib():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged",
                 "nonpaged", "pagefile", "peak_pagefile")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"rss_mib": round(counters.rss / 2**20, 2), "peak_rss_mib": round(counters.peak_rss / 2**20, 2)}
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    values = {line.split(":", 1)[0]: int(line.split()[1]) / 1024 for line in status.splitlines()
              if line.startswith(("VmRSS:", "VmHWM:"))}
    return {"rss_mib": round(values["VmRSS"], 2), "peak_rss_mib": round(values["VmHWM"], 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--profile", choices=MODELS, default="quality")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not args.model.is_file() or args.threads < 1:
        p.error("Expected an existing GGUF and positive thread count")
    before = memory_mib()
    start = perf_counter()
    model = open_profile(str(args.model), args.profile, n_threads=args.threads, warmup=False, temperature=0.0)
    load_ms = (perf_counter() - start) * 1000
    after_load = memory_mib()
    reply = "".join(model.stream([], "给新同学说一句简短的欢迎语。"))
    if not reply.strip():
        raise RuntimeError("Model returned no text")
    result = {"platform": platform.platform(), "model": args.model.name, "profile": args.profile, "threads": args.threads,
              "file_bytes": args.model.stat().st_size, "load_ms": round(load_ms, 2),
              "before": before, "after_load": after_load, "after_one_reply": memory_mib(), "reply": reply}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.model.name, result["after_one_reply"])


if __name__ == "__main__":
    main()
