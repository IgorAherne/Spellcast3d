"""The graphics card's video memory as the driver counts it: one reader for the hub and for the tools' launchers, which
import it into their own Pythons (stdlib only).

"Free" here is NVML's figure, which counts every program on the card. CUDA's own (cudaMemGetInfo) is not used for it:
under Windows it is what the system grants the asking process, and it stays where it was while other programs take
gigabytes of the card. What a process holds itself comes from Windows' GPU counters ("GPU Process Memory", by their
English names: the same on any Windows language) or, on Linux, NVML's list of the card's processes.
"""

from __future__ import annotations

import ctypes
import os
import re
from collections.abc import Collection
from dataclasses import dataclass

MIB = 2 ** 20
# Kept free beside what a tool plans for: about half for what the image engine holds beyond its budget (its CUDA
# context and libraries: up to ~450 MB measured on an RTX 3060), about half for what the desktop and a browser grow by
# while a picture is made (a browser's share moved by ~0.9 GB within minutes on the same PC).
MARGIN_MB = 1024
# Other programs holding more than this when a GPU job starts: the artist is told the job may run slower. A Windows
# desktop on a 4K screen with a browser open holds 1.0-2.4 GB of the card by itself.
SHARED_WARN_MB = 2560


@dataclass(frozen=True)
class CardMemory:
    total_mb: int
    used_mb: int
    free_mb: int


class _NvMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvProcess(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gpu_instance", ctypes.c_uint),
                ("compute_instance", ctypes.c_uint)]


_nvml: ctypes.CDLL | None = None
_nvml_tried = False


def _library() -> ctypes.CDLL | None:
    """NVML, initialised once (None: no NVIDIA driver here)."""
    global _nvml, _nvml_tried
    if not _nvml_tried:
        _nvml_tried = True
        names = ([os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvml.dll"),
                  r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll"] if os.name == "nt"
                 else ["libnvidia-ml.so.1", "libnvidia-ml.so"])
        for name in names:
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            if lib.nvmlInit_v2() == 0:
                _nvml = lib
                break
    return _nvml


def visible_card() -> str:
    """The card a tool's CUDA device 0 is, as NVML can find it: the first entry of CUDA_VISIBLE_DEVICES (a UUID, or a
    number in nvidia-smi's order: the hub sets CUDA_DEVICE_ORDER=PCI_BUS_ID beside an artist's own), else "0"."""
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    return first or "0"


def _handle(card: str) -> ctypes.c_void_p | None:
    lib = _library()
    if lib is None:
        return None
    handle = ctypes.c_void_p()
    if card.upper().startswith("GPU-"):
        found = lib.nvmlDeviceGetHandleByUUID(card.encode("ascii"), ctypes.byref(handle))
    elif card.isdigit():
        found = lib.nvmlDeviceGetHandleByIndex_v2(int(card), ctypes.byref(handle))
    else:
        return None
    return handle if found == 0 else None


def card(which: str | None = None) -> CardMemory | None:
    """The card's memory as the driver counts it, every program's use in it (`which`: visible_card's kind of name;
    None: this process's own card). None where NVML cannot tell."""
    handle = _handle(which or visible_card())
    if handle is None:
        return None
    memory = _NvMemory()
    if _library().nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) != 0:
        return None
    return CardMemory(memory.total // MIB, memory.used // MIB, memory.free // MIB)


_INSTANCE = re.compile(r"pid_(\d+)_")
# Windows' per-process GPU counters, by their English names (the same on any Windows language), each instance named
# "pid_<pid>_luid_..." (an adapter, or one of its engines): their raw values, which count up (Running Time, in 100 ns)
# or stand for an amount (Dedicated Usage, in bytes).
GPU_MEMORY = r"\GPU Process Memory(*)\Dedicated Usage"
GPU_RUNNING = r"\GPU Engine(*)\Running Time"


class _RawCounter(ctypes.Structure):
    _fields_ = [("status", ctypes.c_ulong), ("time", ctypes.c_ulonglong), ("first", ctypes.c_longlong),
                ("second", ctypes.c_longlong), ("multi", ctypes.c_ulong)]


class _RawItem(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("raw", _RawCounter)]


def windows_gpu_counter(path: str) -> dict[int, int] | None:
    """{pid: the sum of the counter's raw values over the process's instances} of every process that has one (Windows'
    GPU counters: GPU_MEMORY, GPU_RUNNING); None where they cannot be read."""
    pdh = ctypes.WinDLL("pdh")
    query, counter = ctypes.c_void_p(), ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
        return None
    try:
        if (pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter)) != 0
                or pdh.PdhCollectQueryData(query) != 0):
            return None
        size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
        pdh.PdhGetRawCounterArrayW(counter, ctypes.byref(size), ctypes.byref(count), None)
        if not size.value:
            return {}
        buffer = (ctypes.c_byte * size.value)()
        if pdh.PdhGetRawCounterArrayW(counter, ctypes.byref(size), ctypes.byref(count), buffer) != 0:
            return None
        items = ctypes.cast(buffer, ctypes.POINTER(_RawItem))
        values: dict[int, int] = {}
        for i in range(count.value):
            found = _INSTANCE.match(items[i].name or "")
            if found:
                pid = int(found.group(1))
                values[pid] = values.get(pid, 0) + items[i].raw.first
        return values
    finally:
        pdh.PdhCloseQuery(query)


def _windows_dedicated() -> dict[int, int] | None:
    """{pid: MiB of dedicated video memory} of every process on any adapter."""
    held = windows_gpu_counter(GPU_MEMORY)
    return None if held is None else {pid: used // MIB for pid, used in held.items()}


def _nvml_processes(which: str) -> dict[int, int] | None:
    """{pid: MiB} of the card's compute and graphics processes as NVML lists them."""
    handle, lib = _handle(which), _library()
    if handle is None or lib is None:
        return None
    held: dict[int, int] = {}
    for name in ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetGraphicsRunningProcesses_v3"):
        count = ctypes.c_uint(64)
        listed = (_NvProcess * count.value)()
        if getattr(lib, name)(handle, ctypes.byref(count), listed) != 0:
            return None
        for entry in listed[:count.value]:
            held[entry.pid] = held.get(entry.pid, 0) + entry.used // MIB
    return held


def held_mb(pids: Collection[int], which: str | None = None) -> int | None:
    """MiB of the card these processes hold. None where it cannot be told: no reader, or (Linux) none of them in
    NVML's list - inside a container NVML names processes by the host's numbers."""
    if os.name == "nt":
        held = _windows_dedicated()
        return None if held is None else sum(held.get(pid, 0) for pid in pids)
    held = _nvml_processes(which or visible_card())
    if not held or not any(pid in held for pid in pids):
        return None
    return sum(held.get(pid, 0) for pid in pids)


def own_mb(memory: CardMemory | None = None) -> int | None:
    """MiB of its card this process holds, never more than the driver counts as used on the whole card (`memory`:
    card(), read now when not given): Windows' per-process figure can be far off (a process read 67,270 MiB on a card
    where 796 MiB were used). None where it cannot be told."""
    memory = memory or card()
    own = held_mb([os.getpid()]) if memory is not None else None
    return None if own is None else min(own, memory.used_mb)


def room_mb(margin_mb: int = MARGIN_MB) -> int | None:
    """MiB this process may plan to hold on its card: what the card has free, what the process holds already, less
    the margin. None where either cannot be told."""
    memory = card()
    own = own_mb(memory) if memory is not None else None
    return None if own is None else memory.free_mb + own - margin_mb


def others_mb(ours: Collection[int], which: str) -> tuple[int, int] | None:
    """(MiB of the card that processes other than `ours` hold, the card's total MiB), or None."""
    memory = card(which)
    held = held_mb(ours, which) if memory is not None else None
    return None if held is None else (max(0, memory.used_mb - held), memory.total_mb)
