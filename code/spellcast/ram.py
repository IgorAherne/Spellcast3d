"""The PC's RAM as a new process may count on it: one reader for the hub and for the tools' launchers, which import
it into their own Pythons (stdlib only).

Windows: GlobalMemoryStatusEx. Linux: /proc/meminfo - and inside a container, where that file is the host's, no more
than the container's own: its cgroup's limit (version 2's memory.max, version 1's memory.limit_in_bytes), and of that
what the cgroup does not hold besides its file cache, which the kernel gives back on demand (as Windows counts its
standby list as available) - but for the tmpfs files and shared memory counted in that cache, which it keeps.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

MEMINFO = Path("/proc/meminfo")
# A cgroup's limit, what it uses and its statistics: version 2's files, then version 1's.
CGROUPS = ((Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current"),
            Path("/sys/fs/cgroup/memory.stat")),
           (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.stat")))


class _MemoryStatus(ctypes.Structure):
    """Windows' MEMORYSTATUSEX."""
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def total_and_free() -> tuple[int, int] | None:
    """(The RAM in all, the RAM free for new processes), in bytes; None when the system does not say."""
    try:
        return _windows() if os.name == "nt" else linux()
    except (OSError, ValueError, AttributeError):
        return None


def _windows() -> tuple[int, int] | None:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def linux() -> tuple[int, int]:
    """MemTotal and MemAvailable of MEMINFO, each no more than the container's cgroup leaves (the module's words)."""
    info = {key: int(value.split()[0]) * 1024 for key, value in
            (line.split(":", 1) for line in MEMINFO.read_text().splitlines() if ":" in line)}
    total, free = info.get("MemTotal", 0), info.get("MemAvailable", info.get("MemFree", 0))
    for limit_file, usage_file, stat_file in CGROUPS:
        try:
            limit = limit_file.read_text().strip()
        except OSError:
            continue
        if limit.isdigit() and int(limit) < total:
            total = int(limit)
            try:
                used = int(usage_file.read_text().strip())
                stat = dict(line.split() for line in stat_file.read_text().splitlines() if len(line.split()) == 2)
                free = min(free, max(0, total - (used - _given_back(stat))))
            except (OSError, ValueError):
                free = min(free, total)
        break
    return total, free


def _given_back(stat: dict[str, str]) -> int:
    """What the kernel gives back of a cgroup's use on demand: its file cache without the tmpfs files and shared
    memory counted in it (version 2's names, else version 1's)."""
    cache, shared = ("file", "shmem") if "file" in stat else ("total_cache", "total_shmem")
    return max(0, int(stat.get(cache, 0)) - int(stat.get(shared, 0)))


def free_mb() -> int | None:
    """The RAM free for new processes, in MB; None when the system does not say."""
    both = total_and_free()
    return None if both is None else both[1] // 2 ** 20


def total_mb() -> int | None:
    """The PC's RAM as Windows counts it (ullTotalPhys): what is installed less what the hardware keeps for itself,
    so a little under the 16 / 24 / 32 GB on the box. None when the system does not say."""
    both = total_and_free()
    return None if both is None else both[0] // 2 ** 20


# Windows lets programs commit no more than its RAM and page files hold together (the commit limit). A process is
# charged for its private memory, its page-locked memory AND its video memory: a cudaMalloc beyond what is left fails
# although the card has room. A page file that Windows manages grows towards three times the RAM (no more than an
# eighth of its drive, and as far as the drive has room) when programs need it; one of a size set by hand grows to
# the maximum set, a fixed one never: a small fixed page file is what makes the limit tight. Linux hands out memory
# as it is used and charges nothing for video memory, so there is no such limit to plan for (page-locked memory
# stays bounded by free RAM).
# For tests, SPELLCAST_COMMIT_LIMIT_MB holds each process to a limit of its own, as a Windows job object can: Windows'
# figures do not show a job's limit, so the processes held to one are told this way.
COMMIT_LIMIT_ENV = "SPELLCAST_COMMIT_LIMIT_MB"
PAGING_KEY = r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management"
MANAGED_GROWTH = 3                  # times the RAM: a managed page file's largest size ...
MANAGED_LEAST_MB = 4096             # ... at the least this ...
MANAGED_DRIVE_SHARE = 8             # ... and no more than its drive's size divided by this
DRIVE_KEPT_MB = 1024                # what a page file's growth leaves free on its drive


class _Counters(ctypes.Structure):
    """Windows' PROCESS_MEMORY_COUNTERS_EX."""
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + \
               [(name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                     "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                     "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                                                     "PrivateUsage")]


def committed_mb(pid: int | None = None) -> int | None:
    """MB a process (None: this one) has committed - Windows only; None elsewhere or when it cannot be read."""
    if os.name != "nt":
        return None
    kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(-1) if pid is None else ctypes.c_void_p(kernel32.OpenProcess(0x1000, False, pid))
    if not handle.value:
        return None
    counters = _Counters()
    counters.cb = ctypes.sizeof(counters)
    try:
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return counters.PrivateUsage // 2 ** 20
    finally:
        if pid is not None:
            kernel32.CloseHandle(handle)


def page_files() -> list[str]:
    """Windows' page file settings, one "<path> <least MB> <most MB>" each ("0 0": managed by Windows; "?:\\..." alone:
    managed on every drive); [] when there is none or the setting cannot be read."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, PAGING_KEY) as key:
            value, _ = winreg.QueryValueEx(key, "PagingFiles")
    except OSError:
        return []
    return [entry for entry in (value if isinstance(value, list) else [value]) if entry.strip()]


def _on_disk(path: str) -> tuple[int, int, int]:
    """(The page file's size now, its drive's free room, its drive's size), in MB."""
    import shutil
    try:
        size = os.stat(path).st_size // 2 ** 20
    except OSError:
        size = 0
    try:
        usage = shutil.disk_usage(os.path.splitdrive(path)[0] + "\\")
    except OSError:
        return size, 0, 0
    return size, usage.free // 2 ** 20, usage.total // 2 ** 20


def page_file_growth_mb(settings: list[str], ram_mb: int, on_disk=_on_disk) -> int:
    """MB the page files can still grow by (see COMMIT_LIMIT_ENV's words): settings as page_files gives them,
    on_disk(path) -> (size now, drive free, drive size)."""
    growth = 0
    for entry in settings:
        words = entry.split()
        path = words[0] if words else ""
        if path.startswith("?:"):
            path = os.environ.get("SystemDrive", "C:") + path[2:]
        least, most = (int(words[1]), int(words[2])) if len(words) >= 3 and words[1].isdigit() and \
            words[2].isdigit() else (0, 0)
        size, free, drive = on_disk(path)
        if most == 0:                       # managed by Windows
            most = min(max(MANAGED_GROWTH * ram_mb, MANAGED_LEAST_MB), drive // MANAGED_DRIVE_SHARE)
        growth += max(0, min(most - size, free - DRIVE_KEPT_MB))
    return growth


def commit_free_mb() -> int | None:
    """MB this process may still commit: Windows' commit limit less what every program has committed, plus what the
    page files can still grow by (and no more than COMMIT_LIMIT_ENV leaves it). None where there is no such limit
    (Linux) or the system does not say."""
    if os.name != "nt":
        return None
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    try:
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
    except (OSError, AttributeError):
        return None
    free = (int(status.ullAvailPageFile) // 2 ** 20
            + page_file_growth_mb(page_files(), int(status.ullTotalPhys) // 2 ** 20))
    limit, own = os.environ.get(COMMIT_LIMIT_ENV, "").strip(), committed_mb()
    if limit.isdigit() and own is not None:
        free = min(free, max(0, int(limit) - own))
    return free
