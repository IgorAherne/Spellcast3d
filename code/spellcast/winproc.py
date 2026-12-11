"""The Windows calls the hub makes about processes, declared once: kernel32's prototypes (one WinDLL of its own, so
these argtypes never affect ctypes.windll users elsewhere), the structures they fill, and the figures read with them
(procman.py starts, ends and watches the tools with these; toolwatch.py reads their signs of life).

Importable everywhere; the calls exist on Windows only (WINDOWS)."""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from pathlib import Path

log = logging.getLogger(__name__)

WINDOWS = os.name == "nt"
STILL_ACTIVE = 259                  # GetExitCodeProcess's "no exit status yet"
QUERY_LIMITED_INFORMATION = 0x1000
_QUERY_INFORMATION, _VM_READ = 0x0400, 0x0010
_THREAD_QUERY_LIMITED_INFORMATION = 0x0800
_EVENT_MODIFY_STATE = 0x0002
# What a dump keeps (MINIDUMP_TYPE): every thread's stack and registers with the list of loaded modules
# (MiniDumpNormal), and each thread's processor time (MiniDumpWithThreadInfo): a few MB, whatever the process holds.
_DUMP_STACKS = 0x00000000 | 0x00001000

if WINDOWS:
    from ctypes import wintypes

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class MemoryCounters(ctypes.Structure):
        """PROCESS_MEMORY_COUNTERS."""
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    class ProcessEntry(ctypes.Structure):
        """PROCESSENTRY32W."""
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for _name, _args, _result in (
            ("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            ("OpenThread", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            ("CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
            ("GetExitCodeProcess", [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
            ("GetProcessIdOfThread", [wintypes.HANDLE], wintypes.DWORD),
            ("GetProcessTimes", [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4, wintypes.BOOL),
            ("GetProcessIoCounters", [wintypes.HANDLE, ctypes.POINTER(IoCounters)], wintypes.BOOL),
            ("K32GetProcessMemoryInfo", [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD],
             wintypes.BOOL),
            ("CreateToolhelp32Snapshot", [wintypes.DWORD, wintypes.DWORD], wintypes.HANDLE),
            ("Process32FirstW", [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)], wintypes.BOOL),
            ("Process32NextW", [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)], wintypes.BOOL),
            ("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
            ("SetInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD],
             wintypes.BOOL),
            ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            ("GetConsoleProcessList", [ctypes.POINTER(wintypes.DWORD), wintypes.DWORD], wintypes.DWORD),
            ("SetErrorMode", [wintypes.UINT], wintypes.UINT),
            ("OpenEventW", [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
            ("SetEvent", [wintypes.HANDLE], wintypes.BOOL)):
        _function = getattr(k32, _name)
        _function.argtypes, _function.restype = _args, _result
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    ntdll.NtResumeProcess.restype = ctypes.c_long


def processes() -> list[tuple[int, int, str]]:
    """(pid, parent pid, program file name) of every process, from one snapshot."""
    found: list[tuple[int, int, str]] = []
    snapshot = k32.CreateToolhelp32Snapshot(0x2, 0)        # TH32CS_SNAPPROCESS
    if not snapshot or snapshot == wintypes.HANDLE(-1).value:
        return found
    try:
        entry = ProcessEntry(dwSize=ctypes.sizeof(ProcessEntry))
        more = k32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            found.append((entry.th32ProcessID, entry.th32ParentProcessID, entry.szExeFile))
            more = k32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snapshot)
    return found


def figures(pid: int) -> tuple[float, int, int] | None:
    """What a process has done so far: (processor seconds, file reads and writes, page faults); None when it is gone
    or cannot be read."""
    handle = k32.OpenProcess(QUERY_LIMITED_INFORMATION | _VM_READ, False, pid)
    if not handle:
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        io = IoCounters()
        memory = MemoryCounters(cb=ctypes.sizeof(MemoryCounters))
        if (not k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times))
                or not k32.GetProcessIoCounters(handle, ctypes.byref(io))
                or not k32.K32GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.cb)):
            return None
        kernel, user = ((t.dwHighDateTime << 32 | t.dwLowDateTime) for t in times[2:])
        return (kernel + user) / 1e7, io.ReadOperationCount + io.WriteOperationCount, memory.PageFaultCount
    finally:
        k32.CloseHandle(handle)


def exit_status(handle: int) -> int | None:
    """A process's exit status, None while it has none. Windows sets it as the process begins to end, before the
    process has ended: a process that aborted and is held at its end (by a driver that tears down its graphics-card
    context) has it already."""
    code = wintypes.DWORD()
    if not k32.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == STILL_ACTIVE:
        return None
    return code.value


def thread_process(tid: int) -> int | None:
    """The process a running thread belongs to; None when no such thread runs."""
    handle = k32.OpenThread(_THREAD_QUERY_LIMITED_INFORMATION, False, tid)
    if not handle:
        return None
    try:
        return k32.GetProcessIdOfThread(handle) or None
    finally:
        k32.CloseHandle(handle)


def ask_for_stacks(pid: int) -> bool:
    """Ask a tool's interpreter to print the stacks of its Python threads into its console (launchers/_stacks.py)
    -> whether it could be asked: it answers that way, and still runs."""
    if not WINDOWS:
        return False
    event = k32.OpenEventW(_EVENT_MODIFY_STATE, False, f"Local\\spellcast-stacks-{pid}")
    if not event:
        return False
    try:
        return bool(k32.SetEvent(event))
    finally:
        k32.CloseHandle(event)


_dbghelp_lock = threading.Lock()        # (dbghelp's functions are not safe to call from two threads at once)


def write_dump(pid: int, path: Path) -> bool:
    """A small dump of a process (_DUMP_STACKS: where each of its threads stands) written to `path` -> whether it
    was. The process is held still while it is written."""
    handle = k32.OpenProcess(_QUERY_INFORMATION | _VM_READ, False, pid)
    if not handle:
        return False
    try:
        dbghelp = ctypes.WinDLL("dbghelp", use_last_error=True)
        write = dbghelp.MiniDumpWriteDump
        write.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                          ctypes.c_void_p, ctypes.c_void_p]
        write.restype = wintypes.BOOL
        import msvcrt
        with open(path, "wb") as f, _dbghelp_lock:
            done = bool(write(handle, pid, msvcrt.get_osfhandle(f.fileno()), _DUMP_STACKS, None, None, None))
        if not done:
            log.info("No dump of process %s (error %s)", pid, ctypes.get_last_error())
            path.unlink(missing_ok=True)
        return done
    except OSError as e:
        log.info("No dump of process %s: %s", pid, e)
        return False
    finally:
        k32.CloseHandle(handle)
