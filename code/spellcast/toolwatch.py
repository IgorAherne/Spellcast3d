"""Whether a tool the hub waits for is still alive (procman's watch of its tools).

A tool can stop without ending: a CUDA error inside a native library, or a graphics driver that stopped answering,
leaves its GPU thread waiting for good while its HTTP thread still answers the hub's polls. Two signs catch it:

- A line of its console that begins with FATAL ("Fatal Python error: ", which CPython's faulthandler prints before
  every fatal exit; the hub turns faulthandler on for every tool it starts): the tool is dead at once, whatever its
  process still does (a faulted CUDA context can keep a process alive for a minute while the driver tears it down).
- No sign of life for SILENCE_LIMIT seconds while it owes the hub an answer: its process tree used no time on the
  graphics card, did no file reads or writes, took fewer than FAULT_FLOOR page faults a second (a file read through
  memory mapping, as the image engine reads its weights, or a PC that swaps, shows only there) and used the processor
  less than CPU_FLOOR of one core (what answering the hub's polls costs; socket traffic counts as neither read nor
  write). A tool's console writes count as file writes, so no tool may print a line per request (Instant Meshes'
  launcher keeps its server's access log quiet for that). A tool owes an answer while a request of
  the hub's to it is open, and for ASKED_WINDOW seconds after one ended (the hub polls a working tool every second
  or so: Pixal3D's batch, the bake), which also covers a start (the hub asks for its health every second). A worker
  the hub gives commands on its stdin (adapters/omnitexture.py Worker: Omni-Texture's, the detail pass) owes one
  while a command is out (guard).

The silence watch runs on Windows only (SUPPORTED): there each process's time on the graphics card can be read. For
a tool that uses the card the clock runs only once that time was seen to grow for its processes (Silence.needs_card):
a counter blind to its work never gets it stopped. A tool whose adapter says it is not stopped when silent
(ToolAdapter.stopped_when_silent) is watched all the same, and its silence only noted in the log. Linux
has no such counter here, and CUDA may spin a core while it waits on a dead card, so processor time proves nothing
there; the tools' own timeouts stand. A tool that runs slowly because other programs took the graphics card's memory
(its weights then cross the PCIe bus: the card at a few per cent, the processor near idle) still uses the card every
second, so it is never taken for dead.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Collection, Mapping

import httpx

from . import vram

log = logging.getLogger(__name__)

SUPPORTED = os.name == "nt"
FATAL = "Fatal Python error: "
SILENCE_LIMIT = 90.0        # seconds without a sign of life while an answer is owed: the tool is stopped
SAMPLE_INTERVAL = 5.0       # seconds between two looks at a tool that owes an answer
ASKED_WINDOW = 15.0         # seconds after a request ended in which the tool still owes the next one
CPU_FLOOR = 0.02            # share of one core that counts as work (a polled HTTP thread: < 0.01 measured)
FAULT_FLOOR = 5.0           # page faults a second that count as work (a polled HTTP thread: < 0.5 measured; a file
                            # read through mapping at 1 MB/s: ~250, one per 4 KB page)

# How a tool ended without being asked to: it crashed (a fatal error, or it exited), or went silent.
CRASHED, SILENT = "crashed", "silent"


@dataclass(frozen=True)
class Fault:
    kind: str               # CRASHED | SILENT
    detail: str = ""        # a crash's last words, from its log (a silence has none: its log tells nothing of it)

    def out_of_memory(self) -> bool:
        """Whether a crash's last words say it ran out of memory (words for the artist only: the run's log may hold
        such a line it recovered from, long before it crashed)."""
        return bool(_OUT_OF_MEMORY.search(self.detail))


_OUT_OF_MEMORY = re.compile(r"out of memory|ran out of", re.IGNORECASE)


# ---- what the hub has asked the tools ---------------------------------------------------------------

class _Asked:
    """The hub's requests to the tools, by the port they went to: how many are open, and when the last one ended."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: dict[int, int] = {}
        self._ended: dict[int, float] = {}

    def begin(self, port: int) -> None:
        with self._lock:
            self._open[port] = self._open.get(port, 0) + 1

    def end(self, port: int) -> None:
        with self._lock:
            self._open[port] = max(0, self._open.get(port, 0) - 1)
            self._ended[port] = time.monotonic()

    def owed(self, port: int | None, now: float | None = None) -> bool:
        """Whether the tool on `port` owes the hub an answer: a request is open, or one ended within ASKED_WINDOW."""
        if port is None:
            return False
        now = time.monotonic() if now is None else now
        with self._lock:
            return self._open.get(port, 0) > 0 or now - self._ended.get(port, float("-inf")) < ASKED_WINDOW


ASKED = _Asked()
_LOCAL = ("127.0.0.1", "localhost")


class _Counted(httpx.AsyncByteStream):
    """A response's body; the request ends for ASKED when it is closed (read in full, or dropped)."""

    def __init__(self, stream: Any, port: int):
        self._stream, self._port, self._open = stream, port, True

    async def __aiter__(self):  # type: ignore[override]
        async for chunk in self._stream:
            yield chunk

    async def aclose(self) -> None:
        try:
            await self._stream.aclose()
        finally:
            if self._open:
                self._open = False
                ASKED.end(self._port)


class AskedTransport(httpx.AsyncHTTPTransport):
    """The hub's HTTP transport: every request to a port on this PC is noted in ASKED while it is open."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        port = request.url.port
        if request.url.host not in _LOCAL or port is None:
            return await super().handle_async_request(request)
        ASKED.begin(port)
        try:
            response = await super().handle_async_request(request)
        except BaseException:
            ASKED.end(port)
            raise
        response.stream = _Counted(response.stream, port)
        return response


# ---- signs of life ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Signs:
    """What one process has done so far (each counts up): processor seconds, file reads and writes, page faults, and
    100 ns units of time on any engine of the graphics card."""
    cpu: float
    io: int
    gpu: int
    faults: int = 0


if SUPPORTED:
    from ctypes import wintypes

    class _IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    _k32.GetProcessIoCounters.argtypes = [wintypes.HANDLE, ctypes.POINTER(_IoCounters)]

    class _MemoryCounters(ctypes.Structure):
        """PROCESS_MEMORY_COUNTERS."""
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    _k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MemoryCounters), wintypes.DWORD]
    _QUERY_LIMITED_INFORMATION, _VM_READ = 0x1000, 0x0010


def _process_signs(pid: int, gpu: int) -> Signs | None:
    handle = _k32.OpenProcess(_QUERY_LIMITED_INFORMATION | _VM_READ, False, pid)
    if not handle:
        return None                 # gone meanwhile
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        io = _IoCounters()
        memory = _MemoryCounters(cb=ctypes.sizeof(_MemoryCounters))
        if (not _k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times))
                or not _k32.GetProcessIoCounters(handle, ctypes.byref(io))
                or not _k32.K32GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.cb)):
            return None
        kernel, user = ((t.dwHighDateTime << 32 | t.dwLowDateTime) for t in times[2:])
        return Signs(cpu=(kernel + user) / 1e7, io=io.ReadOperationCount + io.WriteOperationCount, gpu=gpu,
                     faults=memory.PageFaultCount)
    finally:
        _k32.CloseHandle(handle)


def signs(pids: Collection[int]) -> dict[int, Signs] | None:
    """{pid: Signs} of the processes that still run; None where they cannot be told (not Windows, or no GPU
    counters: then nothing would say that a slow tool still works on the card)."""
    if not SUPPORTED:
        return None
    running = vram.windows_gpu_counter(vram.GPU_RUNNING)
    if running is None:
        return None
    found = {pid: _process_signs(pid, running.get(pid, 0)) for pid in pids}
    return {pid: s for pid, s in found.items() if s is not None}


def work(before: Mapping[int, Signs], after: Mapping[int, Signs]) -> Signs:
    """What the processes that were there at both looks did between them."""
    common = [pid for pid in after if pid in before]
    return Signs(cpu=sum(after[pid].cpu - before[pid].cpu for pid in common),
                 io=sum(after[pid].io - before[pid].io for pid in common),
                 gpu=sum(after[pid].gpu - before[pid].gpu for pid in common),
                 faults=sum(after[pid].faults - before[pid].faults for pid in common))


def lively(before: Mapping[int, Signs], after: Mapping[int, Signs], seconds: float) -> bool:
    """Whether the processes did any work between two looks `seconds` apart (a process that came meanwhile did)."""
    if any(pid not in before for pid in after):
        return True
    done = work(before, after)
    return (done.gpu > 0 or done.io > 0 or done.cpu > CPU_FLOOR * seconds
            or done.faults > FAULT_FLOOR * seconds)


class Silence:
    """How long one process tree has owed an answer without a sign of life, from the looks it is given. `done`: what
    it did between the last two looks (None after the first), for the log.

    `needs_card`: a tool that uses the graphics card; for it the clock runs only once its time there has been SEEN
    to grow (`card_seen`, kept for the life of the clock): where Windows' counter does not see a tool's work on the
    card, a phase that works there alone would look silent, so such a tool is never taken for dead."""

    def __init__(self, needs_card: bool = False) -> None:
        self._last: tuple[float, Mapping[int, Signs]] | None = None
        self._since: float | None = None
        self.done: Signs | None = None
        self.needs_card = needs_card
        self.card_seen = False

    def look(self, owed: bool, found: Mapping[int, Signs] | None, now: float) -> float:
        """One more look (`found`: signs(); None, or nothing owed: the clock starts again) -> seconds of silence."""
        self.done = None
        if not owed or not found:
            self._last = self._since = None
            return 0.0
        if self._last is not None:
            self.done = work(self._last[1], found)
            self.card_seen = self.card_seen or self.done.gpu > 0
        unproven = self.needs_card and not self.card_seen
        if self._last is None or unproven or lively(self._last[1], found, now - self._last[0]):
            self._since = now
        self._last = (now, found)
        return now - (self._since if self._since is not None else now)


def trace(name: str, seconds: float, clock: Silence) -> None:
    """The watch's look at `name` in the log (at DEBUG: the measurements of what healthy work shows)."""
    if clock.done is not None:
        log.debug("watch %s: %.0f s without a sign of life (since the last look: processor %.3f s, %d file reads and "
                  "writes, %d page faults, graphics card %.1f ms)", name, seconds, clock.done.cpu, clock.done.io,
                  clock.done.faults, clock.done.gpu / 1e4)


def guard(tree: Callable[[], Collection[int]], done: threading.Event, silent: Callable[[float], None],
          clock: Silence, name: str = "") -> None:
    """Watch a process tree that owes an answer until `done` is set (a thread's target): `silent(seconds)`, once,
    when it showed no sign of life for SILENCE_LIMIT seconds. `tree`: its processes now; `clock`: the process's own
    for its life (it keeps whether its work on the card was seen). Nothing where SUPPORTED is not."""
    if not SUPPORTED:
        return
    clock.look(False, None, time.monotonic())       # (counted from this answer's start)
    while not done.wait(SAMPLE_INTERVAL):
        seconds = clock.look(True, signs(tree()), time.monotonic())
        trace(name, seconds, clock)
        if seconds >= SILENCE_LIMIT:
            silent(seconds)
            return
