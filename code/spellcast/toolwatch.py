"""Whether a tool the hub waits for is still alive (procman's watch of its tools).

A tool can stop without ending: a CUDA error inside a native library, or a graphics driver that stopped answering,
leaves its GPU thread waiting for good while its HTTP thread still answers the hub's polls; or it dies and does not
end. Two signs catch it:

- Its Python interpreter is dying (procman.Interpreter): Windows has set its exit status although it has not ended
  (a driver tearing down a faulted CUDA context holds a process that aborted for up to a minute), or a thread of its
  own printed FATAL (faulthandler's fatal line; the hub turns faulthandler on for every tool it starts). The tool is
  dead at once then. A fatal line from a process the tool started (they share its console) or from an error the
  interpreter survived (FATAL_EXCEPTION: ctypes turns an access violation in a foreign call into an OSError) is not
  its end.
- No sign of life for SILENCE_LIMIT seconds while it owes the hub an answer: its process tree used no time on the
  graphics card, did no file reads or writes, took fewer than FAULT_FLOOR page faults a second (a file read through
  memory mapping, as the image engine reads its weights, or a PC that swaps, shows only there) and used the processor
  less than CPU_FLOOR of one core (what answering the hub's polls costs; socket traffic counts as neither read nor
  write). A tool's console writes count as file writes, so no tool may print a line per request (Instant Meshes'
  launcher keeps its server's access log quiet for that). A tool owes an answer while a request of
  the hub's to it is open, and for ASKED_WINDOW seconds after one ended (the hub polls a working tool every second
  or so: Pixal3D's batch, the bake), which also covers a start (the hub asks for its health every second). A worker
  the hub gives commands on its stdin (adapters/omnitexture.py Worker: Omni-Texture's, the detail pass) owes one
  while a command is out (Worker._call).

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

import collections
import contextlib
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Mapping

import httpx

from . import vram, winproc

log = logging.getLogger(__name__)

SUPPORTED = os.name == "nt"
# The lines faulthandler begins with: a fatal error, which always ends in an abort, and a fatal Windows exception,
# which may be caught; each is followed by the stack of every thread, headed by the thread's number (_THREAD).
FATAL, FATAL_EXCEPTION = "Fatal Python error: ", "Windows fatal exception: "
_THREAD = re.compile(r"(?:Current thread|Thread) 0x([0-9a-fA-F]+) ")
SILENCE_LIMIT = 90.0        # seconds without a sign of life while an answer is owed: the tool is stopped
SAMPLE_INTERVAL = 5.0       # seconds between two looks at a tool that owes an answer
ASKED_WINDOW = 15.0         # seconds after a request ended in which the tool still owes the next one
LATE_LOOK = 3.0             # a look this many SAMPLE_INTERVALs after the one before came late (Silence)
HISTORY_LOOKS = 6           # looks whose figures go into the log when a tool is stopped or looks stuck
STACKS_WAIT = 1.0           # seconds a dying or asked Python is given to print its threads' stacks
DUMPS, KEPT_DUMPS = "dumps", 5      # the logs folder's folder of the watch's dumps (keep_dump), how many stay
CPU_FLOOR = 0.02            # share of one core that counts as work (a polled HTTP thread: < 0.01 measured)
FAULT_FLOOR = 5.0           # page faults a second that count as work (a polled HTTP thread: < 0.5 measured; a file
                            # read through mapping at 1 MB/s: ~250, one per 4 KB page)

# How a tool ended without being asked to: it crashed (a fatal error, or it exited), or went silent.
CRASHED, SILENT = "crashed", "silent"


@dataclass(frozen=True)
class Fault:
    kind: str               # CRASHED | SILENT
    # A crash's last words, cause first: the lines that ended its log (procman.error_block), joined by " | " (a silence
    # has none: its log tells nothing of it)
    detail: str = ""

    @property
    def cause(self) -> str:
        return self.detail.split(" | ", 1)[0]

    def out_of_memory(self) -> bool:
        """Whether a crash's last words say it ran out of memory (lines it printed and recovered from before are not
        among them)."""
        return bool(_OUT_OF_MEMORY.search(self.detail))


_OUT_OF_MEMORY = re.compile(r"out of (?:\w+ )?memory|MemoryError|cannot allocate memory|not enough memory|"
                            r"paging file is too small", re.IGNORECASE)


def silent_words(who: str, seconds: float) -> str:
    """What the artist reads of a tool or worker stopped for its silence (its own advice follows)."""
    return (f"{who} stopped answering: it showed no sign of work (processor, graphics card, disk or memory) for "
            f"{seconds:.0f} s while Spellcast3D waited for it, so it was stopped")


def fatal_line(line: str) -> bool:
    """Whether a console line is faulthandler's first of a dying Python (FATAL or FATAL_EXCEPTION)."""
    return line.startswith((FATAL, FATAL_EXCEPTION))


class FatalLines:
    """A fatal line a process tree printed, as its console is read (`seen` feeds it every line, from one thread):
    the line, when it came (time.monotonic()), and the threads whose stacks followed it."""

    def __init__(self, line: str) -> None:
        self.line, self.at = line, time.monotonic()
        self.threads: list[int] = []

    @property
    def abort(self) -> bool:
        return self.line.startswith(FATAL)

    @staticmethod
    def seen(last: FatalLines | None, line: str) -> FatalLines | None:
        """The fatal line to keep after `line` (the one before: `last`)."""
        if fatal_line(line):
            return FatalLines(line)
        if last is not None and (match := _THREAD.match(line)):
            last.threads.append(int(match.group(1), 16))
        return last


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


def _process_signs(pid: int, gpu: int) -> Signs | None:
    found = winproc.figures(pid)
    return None if found is None else Signs(cpu=found[0], io=found[1], gpu=gpu, faults=found[2])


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
    it did between the last two looks (None after the first); `history`: that of the last few looks, for the log.

    `needs_card`: a tool that uses the graphics card; for it the clock runs only once its time there has been SEEN
    to grow (`card_seen`, kept for the life of the clock): where Windows' counter does not see a tool's work on the
    card, a phase that works there alone would look silent, so such a tool is never taken for dead. For such a tool
    `card_idle()` says how long it has owed an answer without time on the card, and what its processor did meanwhile:
    a card that stopped answering while a thread waits on it spinning a core shows only there.

    A look that comes much later than SAMPLE_INTERVAL (LATE_LOOK: the PC slept, or the hub stood still) starts the
    clocks again: nothing was seen in between."""

    def __init__(self, needs_card: bool = False) -> None:
        self._last: tuple[float, Mapping[int, Signs]] | None = None
        self._since: float | None = None
        self.done: Signs | None = None
        self.history: collections.deque[tuple[float, Signs]] = collections.deque(maxlen=HISTORY_LOOKS)
        self.needs_card = needs_card
        self.card_seen = False
        self._card_idle: tuple[float, float] | None = None     # (since when, processor seconds since)

    def look(self, owed: bool, found: Mapping[int, Signs] | None, now: float) -> float:
        """One more look (`found`: signs(); None, or nothing owed: the clock starts again) -> seconds of silence."""
        self.done = None
        if self._last is not None and now - self._last[0] > LATE_LOOK * SAMPLE_INTERVAL:
            self._last = None
        if not owed or not found:
            self._last = self._since = self._card_idle = None
            self.history.clear()
            return 0.0
        if self._last is None:
            self._since, self._card_idle = now, None
            self.history.clear()
        else:
            seconds = now - self._last[0]
            self.done = work(self._last[1], found)
            self.history.append((seconds, self.done))
            self.card_seen = self.card_seen or self.done.gpu > 0
            if self.needs_card and self.card_seen and self.done.gpu == 0:
                since, cpu = self._card_idle or (self._last[0], 0.0)
                self._card_idle = (since, cpu + self.done.cpu)
            else:
                self._card_idle = None
            if (self.needs_card and not self.card_seen) or lively(self._last[1], found, seconds):
                self._since = now
        self._last = (now, found)
        return now - (self._since if self._since is not None else now)

    def card_idle(self, now: float) -> tuple[float, float]:
        """(Seconds the tool has owed an answer without time on the graphics card since its work there was seen,
        processor seconds it used meanwhile); (0, 0) for a tool off the card."""
        if self._card_idle is None:
            return 0.0, 0.0
        return now - self._card_idle[0], self._card_idle[1]

    def figures(self) -> str:
        """The last looks' figures, oldest first, for the log."""
        return "; ".join(f"{seconds:.0f} s: processor {done.cpu:.2f} s, {done.io} file reads and writes, {done.faults} "
                         f"page faults, graphics card {done.gpu / 1e4:.0f} ms" for seconds, done in self.history) \
            or "none yet"


def trace(name: str, seconds: float, clock: Silence) -> None:
    """The watch's look at `name` in the log (at DEBUG: the measurements of what healthy work shows)."""
    if clock.done is not None:
        log.debug("watch %s: %.0f s without a sign of life (since the last look: processor %.3f s, %d file reads and "
                  "writes, %d page faults, graphics card %.1f ms)", name, seconds, clock.done.cpu, clock.done.io,
                  clock.done.faults, clock.done.gpu / 1e4)


def keep_evidence(name: str, why: str, clock: Silence, pid: int | None, logs_dir: Path, tag: str) -> None:
    """What a tool or worker was doing when the watch stops it or finds it stuck, for whoever reads its report: the
    last looks' figures in the hub's log, a dump of where its interpreter's threads stand (keep_dump), and the stacks
    of its Python threads in its console, where it can still print them (launchers/_stacks.py). `why`: what it did
    not do, after its name; `tag`: its name in the dump's file name."""
    log.warning("%s %s; the last looks, oldest first: %s", name, why, clock.figures())
    if pid is None or not SUPPORTED:
        return
    keep_dump(logs_dir, tag, pid)
    if winproc.ask_for_stacks(pid):
        time.sleep(STACKS_WAIT)


def keep_dump(logs_dir: Path, tag: str, pid: int) -> Path | None:
    """A dump of where a process's threads stand (winproc.write_dump), in the logs folder's DUMPS, of which the newest
    KEPT_DUMPS stay -> its path, or None when it could not be written."""
    folder = logs_dir / DUMPS
    path = folder / f"{tag}-{time.strftime('%Y%m%d-%H%M%S')}-{pid}.dmp"
    began = time.monotonic()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    if not winproc.write_dump(pid, path):
        return None
    log.warning("A dump of where the threads of %s (pid %s) stand is in %s (%.1f MB, written in %.1f s)", tag, pid,
                path, path.stat().st_size / 1e6, time.monotonic() - began)
    for old in sorted(folder.glob("*.dmp"), key=lambda f: f.stat().st_mtime)[:-KEPT_DUMPS]:
        with contextlib.suppress(OSError):
            old.unlink()
    return path
