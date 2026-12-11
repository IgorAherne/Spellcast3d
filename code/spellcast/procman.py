"""Tool processes: spawn, health polling, log capture, stop, GPU exclusivity.

One ToolProcess per adapter. Every tool process is put into ONE Windows Job Object with
KILL_ON_JOB_CLOSE: when the hub exits for any reason (even killed from Task Manager) Windows
closes the job handle and kills every tool, so no orphan keeps holding VRAM or RAM.

Graceful stop uses CTRL_BREAK_EVENT, which Windows only delivers to processes attached to
the sender's console. So when the hub has a console (the normal .bat launch) tools share it
(CREATE_NEW_PROCESS_GROUP, output piped, no extra window). Only a console-less hub uses
CREATE_NO_WINDOW, and then stopping skips straight from adapter.on_stop() to killing the tree.

On Linux a tool is the leader of a session of its own, the kernel kills it when the hub's process ends
(PR_SET_PDEATHSIG), a stop asks it with SIGTERM, and its tree is its process group and its descendants in /proc.

While the background installer (installer_bg.py) installs a tool, the tool's state is "installing" and
it cannot be started; a start waits until the installer has said what it installs, and an early start (start_early)
until the installer is through with the tool: waiting for the installer is no error.

A tool that dies, or goes silent, while the hub waits for it is noticed by the watch (toolwatch.py): its interpreter
dying (Interpreter: it may linger after that), an exit nobody asked for, or no sign of life for toolwatch.SILENCE_LIMIT
seconds while it owes an answer. It is then a fault (ToolProcess.fault): whoever waits on it hears of it at once
(ToolProcess.faulted; the job runner starts it again and tries its work once more), and its process tree is killed a
moment later, whatever it still does - once faulthandler's stacks are in its log, or a silent tool's evidence is kept.

GPU exclusivity concerns the uses_gpu tools only: Instant Meshes (CPU) starts and runs beside any of them, which
is how it unwraps the UVs of LATO.2's and TriFlow's clean meshes while they hold the graphics card.

Exclusivity is about the graphics card, not the processes. A tool that loads its models onto the card when it starts
(ToolAdapter.gpu_at_start: Qwen-Image, Forge, LATO.2, TriFlow) holds the card from its start, and starting one stops
every other tool that holds it. A tool that touches the card only when a job begins (Pixal3D, whose start is only its
imports) holds nothing until then: it may start early, beside the tool on the card and even while that one is busy,
so its 10-30 s of start are over by the time the artist asks for its work (warm), and a job takes the card for it
just before it runs (claim_gpu), which stops the other tool then.

A job may need the card for a program that is no tool of the hub's (lend_card: Omni-Texture's detail pass, once
Qwen-Image has painted the job's props): every tool on the card is stopped for it, and none that takes the card at
its start is started before the job gives the card back.
"""

from __future__ import annotations

import asyncio
import codecs
import collections
import contextlib
import ctypes
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, AsyncIterator, Collection, Mapping

import httpx

from . import lifeline, paths, toolwatch, winproc
from .adapters.base import StageError, ToolAdapter
from .install import progress as install_progress
from .install import state as install_state
from .settings import SettingsStore

if TYPE_CHECKING:
    from .installer_bg import BackgroundInstall

log = logging.getLogger(__name__)

NOT_INSTALLED = "not_installed"
UNSUPPORTED = "unsupported"
INSTALLING = "installing"
STOPPED = "stopped"
STARTING = "starting"
READY = "ready"
BUSY = "busy"
STOPPING = "stopping"
ERROR = "error"

LOG_RING_LINES = 2000
HEALTH_INTERVAL = 1.0       # seconds between health probes while starting
HEALTH_TIMEOUT = 5.0        # one probe
EXIT_POLL_INTERVAL = 0.5
ON_STOP_TIMEOUT = 3.0
BREAK_WAIT = 5.0            # after CTRL_BREAK_EVENT, before killing the tree
# A killed tool ends only once its driver has let go of it, and tearing down a graphics-card context - a faulted one
# above all - can take a minute. Waited for, so that the tool's next start finds the card's memory free; after it, the
# next start goes ahead all the same.
ENDING_WAIT = 120.0
# A tool that died is killed this long after it was found dying, so that the stacks of its threads, which faulthandler
# prints after its fatal line, reach its log (it is dead for the hub at once).
STACKS_WAIT = toolwatch.STACKS_WAIT
# How long the evidence of a tool the watch stops or finds stuck may take (_evidence): a dump of the image engine's
# threads holds it still while it is written.
EVIDENCE_TIMEOUT = 30.0
INTERPRETER_SEARCHES = 60   # looks for a venv launcher's interpreter (Interpreter.found; one a monitor's poll)
# Seconds after a fatal line (toolwatch.fatal_line) in which the tool must be seen dying for the line to be its end:
# a line from a process it started, or from an error it survived, leaves it as it is (Interpreter).
FATAL_WINDOW = 2.0
MAX_LOG_BYTES = 10 * 1024 * 1024
PORT_SEARCH_SPAN = 100
# Why no GPU tool starts while the installer measures the card for Pixal3D (install_wait, start).
CALIBRATION_WAIT = "Waiting for the graphics-card calibration of the 3D step to finish (a few minutes)…"
# How long a start waits for the background installer to say what it installs (it knows within a second
# or two; much longer only while an installer runs in another window).
INSTALL_SETTLE_TIMEOUT = 120.0
INSTALL_POLL = 0.5          # seconds between an early start's looks at the installer (start_early)
# Log lines worth quoting when a tool dies (last_words); the launchers' own hints ("[spellcast] Pixal3D could not
# start ...") match too, their progress lines and warnings do not.
_MEANINGFUL_LINE = re.compile(r"error|exception|failed|fatal|ran out of|out of memory|not found|missing|"
                              r"incomplete|cannot|could not|denied", re.IGNORECASE)
# What a quoted line loses: the tags a library puts before its words ("[sd.cpp ERROR] ggml - "), and every folder of
# a path (a build machine's, or the artist's own): a file keeps its name alone.
_TAGS = re.compile(r"^(?:\[[^\]]*\]\s*)+(?:[\w.]+ +- +)?")
_PATH = re.compile(r"(?:[A-Za-z]:|\\\\[^\\/\s]+)[\\/](?:[^\\/\s:\"'<>|*?]+(?: [^\\/\s:\"'<>|*?]+)*[\\/])*"
                   r"[^\\/\s:\"'<>|*?]*|(?<![\w.:/])/(?:[\w.@+-]+/)+[\w.@+-]*")


# How a stopped tool is started again, in words that fit everywhere the message is shown (the status
# line, Settings > Debugging, a prop's job error, a toast).
RESTART_HOW = "it starts by itself when you generate, or from Settings > Debugging."


class ToolError(Exception):
    """A user-facing tool problem. `status_code` becomes the HTTP status."""

    def __init__(self, message: str, status_code: int = 409):
        super().__init__(message)
        self.status_code = status_code


# ---- Windows plumbing ------------------------------------------------------------------------

_CREATE_SUSPENDED = 0x00000004
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_SUSPEND_RESUME = 0x0800

if os.name == "nt":
    from ctypes import wintypes

    from .winproc import IoCounters
    from .winproc import k32 as _k32
    from .winproc import ntdll as _ntdll

    class _BasicLimitInformation(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),          # ULONG_PTR
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _ExtendedLimitInformation(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _BasicLimitInformation),
                    ("IoInfo", IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

# SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX: Windows reports a hard error to the process
# instead of drawing a dialog for it. A process inherits the mode from the one that starts it.
_QUIET_HARD_ERRORS = 0x0001 | 0x0002 | 0x8000


class _KillOnCloseJob:
    """The hub's Job Object. The handle is deliberately never closed: the OS closes it when the
    hub process ends, and that is what kills the tools."""

    def __init__(self) -> None:
        self.handle = _k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = _ExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _k32.SetInformationJobObject(self.handle, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                                            ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())


_job: _KillOnCloseJob | None = None
_job_lock = threading.Lock()

def spawn_flags(console: bool) -> int:
    """A tool's creationflags (the module doc): a process group of its own, and no window of its own under a hub
    without a console. Windows' alone: elsewhere spawn_in_job gives the process a session of its own."""
    if os.name != "nt":
        return 0
    return subprocess.CREATE_NEW_PROCESS_GROUP | (0 if console else subprocess.CREATE_NO_WINDOW)


def spawn_in_job(argv: list[str], cwd: Path, env: dict[str, str], creationflags: int,
                 stdin: int = subprocess.DEVNULL) -> subprocess.Popen[bytes]:
    """Popen with stdout+stderr piped, started suspended, put into the kill-on-close job, then resumed. stdin:
    subprocess.PIPE for a worker that takes commands (omnitexture_worker.py).

    Starting suspended guarantees that even processes the tool spawns immediately (the venv
    launcher starts the real python.exe right away) are inside the job.
    """
    global _job
    if os.name != "nt":
        return subprocess.Popen(argv, cwd=cwd, env=env, stdin=stdin, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=lifeline.tie())
    with _job_lock:
        if _job is None:
            _job = _KillOnCloseJob()
    # A tool that cannot start (a DLL that fails to initialise: exit code 0xc0000142) or crashes then ends at once,
    # with its exit code in the log, instead of standing behind a Windows dialog until the hub kills it.
    _k32.SetErrorMode(_QUIET_HARD_ERRORS)
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=stdin, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, creationflags=creationflags | _CREATE_SUSPENDED)
    handle = _k32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE | _PROCESS_SUSPEND_RESUME, False, proc.pid)
    if not handle:
        proc.kill()
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not _k32.AssignProcessToJobObject(_job.handle, handle):
            log.warning("Could not put process %s into the hub's job object (error %s); it may outlive "
                        "the hub if the hub crashes.", proc.pid, ctypes.get_last_error())
        status = _ntdll.NtResumeProcess(handle)
        if status != 0:
            proc.kill()
            raise OSError(f"could not resume the new process (NTSTATUS {status & 0xFFFFFFFF:#010x})")
    finally:
        _k32.CloseHandle(handle)
    return proc


def hub_has_console() -> bool:
    if os.name != "nt":
        try:
            return sys.stdout is not None and sys.stdout.isatty()
        except ValueError:
            return False
    return _k32.GetConsoleProcessList((wintypes.DWORD * 1)(), 1) > 0


def _children() -> dict[int, list[int]]:
    """{parent pid: its children's pids} of every process: /proc on Linux, a process snapshot on Windows."""
    children: dict[int, list[int]] = {}
    if os.name == "nt":
        for pid, parent, _ in winproc.processes():
            if pid != parent:
                children.setdefault(parent, []).append(pid)
        return children
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            with open(f"/proc/{entry.name}/stat", encoding="ascii", errors="replace") as f:
                parent = int(f.read().rsplit(")", 1)[1].split()[1])     # (the name in brackets may hold anything)
        except (OSError, ValueError, IndexError):
            continue            # gone meanwhile
        children.setdefault(parent, []).append(int(entry.name))
    return children


def descendants(pid: int) -> list[int]:
    """Every process under pid: its children, theirs, and so on."""
    children = _children()
    found, queue = [], [pid]
    while queue:
        for child in children.get(queue.pop(), []):
            if child != pid and child not in found:     # (Windows reuses the numbers of ended parents)
                found.append(child)
                queue.append(child)
    return found


def ask_to_stop(proc: subprocess.Popen[bytes], console: bool) -> bool:
    """Ask a tool to end by itself (the module doc) -> whether it could be asked."""
    try:
        if os.name != "nt":
            proc.terminate()
        elif console:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            return False
    except OSError as e:
        log.debug("Asking process %s to stop failed: %s", proc.pid, e)
    return True


def kill_tree(pid: int) -> None:
    """A process and everything it started. Windows: taskkill /T /F (the venv launcher, the real python.exe and
    theirs). Elsewhere: SIGKILL to its descendants, its process group (spawn_in_job made it a group's leader) and
    itself."""
    if os.name != "nt":
        targets = [*(descendants(pid) if os.path.isdir("/proc") else []), pid]
        with contextlib.suppress(OSError):
            os.killpg(pid, signal.SIGKILL)
        for target in targets:
            with contextlib.suppress(OSError):
                os.kill(target, signal.SIGKILL)
        return
    taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
    subprocess.run([str(taskkill), "/T", "/F", "/PID", str(pid)], stdin=subprocess.DEVNULL,
                   capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def port_is_free(port: int) -> bool:
    # Both binds are needed on Windows: a 127.0.0.1 bind succeeds even while 0.0.0.0:port is listening.
    for host in ("127.0.0.1", "0.0.0.0"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if os.name != "nt":
                # Bound as a server binds (uvicorn): a port whose last connections are still closing - a hub or a
                # tool that stopped within the minute - is free, so a new start keeps its address; a port a program
                # listens on is refused all the same. Never on Windows: there the option binds OVER a listener.
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
            except OSError:
                return False
    return True


def find_free_port(start: int, avoid: set[int] | frozenset[int] = frozenset()) -> int:
    for port in range(start, min(start + PORT_SEARCH_SPAN, 65536)):
        if port not in avoid and port_is_free(port):
            return port
    raise ToolError(f"No free network port found between {start} and {start + PORT_SEARCH_SPAN - 1}. "
                    f"Close other programs using them, or change the ports in code/settings.json.", 503)


# ---- tool output capture ------------------------------------------------------------------------

class _OutputPump(threading.Thread):
    """Reads a tool's merged stdout/stderr into the ring buffer and the log file. In the file each line begins with
    the time the hub read it (the day is in the start's header), so a start that took minutes says where they went;
    the ring buffer - the page's live log and the words of an error (last_words) - has the tool's lines as they are.

    Like a terminal, a line ended by a bare \\r (tqdm progress bars) is overwritten by the next
    one, so progress does not flood the buffer; only finished lines go to the log file.

    The last fatal line (toolwatch.FatalLines) is kept in ToolProcess.fatal, once it is in the log.
    """

    _SPLIT = re.compile(r"(\r\n|\n|\r)")

    def __init__(self, tp: ToolProcess, stream: IO[bytes], log_file: IO[str]):
        super().__init__(name=f"{tp.tool_id}-output", daemon=True)
        self.tp, self.stream, self.log_file = tp, stream, log_file

    def run(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending, overwrite = "", False
        try:
            while chunk := self.stream.read1(65536):  # type: ignore[attr-defined]
                parts = self._SPLIT.split(pending + decoder.decode(chunk))
                pending = parts[-1]
                finished = []
                with self.tp.lines_lock:
                    for text, sep in zip(parts[0:-1:2], parts[1::2]):
                        if overwrite and self.tp.lines:
                            if text or sep == "\r":
                                self.tp.lines[-1] = text
                        else:
                            self.tp.lines.append(text)
                        overwrite = sep == "\r"
                        if not overwrite:
                            finished.append(self.tp.lines[-1])
                if finished:
                    read_at = time.strftime("%H:%M:%S")
                    self.log_file.write("".join(f"{read_at} {line}\n" for line in finished))
                    self.log_file.flush()
                    for line in finished:
                        self.tp.fatal = toolwatch.FatalLines.seen(self.tp.fatal, line)
            if pending:
                self.tp.add_line(pending)
                self.log_file.write(f"{time.strftime('%H:%M:%S')} {pending}\n")
        except (OSError, ValueError) as e:
            log.debug("output pump of %s ended: %s", self.tp.tool_id, e)
        finally:
            try:
                self.log_file.close()
            except OSError:
                pass


# ---- one tool ----------------------------------------------------------------------------------

class Interpreter:
    """The Python interpreter a tool's process tree runs in, and whether it is dying: its own process, or - where it
    is started by a venv's python.exe under Windows, a launcher that runs the interpreter (a python.exe too) as its
    child, beside the console host Windows gives a process without a window - that child. The processes the tool
    starts in turn are not it."""

    def __init__(self, proc: subprocess.Popen[Any]) -> None:
        self._root = proc
        argv0 = Path(os.fsdecode(proc.args[0] if isinstance(proc.args, (list, tuple)) else proc.args))
        self._launcher = argv0.name.lower() if os.name == "nt" and (argv0.parent.parent / "pyvenv.cfg").is_file() \
            else None
        self.pid: int | None = None if self._launcher else proc.pid
        self._handle = None                 # (Windows: held, so its exit status is read, whatever ends meanwhile)
        self._searches = 0                  # looks for the launcher's child (found): it comes within a moment

    def found(self) -> int | None:
        """Its pid, once it runs (None for good where a launcher never started one: then its exit alone tells)."""
        if self.pid is None and self._searches < INTERPRETER_SEARCHES:
            self._searches += 1
            self.pid = next((pid for pid, parent, program in winproc.processes()
                             if parent == self._root.pid and program.lower() == self._launcher), None)
        if os.name == "nt" and self.pid is not None and self._handle is None:
            self._handle = winproc.k32.OpenProcess(winproc.QUERY_LIMITED_INFORMATION, False, self.pid) or None
        return self.pid

    def ending(self) -> bool:
        """Its process has ended, or is ending: Windows has set its exit status (it does as the process begins to
        end: a process held at its end, by a driver tearing down its graphics-card context, has it), Linux marks it
        exiting or a zombie."""
        if self._root.poll() is not None:
            return True
        pid = self.found()
        if pid is None:
            return False
        if os.name == "nt":
            return self._handle is not None and winproc.exit_status(self._handle) is not None
        try:
            with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
                fields = f.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            return True                     # gone
        return fields[0] in ("Z", "X") or bool(int(fields[6]) & 0x4)       # (state; flags: PF_EXITING)

    def dying(self, fatal: toolwatch.FatalLines | None) -> bool:
        """Whether it is ending, or one of its threads printed faulthandler's fatal line (`fatal`: the last fatal line
        its tree printed), which always ends in an abort, however long the abort takes."""
        return self.ending() or (fatal is not None and fatal.abort and self.printed(fatal.threads))

    def printed(self, threads: Collection[int]) -> bool:
        """Whether one of `threads` (the numbers faulthandler printed after its fatal line) runs in it. Windows only:
        there a Python thread's number is the system's."""
        pid = self.found() if os.name == "nt" else None
        return pid is not None and any(winproc.thread_process(tid) == pid for tid in threads)

    def close(self) -> None:
        if self._handle is not None:
            winproc.k32.CloseHandle(self._handle)
            self._handle = None


class ToolProcess:
    def __init__(self, adapter: ToolAdapter):
        self.adapter = adapter
        self.tool_id: str = adapter.tool_id
        self.proc: subprocess.Popen[bytes] | None = None
        self.port: int | None = None
        self.state: str = STOPPED
        self.message: str = ""
        self.busy_count = 0
        self.started_at = 0.0
        self.lines: collections.deque[str] = collections.deque(maxlen=LOG_RING_LINES)
        self.lines_lock = threading.Lock()
        self.supported_cache: tuple[bool, str] | None = None
        self.start_task: asyncio.Task[None] | None = None
        self.stop_task: asyncio.Task[None] | None = None
        self.monitor_task: asyncio.Task[None] | None = None
        self.anew_task: asyncio.Task[None] | None = None    # stopping to start anew for another wish (warm)
        self.early_task: asyncio.Task[None] | None = None   # an early start waiting for the installer (start_early)
        # A job has taken the graphics card for this process (ProcessManager.claim_gpu); a new process starts without.
        self.gpu_claimed = False
        # How the process ended without being asked to (the module doc), and the event set then; a new process gets
        # fresh ones, so whoever took `faulted` for a process hears of that process alone.
        self.fault: toolwatch.Fault | None = None
        self.faulted = asyncio.Event()
        self.kill_task: asyncio.Task[None] | None = None    # the faulted process's tree being killed
        self.silence_noted = False      # a silence of a tool the watch only observes is in the log (procman._look)
        self.card_idle_noted = False    # its time off the card while it owes an answer is in the log (procman._look)
        self.note_task: asyncio.Task[None] | None = None        # the evidence of a tool left to go on (_note)
        self.interpreter: Interpreter | None = None     # the process's Python, and whether it is dying
        self.fatal: toolwatch.FatalLines | None = None  # the last fatal line it printed (_OutputPump), until weighed

    @property
    def name(self) -> str:
        return self.adapter.display_name

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def holds_gpu(self) -> bool:
        """Whether the process has the graphics card, or is starting and takes it at once: a tool that loads its
        models at start (ToolAdapter.gpu_at_start) from its start on, any other GPU tool once a job has claimed the
        card for it (ProcessManager.claim_gpu), until it stops."""
        if not self.adapter.uses_gpu:
            return False
        if self.adapter.gpu_at_start:
            return self.alive() or self.state == STARTING
        return self.gpu_claimed and self.alive()

    def add_line(self, line: str) -> None:
        with self.lines_lock:
            self.lines.append(line)

    def tail(self, n: int) -> list[str]:
        with self.lines_lock:
            return list(self.lines)[-n:] if n > 0 else []

    def last_words(self, n: int = 3) -> str:
        """The first `n` lines of what the current run said went wrong (error_block), for error messages."""
        with self.lines_lock:
            lines = list(self.lines)
        return " | ".join(error_block(lines)[:n])


def error_block(lines: Collection[str]) -> list[str]:
    """What a tool's current run said went wrong, cause first: the meaningful lines (blank lines aside) that end the
    run - or, when it printed a fatal line (toolwatch.fatal_line), that end with that line. A tool states the cause
    first and then where it happened (a CUDA error in ggml: the error, the function, the call, the file, the fatal line).
    Tags and folders are left out (_plain), and so are warnings, progress output, traceback frames and the hub's own
    lines; [] when nothing qualifies (the process was killed, say)."""
    stripped = [line.strip() for line in lines]
    start = max((i for i, line in enumerate(stripped) if line.startswith("==== ") and " starting " in line),
                default=-1)
    run = [line for line in stripped[start + 1:] if not line.startswith("[Spellcast3D] ")]
    end = next((i + 1 for i in range(len(run) - 1, -1, -1) if toolwatch.fatal_line(run[i])), len(run))
    block: list[str] = []
    for line in reversed(run[:end]):
        if (_MEANINGFUL_LINE.search(line) and "warning" not in line.lower()
                and not line.startswith(("Traceback", 'File "'))):
            block.append(line)
        elif block and line:
            break
    return [_plain(line) for line in reversed(block)]


def _plain(line: str) -> str:
    return _PATH.sub(lambda m: re.split(r"[\\/]", m.group(0).rstrip("\\/"))[-1], _TAGS.sub("", line))


def _not_installed(tp: ToolProcess, reason: str) -> str:
    """The installer's reasons are sentences for the artist that say what to do; short ones are not."""
    if reason.endswith("."):
        return f"{tp.name} is not installed. {reason}"
    return (f"{tp.name} is not installed" + (f" ({reason})" if reason else "") +
            f". Close Spellcast3D and {paths.START_AGAIN} again to finish the installation.")


_EXIT_CODE_MEANINGS = {
    0xC0000142: "Windows could not initialise one of its DLLs when it started: usually too little free memory, or a "
                "security program",
}


def _exit_code_text(code: int) -> str:
    if 0 <= code <= 255:
        return str(code)
    if code < 0 and os.name != "nt":        # ended by a signal (Popen's -N): -9 is the kernel's out-of-memory kill
        try:
            return f"{code}: ended by {signal.Signals(-code).name}"
        except ValueError:
            return str(code)
    text = f"{code & 0xFFFFFFFF:#010x}"
    meaning = _EXIT_CODE_MEANINGS.get(code & 0xFFFFFFFF)
    return f"{text}: {meaning}" if meaning else text


class ProcessManager:
    def __init__(self, adapters: dict[str, ToolAdapter], settings: SettingsStore, client: httpx.AsyncClient,
                 *, hub_port: int | None = None, logs_dir: Path = paths.LOGS,
                 install: BackgroundInstall | None = None):
        self.tools: dict[str, ToolProcess] = {tid: ToolProcess(a) for tid, a in adapters.items()}
        self.settings = settings
        self.client = client
        self.hub_port = hub_port
        self.logs_dir = logs_dir
        self.install = install
        self._card_word: dict[str, Any] | None = None       # what free_card_for_calibration last told the installer
        self._card_lent: str | None = None      # what the card is busy with while a job has borrowed it (lend_card)
        self.console = hub_has_console()
        self._spawn_lock = asyncio.Lock()

    async def startup(self) -> None:
        """Ask every adapter whether this machine can run it (may query the GPU) once, off the event loop."""
        for tp in self.tools.values():
            try:
                tp.supported_cache = await asyncio.to_thread(tp.adapter.supported)
            except Exception:
                log.exception("%s: supported() failed; assuming it is supported", tp.tool_id)
                tp.supported_cache = (True, "")

    # ---- queries ---------------------------------------------------------------------------
    def get(self, tool_id: str) -> ToolProcess:
        tp = self.tools.get(tool_id)
        if tp is None:
            raise ToolError(f'There is no tool called "{tool_id}".', 404)
        return tp

    def _availability(self, tp: ToolProcess) -> tuple[str | None, str, bool, bool]:
        """(blocking state or None, reason, installed, supported). While the tool is being installed, the
        reason is the installer's progress in words."""
        supported, why = tp.supported_cache if tp.supported_cache is not None else (True, "")
        try:
            entry = tp.adapter.install_status()
        except Exception as e:
            entry = {"status": install_state.NOT_INSTALLED, "reason": str(e)}
        status, reason = entry.get("status"), str(entry.get("reason") or "")
        if status == install_state.UNSUPPORTED:
            return UNSUPPORTED, reason or why, False, False
        if not supported:
            return UNSUPPORTED, why, status == install_state.INSTALLED, False
        installing = self._installing(tp, status)
        if installing is not None:
            return INSTALLING, installing, False, True
        if status != install_state.INSTALLED:
            return NOT_INSTALLED, reason, False, True
        return None, "", True, True

    def _installing(self, tp: ToolProcess, install_status: Any) -> str | None:
        """What the background installer does to the tool, in words, or None when it is not installing it.
        A tool that is not installed counts as installing until the installer has said what it installs."""
        if self.install is None:
            return None
        entry = self.install.component(tp.tool_id)
        if entry is not None:
            if entry["status"] == "pending":
                return f"{tp.name} is waiting to be installed."
            fraction = entry.get("fraction")
            percent = f" ({round(fraction * 100)}%)" if fraction is not None else ""
            return f"{tp.name} is being installed{percent}" + (f": {entry['step']}" if entry.get("step") else ".")
        if install_status != install_state.INSTALLED and not self.install.settled():
            return f"{tp.name} is about to be installed."
        return None

    def install_wait(self, tool_id: str) -> str | None:
        """Why a job for the tool has to wait before it starts the tool (the background installer installs
        it, or has not said yet what it installs; a GPU tool also while the installer measures the graphics card
        for Pixal3D, so that the measurement is of a quiet card), or None when it can go ahead."""
        if self.install is None:
            return None
        if self.get(tool_id).adapter.uses_gpu and self.calibrating():
            return CALIBRATION_WAIT
        entry = self.install.component(tool_id)
        if entry is not None:
            fraction = entry.get("fraction")
            adapter = self.get(tool_id).adapter
            who = f"the {adapter.role}" if adapter.role else adapter.display_name
            return (f"Waiting for {who} to finish installing"
                    + (f" ({round(fraction * 100)}%)" if fraction is not None else "…"))
        return None if self.install.settled() else self.install.settle_message()

    def calibrating(self) -> bool:
        """Is the background installer measuring the graphics card for Pixal3D right now (its step says so)?"""
        if self.install is None:
            return False
        entry = self.install.component(paths.PIXAL3D)
        return bool(entry) and str(entry.get("step") or "").startswith(install_progress.CALIBRATING_STEP)

    def free_card_for_calibration(self, at_work: Collection[str] = (), card_file: Path = paths.CALIBRATION_CARD) -> None:
        """Called every moment while the installer runs. While it measures the card for Pixal3D (calibrating), none
        of our own tools may keep video memory: an image generator left loaded after a picture is idle, so the
        calibration's look at the card's load passes, yet it would measure in what is left of an 8 GB card. Every
        GPU tool that runs without a job is stopped (`at_work`: the tools a job starts or runs on - they finish it
        first; no new job or early start takes the card meanwhile: install_wait, start), and `card_file` tells the
        installer, which waits for it, whether the card is free of them yet."""
        if not self.calibrating():
            self._card_word = None      # the next calibration's installer is told anew
            return
        holding = [tp for tp in self.tools.values() if tp.adapter.uses_gpu and tp.alive()]
        for tp in holding:
            idle = tp.state == READY and not tp.busy_count and tp.tool_id not in at_work
            if idle and (tp.stop_task is None or tp.stop_task.done()):
                log.info("Stopping %s: the graphics card is measured for the 3D step, with nothing else on it", tp.name)
                self.request_stop(tp.tool_id)
        word = {"free": not holding, "waiting_for": [tp.name for tp in holding]}
        # (a calibration that begins removes the file: the same word is then written again)
        if word != self._card_word or not card_file.exists():
            try:
                paths.write_text_atomic(card_file, json.dumps(word))
                self._card_word = word
            except OSError as e:
                log.debug("Could not write %s: %s", card_file, e)

    def status(self, tool_id: str) -> dict[str, Any]:
        tp = self.get(tool_id)
        blocked, reason, installed, supported = self._availability(tp)
        state, message = tp.state, tp.message
        if blocked and state in (STOPPED, ERROR) and not tp.alive():
            state = blocked
            if blocked == UNSUPPORTED:
                message = reason or f"{tp.name} cannot run on this computer."
            elif blocked == INSTALLING:
                message = reason
            else:
                message = _not_installed(tp, reason)
        elif state == READY and tp.busy_count:
            state, message = BUSY, "Working…"
        starting_seconds = int(time.monotonic() - tp.started_at) if state == STARTING else None
        if state == STARTING:
            message = f"Starting {tp.name}… ({starting_seconds} s)"
        running = state in (READY, BUSY)
        return {
            "state": state, "message": message,
            # how long the start has taken so far: the page's "Loading…" lines count on from it, wherever they show
            "starting_seconds": starting_seconds,
            "port": tp.port if tp.alive() else None,
            "ui_url": f"http://127.0.0.1:{tp.port}{tp.adapter.ui_path}" if running else None,
            "display_name": tp.name, "stage": tp.adapter.stage, "uses_gpu": tp.adapter.uses_gpu,
            # whether a start puts the tool on the graphics card, and whether it is on it now (ToolProcess.holds_gpu)
            "gpu_at_start": tp.adapter.uses_gpu and tp.adapter.gpu_at_start, "holds_gpu": tp.holds_gpu(),
            "installed": installed, "supported": supported, "reason": reason,
            # {"name", "url", "noncommercial"} of a license the artist must know about (TriFlow's), else None
            "license": dict(tp.adapter.license) if tp.adapter.license else None,
        }

    def all_status(self) -> dict[str, dict[str, Any]]:
        return {tid: self.status(tid) for tid in self.tools}

    def log_tail(self, tool_id: str, n: int = 200) -> list[str]:
        return self.get(tool_id).tail(max(0, min(n, LOG_RING_LINES)))

    def set_busy(self, tool_id: str, busy: bool) -> None:
        tp = self.get(tool_id)
        tp.busy_count = max(0, tp.busy_count + (1 if busy else -1))

    # ---- start ------------------------------------------------------------------------------
    def check_available(self, tool_id: str, *, installing_ok: bool = True) -> ToolProcess:
        """Raise ToolError when the tool is not installed or cannot run on this computer; also while it is
        being installed unless `installing_ok` (a job waits for that)."""
        tp = self.get(tool_id)
        blocked, reason, _, _ = self._availability(tp)
        if blocked == UNSUPPORTED:
            raise ToolError(reason or f"{tp.name} cannot run on this computer.")
        if blocked == NOT_INSTALLED:
            raise ToolError(_not_installed(tp, reason))
        if blocked == INSTALLING and not installing_ok:
            raise ToolError(f"{reason} It can start once that is done.")
        return tp

    def start(self, tool_id: str) -> ToolProcess:
        """Begin starting a tool (non-blocking, idempotent). Raises ToolError if it cannot start. A tool that takes
        the graphics card at start stops the GPU tool that holds it (and refuses while that one is busy); one that
        takes it only at its first job starts beside it (see the module docstring)."""
        tp = self.check_available(tool_id, installing_ok=False)
        if tp.start_task and not tp.start_task.done():
            return tp
        if tp.state == READY and tp.alive():
            return tp
        if tp.adapter.uses_gpu and self.calibrating():
            raise ToolError(CALIBRATION_WAIT, 409)
        if self._card_lent and tp.adapter.uses_gpu and tp.adapter.gpu_at_start:
            raise ToolError(f"The graphics card is busy {self._card_lent}. {tp.name} can start once that is done.")
        rival = self._busy_gpu_rival(tp)
        if rival:
            raise ToolError(f"{rival.name} is busy with a job and shares the graphics card with {tp.name}. "
                            f"Wait for the job to finish (or cancel it), then try again.")
        if tp.stop_task is None or tp.stop_task.done():
            # While a stop is still running the state stays "stopping"; _start switches it later,
            # otherwise the exit watcher would report the old process's exit as a failed start.
            tp.state, tp.message, tp.started_at = STARTING, "", time.monotonic()
        tp.start_task = asyncio.create_task(self._start(tp), name=f"start-{tool_id}")
        return tp

    async def ensure_running(self, tool_id: str, wish: Mapping[str, Any] | None = None) -> ToolProcess:
        """Start the tool if needed and wait until it is ready. Safe to call concurrently. With a `wish` (a job's:
        {"stage"}), a tool that runs, or loads, for something else (ToolAdapter.serves: the image generator in
        another stage's arithmetic) and has no job on it is stopped first, and the start is for the wish - once
        more when a start already under way turns out to have been for something else."""
        tp = await self._ready(tool_id, wish)
        if wish is not None and not tp.busy_count and not tp.adapter.serves(wish, self.settings.get()):
            tp = await self._ready(tool_id, wish)
        return tp

    async def _serve(self, tool_id: str, wish: Mapping[str, Any]) -> None:
        """ensure_running's wish: a start anew already under way (warm) is waited for; a process that does not serve
        the wish is stopped; the next launch is for it."""
        tp = self.get(tool_id)
        if tp.anew_task is not None and not tp.anew_task.done():
            await asyncio.shield(tp.anew_task)
        if tp.alive() and not tp.busy_count and not tp.adapter.serves(wish, self.settings.get()):
            log.info("Starting %s anew: it was started for something else than %s", tp.name, dict(wish))
            await self.stop(tool_id)
        if not tp.alive() and not (tp.start_task and not tp.start_task.done()):
            tp.adapter.aim(wish)

    async def _ready(self, tool_id: str, wish: Mapping[str, Any] | None) -> ToolProcess:
        """The tool started (for `wish`, see _serve) and ready. Raises ToolError."""
        if wish is not None:
            await self._serve(tool_id, wish)
        tp = self.start(tool_id)
        task = tp.start_task
        if task is not None and not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
                raise ToolError(f"{tp.name} was stopped before it finished starting.") from None
        if tp.state != READY or not tp.alive():
            raise ToolError(tp.message or f"{tp.name} could not be started. See its log for details.", 503)
        return tp

    def warm(self, tool_id: str, wish: Mapping[str, Any] | None = None, *, displace: bool = False) -> bool:
        """Have a tool ready before a job asks for it (the page asks as the artist arrives at the tool's stage, and
        again when they pick something else there): a stopped one starts early (start_early: when that displaces
        nothing, unless `displace`). `wish` is what the artist is about to ask of it (ToolAdapter.aim: the image
        generator's model, and the stage whose arithmetic it takes): a tool that runs without a job but was started
        for something else (ToolAdapter.serves)
        is stopped and started anew for the wish, also in the middle of loading, so that nothing is loaded the
        artist no longer wants; a wish that comes before the process is launched replaces the one before. ->
        whether a start began (or is under way for the wish).
        Never raises for a tool that cannot start now (not installed, unsupported, in error, another tool on the
        card; one the installer still has starts when it is through, see start_early); a tool in error is started
        again by a job or from Settings > Debugging, so a start that fails is not repeated at every arrival.
        ToolError (404) only for a tool that does not exist."""
        tp = self.get(tool_id)
        wish = wish or {}
        unlaunched = tp.state == STARTING and not tp.alive()
        if unlaunched or (tp.anew_task is not None and not tp.anew_task.done()):
            tp.adapter.aim(wish)        # the launch to come takes the newest wish
            return True
        if tp.state in (STARTING, READY) and tp.alive():
            if tp.busy_count or tp.adapter.serves(wish, self.settings.get()):
                return False
            tp.adapter.aim(wish)
            log.info("Starting %s anew: it was started for something else than %s", tp.name, dict(wish))
            tp.anew_task = asyncio.create_task(self._start_anew(tp), name=f"anew-{tool_id}")
            return True
        return self.start_early(tool_id, wish=wish, displace=displace)

    async def _start_anew(self, tp: ToolProcess) -> None:
        """Stop the tool, then start it (the start cancelled by the stop is over by then)."""
        await self.stop(tp.tool_id)
        try:
            self.start(tp.tool_id)
        except ToolError as e:
            log.info("%s was not started anew: %s", tp.name, e)

    def start_early(self, tool_id: str, *, wish: Mapping[str, Any] | None = None, displace: bool = False) -> bool:
        """Start a stopped tool before a job asks for it, when that displaces nothing: a tool that takes the graphics
        card only at its first job always, one that takes it at start only while no other GPU tool holds the card or
        is busy (whatever gpu_exclusive says: such a start never puts a second tool on the card). With `displace`
        also while another GPU tool holds the card without a job on it: that one is stopped for this one as a start
        would (the job runner's hand-off between stages, jobs.NEXT_STAGE; the page's arrival at Images). Never while
        a GPU tool is busy with a job. The start is for `wish` (ToolAdapter.aim; none: the tool's default).
        While the background installer still has the tool (install_wait: it installs it, has not said yet whether it
        does, or measures the card for a GPU tool) the start waits for it, then is decided by these same rules; a
        later wish replaces the waiting one, a stop or a job that asks first drops it (drop_early_starts)."""
        tp = self.get(tool_id)
        if tp.state != STOPPED or tp.alive():
            return False
        if self.install_wait(tool_id) is not None:
            self._start_early_after_install(tp, wish, displace)
            return False
        if self._availability(tp)[0] is not None:
            return False
        if tp.adapter.uses_gpu and tp.adapter.gpu_at_start:
            others = [o for o in self.tools.values() if o is not tp and o.adapter.uses_gpu]
            if any(o.busy_count and o.alive() for o in others):
                return False
            if not displace and any(o.holds_gpu() for o in others):
                return False
        tp.adapter.aim(wish or {})
        try:
            self.start(tool_id)
        except ToolError as e:
            log.info("%s was not started early: %s", tp.name, e)
            return False
        log.info("Starting %s early, before a job asks for it", tp.name)
        return True

    def _start_early_after_install(self, tp: ToolProcess, wish: Mapping[str, Any] | None, displace: bool) -> None:
        if tp.early_task is not None and not tp.early_task.done():
            tp.early_task.cancel()
        else:
            log.info("%s starts once the installer is through with it", tp.name)
        tp.early_task = asyncio.create_task(self._early_once_installed(tp, wish, displace), name=f"early-{tp.tool_id}")

    async def _early_once_installed(self, tp: ToolProcess, wish: Mapping[str, Any] | None, displace: bool) -> None:
        while self.install_wait(tp.tool_id) is not None:
            await asyncio.sleep(INSTALL_POLL)
        self.start_early(tp.tool_id, wish=wish, displace=displace)

    def drop_early_starts(self) -> None:
        """A job asks first: the early starts waiting for the installer that would take the graphics card are
        dropped, as the page's early start is refused while jobs wait or run (server: POST /api/tools/{tool}/warm)."""
        for tp in self.tools.values():
            if tp.adapter.uses_gpu and tp.adapter.gpu_at_start and tp.early_task is not None:
                tp.early_task.cancel()

    async def claim_gpu(self, tool_id: str) -> ToolProcess:
        """Give the graphics card to a running tool just before a job runs on it: every other tool that holds the
        card is stopped first (when gpu_exclusive), then the tool holds it until it stops. A tool that took the
        card at start finds nothing left to stop; one started without it (gpu_at_start False) takes it here, at
        its first job. Idempotent; a tool that does not use the card is left as it is. Raises ToolError when the
        tool is no longer running (then nothing else is stopped), or stopped while the others were being stopped."""
        tp = self.get(tool_id)
        if not tp.adapter.uses_gpu:
            return tp
        async with self._spawn_lock:      # no start stops or spawns a tool in the middle of the claim
            if tp.state == READY and tp.alive():
                await self._free_gpu(tp)
            if tp.state != READY or not tp.alive():
                crashed = tp.state == ERROR and tp.message
                raise ToolError(tp.message if crashed else f"{tp.name} was stopped before its job could begin. "
                                                           f"Try again.", 503)
            tp.gpu_claimed = True
        return tp

    async def _free_gpu(self, tp: ToolProcess) -> None:
        """Stop every other tool that holds the graphics card (ToolProcess.holds_gpu), so `tp` has it to itself;
        nothing when gpu_exclusive is off. A tool that is running without the card (started early, before its
        first job) is left running. Called with _spawn_lock held."""
        if not tp.adapter.uses_gpu or not self.settings.get().get("gpu_exclusive", True):
            return
        for other in self.tools.values():
            if other is not tp and other.holds_gpu():
                log.info("Stopping %s to free the graphics card for %s", other.name, tp.name)
                await self.stop(other.tool_id)

    @contextlib.asynccontextmanager
    async def lend_card(self, to: str) -> AsyncIterator[None]:
        """The graphics card for a program that is no tool of the hub's, until the block ends (`to`: what the
        card is busy with then, for the artist: "making the painted views larger"). Every tool that holds the card
        is stopped first - also the tool of the job that asks, busy as it is called -, and none that takes the
        card at its start is started meanwhile (start refuses with those words; warm and start_early do nothing).
        A tool that takes the card only at a job may start beside it: jobs run one at a time."""
        async with self._spawn_lock:      # no start spawns a tool in the middle of this
            self._card_lent = to
            for other in self.tools.values():
                if other.holds_gpu():
                    log.info("Stopping %s: the graphics card is needed for %s", other.name, to)
                    await self.stop(other.tool_id)
        try:
            yield
        finally:
            self._card_lent = None

    def _busy_gpu_rival(self, tp: ToolProcess) -> ToolProcess | None:
        """The GPU tool, busy with a job, that starting `tp` would have to stop, or None. A tool that takes the
        card only at its first job stops nothing when it starts, so nothing is in its way."""
        if (not tp.adapter.uses_gpu or not tp.adapter.gpu_at_start
                or not self.settings.get().get("gpu_exclusive", True)):
            return None
        return next((o for o in self.tools.values()
                     if o is not tp and o.adapter.uses_gpu and o.busy_count and o.alive()), None)

    async def _start(self, tp: ToolProcess) -> None:
        """Stop the GPU tool that holds the card (only for a tool that takes it at start), spawn, wait for health.
        Never raises: the outcome is tp.state / tp.message."""
        try:
            if not await self._install_settled(tp):
                log.info("%s was not started: the installer has it to install", tp.name)
                tp.state, tp.message = STOPPED, ""      # waiting for the installer, not failed (status says so)
                return
            if tp.stop_task and not tp.stop_task.done():
                await asyncio.shield(tp.stop_task)
                tp.state, tp.message, tp.started_at = STARTING, "", time.monotonic()
            async with self._spawn_lock:
                if tp.adapter.gpu_at_start:
                    await self._free_gpu(tp)
                settings = self.settings.get()
                tp.state, tp.started_at = STARTING, time.monotonic()
                ready_timeout = self._spawn(tp, settings)
            await self._wait_ready(tp, ready_timeout)
        except asyncio.CancelledError:
            raise
        except ToolError as e:
            self._fail(tp, str(e))
        except Exception as e:
            log.exception("Starting %s failed", tp.tool_id)
            self._fail(tp, f"{tp.name} could not be started: {e}. If this keeps happening, close Spellcast3D "
                           f"and run {paths.LAUNCHER} again to repair the installation.")

    async def _install_settled(self, tp: ToolProcess) -> bool:
        """Wait until the background installer has said what it installs (a tool must not start while its
        files are being replaced) -> False when that includes this tool."""
        if self.install is None or self.install.settled():
            return True
        deadline = time.monotonic() + INSTALL_SETTLE_TIMEOUT
        while not self.install.settled():
            if time.monotonic() > deadline:
                raise ToolError(f"{tp.name} cannot start yet. {self.install.settle_message()}")
            await asyncio.sleep(0.2)
        if self._availability(tp)[0] == INSTALLING:
            return False
        self.check_available(tp.tool_id)       # not installed, or unsupported: that is an error
        return True

    def _spawn(self, tp: ToolProcess, settings: dict[str, Any]) -> float:
        """Launch the process; returns the adapter's ready_timeout."""
        avoid = {o.port for o in self.tools.values() if o is not tp and o.port and o.alive()}
        if self.hub_port:
            avoid.add(self.hub_port)
        port = find_free_port(int(settings["ports"][tp.tool_id]), avoid)
        try:
            spec = tp.adapter.launch_spec(port, settings)
        except StageError as e:
            raise ToolError(str(e)) from e
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.logs_dir / f"{tp.tool_id}.log"
        try:
            if log_path.stat().st_size > MAX_LOG_BYTES:
                os.replace(log_path, log_path.with_name(log_path.name + ".1"))
        except OSError:
            pass
        log_file = open(log_path, "a", encoding="utf-8", errors="replace")
        header = f"==== {time.strftime('%Y-%m-%d %H:%M:%S')} starting {tp.name} on port {port} ===="
        log_file.write(f"\n{header}\n{subprocess.list2cmdline(spec.argv)}\n")
        log_file.flush()
        tp.add_line(header)
        # A Python tool that dies prints a fatal line, with every thread's stack (toolwatch.fatal_line)
        env = {**spec.env, "PYTHONFAULTHANDLER": "1"}
        try:
            proc = spawn_in_job(spec.argv, spec.cwd, env, spawn_flags(self.console))
        except OSError as e:
            log_file.close()
            raise ToolError(f"{tp.name} could not be started ({e}). Close Spellcast3D and run "
                            f"{paths.LAUNCHER} again to repair the installation.", 503) from e
        assert proc.stdout is not None
        tp.proc, tp.port, tp.gpu_claimed = proc, port, False
        tp.fault, tp.faulted, tp.silence_noted, tp.card_idle_noted, tp.fatal = None, asyncio.Event(), False, False, None
        tp.interpreter = Interpreter(proc)
        _OutputPump(tp, proc.stdout, log_file).start()
        tp.monitor_task = asyncio.create_task(self._monitor(tp, proc), name=f"monitor-{tp.tool_id}")
        log.info("Started %s (pid %s) on port %s", tp.name, proc.pid, port)
        return float(spec.ready_timeout)

    async def _wait_ready(self, tp: ToolProcess, ready_timeout: float) -> None:
        proc = tp.proc
        deadline = time.monotonic() + ready_timeout
        while tp.proc is proc and tp.state == STARTING:
            try:
                ok = await asyncio.wait_for(tp.adapter.health(self.client, tp.base_url), HEALTH_TIMEOUT)
            except asyncio.CancelledError:
                raise
            except Exception:
                ok = False
            if ok and tp.proc is proc and tp.state == STARTING and tp.alive():
                tp.state, tp.message = READY, "Ready"
                log.info("%s is ready at %s", tp.name, tp.base_url)
                return
            if time.monotonic() > deadline:
                minutes = max(1, round(ready_timeout / 60))
                await self.stop(tp.tool_id)
                self._fail(tp, f"{tp.name} did not become ready within {minutes} minute(s), so it was stopped. "
                               f"Check its log for what went wrong, then try again: {RESTART_HOW}")
                return
            await asyncio.sleep(HEALTH_INTERVAL)

    async def _monitor(self, tp: ToolProcess, proc: subprocess.Popen[bytes]) -> None:
        """Turn an unexpected end into the error state, with the tool's own words for it: an exit, or its interpreter
        dying while its process lingers (Interpreter); and watch the process for silence while it owes the hub an
        answer (toolwatch.py)."""
        silence = toolwatch.Silence(needs_card=tp.adapter.uses_gpu)
        next_look = time.monotonic()
        while tp.proc is proc:
            if proc.poll() is not None or self._dying(tp):
                if tp.state in (STOPPING, STOPPED) or tp.fault is not None:
                    return
                await asyncio.sleep(0.3)   # let the output pump catch the final lines
                if tp.proc is not proc or tp.state in (STOPPING, STOPPED) or tp.fault is not None:
                    return
                self._crashed(tp, proc)
                return
            if toolwatch.SUPPORTED and time.monotonic() >= next_look:
                next_look = time.monotonic() + toolwatch.SAMPLE_INTERVAL
                await self._look(tp, proc, silence)
            await asyncio.sleep(EXIT_POLL_INTERVAL)

    async def _look(self, tp: ToolProcess, proc: subprocess.Popen[bytes], silence: toolwatch.Silence) -> None:
        """One look of the watch (toolwatch.Silence): a tool that has owed an answer for SILENCE_LIMIT seconds without
        a sign of life is a fault, killed once its evidence is kept (_evidence) - or, one the watch only observes
        (ToolAdapter.stopped_when_silent), noted with its evidence, once per process. A tool on the card that has
        owed an answer as long without time there while its processor worked is noted the same way, once each time
        (a card that stopped answering while a thread spins on it looks so; it is not stopped for it)."""
        owed = tp.state in (STARTING, READY) and toolwatch.ASKED.owed(tp.port)
        found = await asyncio.to_thread(lambda: toolwatch.signs([proc.pid, *descendants(proc.pid)])) if owed else None
        now = time.monotonic()
        silent = silence.look(owed, found, now)
        toolwatch.trace(tp.tool_id, silent, silence)
        if tp.proc is not proc:
            return
        idle, cpu = silence.card_idle(now)
        if idle < toolwatch.SILENCE_LIMIT:
            tp.card_idle_noted = False
        elif not tp.card_idle_noted and silent < toolwatch.SILENCE_LIMIT:
            tp.card_idle_noted = True
            self._note(tp, f"used no time on the graphics card for {idle:.0f} s while Spellcast3D waited for it, its "
                           f"processor {cpu:.0f} s; it was NOT stopped", silence)
        if silent < toolwatch.SILENCE_LIMIT:
            return
        if not tp.adapter.stopped_when_silent:          # watched, not stopped: the log says so, once per process
            if not tp.silence_noted:
                tp.silence_noted = True
                self._note(tp, f"showed no sign of work for {silent:.0f} s while Spellcast3D waited for it; it was NOT "
                               "stopped: the watch only observes it", silence)
            return
        self._fault(tp, proc, toolwatch.Fault(toolwatch.SILENT),
                    f"{toolwatch.silent_words(tp.name, silent)}; {RESTART_HOW}",
                    evidence=(f"showed no sign of life for {silent:.0f} s while Spellcast3D waited for it", silence))

    def _note(self, tp: ToolProcess, why: str, silence: toolwatch.Silence) -> None:
        """A tool that looks stuck and is left to go on: its evidence kept (_evidence), behind the watch."""
        tp.note_task = asyncio.create_task(self._evidence(tp, why, silence), name=f"note-{tp.tool_id}")

    async def _evidence(self, tp: ToolProcess, why: str, silence: toolwatch.Silence) -> None:
        """What a tool was doing when the watch stops it or finds it stuck (toolwatch.keep_evidence), kept within
        EVIDENCE_TIMEOUT: after it, whatever is to happen to the tool goes ahead."""
        pid = tp.interpreter.found() if tp.interpreter is not None else None
        try:
            await asyncio.wait_for(asyncio.to_thread(toolwatch.keep_evidence, tp.name, why, silence, pid,
                                                     self.logs_dir, tp.tool_id), EVIDENCE_TIMEOUT)
        except asyncio.TimeoutError:
            log.warning("The evidence of %s took longer than %.0f s; it goes on without", tp.name, EVIDENCE_TIMEOUT)

    @staticmethod
    def _dying(tp: ToolProcess) -> bool:
        """Whether the tool's interpreter is dying (Interpreter); a fatal line found not to be its end within
        FATAL_WINDOW is noted in the log and forgotten."""
        fatal = tp.fatal
        if tp.interpreter is not None and tp.interpreter.dying(fatal):
            return True
        if fatal is not None and time.monotonic() - fatal.at > FATAL_WINDOW:
            tp.fatal = None
            log.warning("%s printed \"%s\" but goes on: it came from a process the tool started, or from an error "
                        "it survived", tp.name, fatal.line)
        return False

    def _crashed(self, tp: ToolProcess, proc: subprocess.Popen[bytes]) -> None:
        """The tool ended, or its interpreter is dying although its process lingers: an error with the tool's own
        words for it (error_block, cause first), and its tree killed once faulthandler's stacks are in its log."""
        with tp.lines_lock:
            block = error_block(list(tp.lines))
        cause = block[0] if block else ""
        code = proc.poll()
        if code is not None:
            when = "while starting" if tp.state == STARTING else "unexpectedly"
            message = (f"{tp.name} stopped {when} (exit code {_exit_code_text(code)})" + (f": {cause}" if cause else "")
                       + f". Open its log for details, then try again: {RESTART_HOW}")
        else:
            message = f"{tp.name} stopped with an error" + (f" ({cause})" if cause else "") + f"; {RESTART_HOW}"
        self._fault(tp, proc, toolwatch.Fault(toolwatch.CRASHED, " | ".join(block)), message, kill_after=STACKS_WAIT)

    def _fault(self, tp: ToolProcess, proc: subprocess.Popen[bytes], fault: toolwatch.Fault, message: str,
               kill_after: float = 0.0, evidence: tuple[str, toolwatch.Silence] | None = None) -> None:
        """The process ended without being asked to, or must be taken as ended: the error state with `message` and
        whoever waits on it told (ToolProcess.faulted) at once; its process tree killed `kill_after` seconds later,
        once its `evidence` (why, its watch: _evidence) is kept. Once per process; a process that is being stopped or
        replaced is left as it is."""
        if tp.proc is not proc or tp.fault is not None or tp.state in (STOPPING, STOPPED):
            return
        tp.fault = fault
        self._fail(tp, message)
        tp.faulted.set()
        if proc.poll() is None:
            tp.kill_task = asyncio.create_task(self._kill_later(tp, proc, kill_after, evidence),
                                               name=f"kill-{tp.tool_id}")

    async def _kill_later(self, tp: ToolProcess, proc: subprocess.Popen[bytes], delay: float,
                          evidence: tuple[str, toolwatch.Silence] | None) -> None:
        if evidence is not None:
            await self._evidence(tp, *evidence)
        await asyncio.sleep(delay)
        if proc.poll() is None:
            log.info("Killing the process tree of %s (pid %s)", tp.name, proc.pid)
            await asyncio.to_thread(kill_tree, proc.pid)

    def _fail(self, tp: ToolProcess, message: str) -> None:
        tp.state, tp.message = ERROR, message
        log.error("%s: %s", tp.tool_id, message)
        tp.add_line(f"[Spellcast3D] {message}")

    # ---- stop -------------------------------------------------------------------------------
    def request_stop(self, tool_id: str) -> asyncio.Task[None]:
        """Begin stopping a tool (non-blocking). Concurrent requests share one stop task.

        An unfinished start is cancelled, unless the caller IS that start (ready timeout), and so is an early start
        that waits for the installer.
        """
        tp = self.get(tool_id)
        if tp.early_task is not None:
            tp.early_task.cancel()
        if tp.stop_task is None or tp.stop_task.done():
            start_task = tp.start_task
            if start_task and not start_task.done() and start_task is not asyncio.current_task():
                start_task.cancel()
            call_on_stop = tp.state == READY
            if tp.alive():
                tp.state, tp.message = STOPPING, f"Stopping {tp.name}…"
            tp.stop_task = asyncio.create_task(self._terminate(tp, call_on_stop), name=f"stop-{tool_id}")
        return tp.stop_task

    async def stop(self, tool_id: str) -> ToolProcess:
        """Stop a tool (graceful first, then kill the tree) and wait until it is gone."""
        await asyncio.shield(self.request_stop(tool_id))
        return self.get(tool_id)

    async def stop_all(self) -> None:
        await asyncio.gather(*(self.stop(tid) for tid in self.tools), return_exceptions=True)
        for tp in self.tools.values():
            if tp.monitor_task and not tp.monitor_task.done():
                tp.monitor_task.cancel()

    async def _terminate(self, tp: ToolProcess, call_on_stop: bool) -> None:
        proc = tp.proc
        if proc is None or proc.poll() is not None:
            self._gone(tp)
            return
        tp.state, tp.message = STOPPING, f"Stopping {tp.name}…"
        log.info("Stopping %s (pid %s)", tp.name, proc.pid)
        if call_on_stop:
            try:
                await asyncio.wait_for(tp.adapter.on_stop(self.client, tp.base_url), ON_STOP_TIMEOUT)
            except Exception as e:
                log.debug("%s on_stop failed: %s", tp.tool_id, e)
        faulted = tp.fault is not None          # (its tree is being killed already: nothing to ask it)
        if tp.kill_task is not None and not tp.kill_task.done():
            await asyncio.shield(tp.kill_task)  # (its stacks into the log first)
        if not faulted and proc.poll() is None and ask_to_stop(proc, self.console):
            await _wait_exit(proc, BREAK_WAIT)
        if proc.poll() is None:
            log.info("%s did not exit by itself; killing its process tree", tp.name)
            if not await asyncio.to_thread(_kill, proc):
                self._fail(tp, f"{tp.name} could not be stopped. Close Spellcast3D (this ends every tool) "
                               f"and start it again.")
                return
            await _wait_exit(proc, ENDING_WAIT)
        if proc.poll() is None:
            # Killed, and still being ended (by its driver): the next start goes ahead, the job object ends it at the
            # latest
            log.warning("%s (pid %s) has not ended %.0f s after it was killed; it is left to end by itself",
                        tp.name, proc.pid, ENDING_WAIT)
        # Gone, so the card is free: the next job claims it afresh (until then the stopping tool still held it).
        self._gone(tp)
        tp.add_line(f"[Spellcast3D] {tp.name} stopped.")
        log.info("%s stopped", tp.name)

    @staticmethod
    def _gone(tp: ToolProcess) -> None:
        if tp.interpreter is not None:
            tp.interpreter.close()
        tp.proc, tp.interpreter, tp.state, tp.message, tp.gpu_claimed = None, None, STOPPED, "", False


def _kill(proc: subprocess.Popen[bytes]) -> bool:
    """Kill a tool's process tree -> False when the system refused to end its own process. (Under Windows Popen.kill
    takes a process that is ending already, which refuses a second end, as ended.)"""
    kill_tree(proc.pid)
    try:
        proc.kill()
    except OSError:
        return proc.poll() is not None
    return True


async def _wait_exit(proc: subprocess.Popen[bytes], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while proc.poll() is None and time.monotonic() < deadline:
        await asyncio.sleep(0.1)
