"""The watch of the tools (spellcast/toolwatch.py, procman): a fatal line kills a tool at once, a tool that owes an
answer and shows no sign of life is stopped, and what the hub asked of a tool is what makes it owe one."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from spellcast import jobs, procman, toolwatch
from spellcast.adapters import omnitexture
from spellcast.adapters.base import StageError, ToolNeedsRestart
from spellcast.procman import ERROR, READY, ProcessManager, descendants
from spellcast.toolwatch import ASKED, Signs, Silence, lively
from test_core import FakeAdapter, make_settings, wait_state

windows_only = pytest.mark.skipif(not toolwatch.SUPPORTED, reason="the silence watch runs on Windows only")


# ---- signs of life ----------------------------------------------------------------------------------

def test_what_counts_as_a_sign_of_life() -> None:
    """Time on the graphics card or a file read / write always counts; processor time only above what answering the
    hub's polls costs; a process that came meanwhile counts; one that went does not."""
    before = {1: Signs(cpu=10.0, io=100, gpu=5000), 2: Signs(cpu=1.0, io=0, gpu=0)}
    still = dict(before)
    assert not lively(before, still, 5.0)
    assert lively(before, {**still, 1: Signs(cpu=10.0, io=100, gpu=5001)}, 5.0)             # a trickle on the card
    assert lively(before, {**still, 2: Signs(cpu=1.0, io=1, gpu=0)}, 5.0)                    # one file read
    polls = 0.5 * toolwatch.CPU_FLOOR * 5.0
    assert not lively(before, {**still, 1: Signs(cpu=10.0 + polls, io=100, gpu=5000)}, 5.0)
    assert lively(before, {**still, 1: Signs(cpu=10.0 + 3 * polls, io=100, gpu=5000)}, 5.0)
    # page faults: a file read through memory mapping, a PC that swaps; a polled HTTP thread's few do not count
    assert lively(before, {**still, 2: Signs(cpu=1.0, io=0, gpu=0, faults=int(2 * toolwatch.FAULT_FLOOR * 5))}, 5.0)
    assert not lively(before, {**still, 2: Signs(cpu=1.0, io=0, gpu=0, faults=2)}, 5.0)
    assert lively(before, {**still, 3: Signs(cpu=0.0, io=0, gpu=0)}, 5.0)                    # a new child
    assert not lively(before, {1: before[1]}, 5.0)                                            # one ended


def card_counter_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake tools use no graphics card: the watch of a tool "on the card" is told its counter was seen to move
    (else it never counts for them: Silence.needs_card)."""
    real = toolwatch.Silence

    def seen(needs_card: bool = False) -> toolwatch.Silence:
        clock = real(needs_card)
        clock.card_seen = True
        return clock

    monkeypatch.setattr(toolwatch, "Silence", seen)


def _looks(clock: Silence, signs: dict[int, Signs], start: float, end: float) -> float:
    """Looks SAMPLE_INTERVAL apart from `start` to `end` with the same signs -> the silence at the last."""
    silent, now = 0.0, start
    while now <= end:
        silent = clock.look(True, signs, now)
        now += toolwatch.SAMPLE_INTERVAL
    return silent


def test_a_tool_on_the_card_is_watched_only_once_its_work_there_was_seen() -> None:
    """Where the counter of the card's work never moves for a tool (blind to it), its silence never counts; once it
    moved, the clock runs as for any tool, for the life of the clock."""
    idle = {7: Signs(cpu=1.0, io=0, gpu=0)}
    assert _looks(Silence(needs_card=True), idle, 0.0, 300.0) == 0.0
    seen = Silence(needs_card=True)
    seen.look(True, idle, 0.0)
    assert seen.look(True, {7: Signs(cpu=1.0, io=0, gpu=10)}, 5.0) == 0.0 and seen.card_seen
    assert _looks(seen, {7: Signs(cpu=1.0, io=0, gpu=10)}, 10.0, 100.0) == 95.0
    assert seen.look(False, None, 105.0) == 0.0 and seen.card_seen          # kept when nothing is owed
    assert _looks(seen, idle, 110.0, 210.0) == 100.0
    assert _looks(Silence(), idle, 0.0, 100.0) == 100.0                     # a tool off the card needs no proof


def test_the_silence_clock_runs_only_while_an_answer_is_owed() -> None:
    signs = {7: Signs(cpu=1.0, io=0, gpu=0)}
    clock = Silence()
    assert _looks(clock, signs, 100.0, 190.0) == 90.0
    assert clock.look(False, None, 195.0) == 0.0         # nothing owed: it starts again
    assert clock.look(True, signs, 200.0) == 0.0
    assert clock.look(True, {7: Signs(cpu=1.0, io=0, gpu=1)}, 205.0) == 0.0        # it worked: from now
    assert _looks(clock, {7: Signs(cpu=1.0, io=0, gpu=1)}, 210.0, 250.0) == 45.0
    assert clock.look(True, None, 255.0) == 0.0          # nothing can be told: never silent


def test_a_look_that_comes_late_starts_the_clock_again() -> None:
    """The PC slept, or the hub stood still: nothing was seen in between, so none of it is silence."""
    signs = {7: Signs(cpu=1.0, io=0, gpu=0)}
    clock = Silence()
    assert _looks(clock, signs, 0.0, 60.0) == 60.0
    assert clock.look(True, signs, 60.0 + 3601) == 0.0 and clock.done is None
    assert _looks(clock, signs, 3666.0, 3661.0 + toolwatch.SILENCE_LIMIT) == toolwatch.SILENCE_LIMIT
    on_time = Silence()                                  # a look a little late still counts
    on_time.look(True, signs, 0.0)
    assert on_time.look(True, signs, toolwatch.LATE_LOOK * toolwatch.SAMPLE_INTERVAL) == \
        toolwatch.LATE_LOOK * toolwatch.SAMPLE_INTERVAL


def test_a_tool_on_the_card_that_shows_life_only_on_the_processor_is_told_apart() -> None:
    """A card that stopped answering while a thread spins on it: the processor keeps the silence clock at 0, and
    card_idle says how long the tool has done nothing on the card, and what the processor did meanwhile; the last
    looks' figures are there for the log."""
    clock = Silence(needs_card=True)
    clock.look(True, {7: Signs(cpu=0.0, io=0, gpu=0)}, 0.0)
    clock.look(True, {7: Signs(cpu=5.0, io=0, gpu=100)}, 5.0)          # its work on the card seen
    now, cpu = 5.0, 5.0
    while now < 5.0 + toolwatch.SILENCE_LIMIT:
        now, cpu = now + toolwatch.SAMPLE_INTERVAL, cpu + toolwatch.SAMPLE_INTERVAL
        assert clock.look(True, {7: Signs(cpu=cpu, io=0, gpu=100)}, now) == 0.0
    assert clock.card_idle(now) == (toolwatch.SILENCE_LIMIT, cpu - 5.0)
    assert clock.figures().count("graphics card 0 ms") == toolwatch.HISTORY_LOOKS
    clock.look(True, {7: Signs(cpu=cpu, io=0, gpu=101)}, now + toolwatch.SAMPLE_INTERVAL)
    assert clock.card_idle(now + toolwatch.SAMPLE_INTERVAL) == (0.0, 0.0)
    assert Silence().card_idle(0.0) == (0.0, 0.0)


def test_the_watchs_limits_hold_together() -> None:
    """The real values the other tests patch, in the relations the watch relies on."""
    assert toolwatch.SILENCE_LIMIT >= 10 * toolwatch.SAMPLE_INTERVAL          # many looks before a stop
    assert toolwatch.LATE_LOOK * toolwatch.SAMPLE_INTERVAL < toolwatch.SILENCE_LIMIT / 3
    assert toolwatch.ASKED_WINDOW >= 2 * toolwatch.SAMPLE_INTERVAL            # a polled tool owes between looks
    assert toolwatch.HISTORY_LOOKS * toolwatch.SAMPLE_INTERVAL >= 30
    assert 0 < toolwatch.CPU_FLOOR <= 0.05 and 0 < toolwatch.FAULT_FLOOR <= 10
    assert procman.EXIT_POLL_INTERVAL < procman.FATAL_WINDOW and procman.STACKS_WAIT < procman.FATAL_WINDOW
    assert procman.EVIDENCE_TIMEOUT < procman.ENDING_WAIT


def test_a_tool_owes_an_answer_while_asked_and_a_while_after() -> None:
    port = 65001
    assert not ASKED.owed(port)
    ASKED.begin(port)
    assert ASKED.owed(port, time.monotonic() + 3600)
    ASKED.end(port)
    now = time.monotonic()
    assert ASKED.owed(port, now) and ASKED.owed(port, now + toolwatch.ASKED_WINDOW - 1)
    assert not ASKED.owed(port, now + toolwatch.ASKED_WINDOW + 1)
    assert not ASKED.owed(None)


class _Slow(BaseHTTPRequestHandler):
    answer = threading.Event()          # the test lets it answer

    def do_GET(self) -> None:
        self.answer.wait(30)
        body = json.dumps({"ok": True}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


def test_the_hubs_transport_notes_its_requests_to_the_tools() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    async def main() -> None:
        async with httpx.AsyncClient(transport=toolwatch.AskedTransport(), trust_env=False) as client:
            request = asyncio.create_task(client.get(f"http://127.0.0.1:{port}/slow"))
            deadline = time.monotonic() + 10
            while ASKED._open.get(port) != 1:           # open while it is answered
                assert time.monotonic() < deadline and not request.done()
                await asyncio.sleep(0.01)
            _Slow.answer.set()
            assert (await request).json() == {"ok": True}
            assert ASKED._open.get(port) == 0 and ASKED.owed(port)
            closed = port + 1 if port < 65535 else 1
            with pytest.raises(httpx.HTTPError):        # a request that fails ends too
                await client.get(f"http://127.0.0.1:{closed}/none", timeout=2)
            assert ASKED._open.get(closed) == 0

    try:
        asyncio.run(main())
    finally:
        server.shutdown()
        server.server_close()


@windows_only
def test_the_signs_of_a_real_process() -> None:
    """signs() reads this process: processor time counts up, and the GPU counters can be read on this PC."""
    first = toolwatch.signs([os.getpid()])
    assert first is not None and os.getpid() in first
    deadline = time.process_time() + 0.2
    while time.process_time() < deadline:
        pass
    second = toolwatch.signs([os.getpid()])
    assert second[os.getpid()].cpu > first[os.getpid()].cpu
    assert toolwatch.signs([2 ** 31 - 3]) == {}         # a process that is not there


SLOW_MAPPED_READ = """
import mmap, sys, time
with open(sys.argv[1], "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
    print("mapped", flush=True)
    for page in range(0, len(m), 4096):     # one byte a page, ~2 MB/s: as a slow disk feeds a mapped model file
        m[page]
        if page % (64 * 4096) == 0:
            time.sleep(0.125)
"""


@windows_only
def test_a_slow_read_through_memory_mapping_is_a_sign_of_life(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """A tool reading its weights through a mapped file from a slow disk: no file reads, no graphics card, the
    processor near idle; its page faults say it works, so a silence limit shorter than the read never fires."""
    monkeypatch.setattr(toolwatch, "SILENCE_LIMIT", 2.0)
    monkeypatch.setattr(toolwatch, "SAMPLE_INTERVAL", 0.5)
    weights = tmp_path / "weights.bin"
    with open(weights, "wb") as f:
        f.truncate(16 * 2 ** 20)                # 16 MB: ~8 s at ~2 MB/s
    reader = subprocess.Popen([sys.executable, "-c", SLOW_MAPPED_READ, str(weights)], stdout=subprocess.PIPE)
    try:
        assert reader.stdout.readline().strip() == b"mapped"
        pids = lambda: [reader.pid, *descendants(reader.pid)]      # noqa: E731
        first = toolwatch.signs(pids())
        clock = toolwatch.Silence()
        clock.look(True, first, time.monotonic())
        for _ in range(10):
            time.sleep(toolwatch.SAMPLE_INTERVAL)
            assert clock.look(True, toolwatch.signs(pids()), time.monotonic()) < toolwatch.SILENCE_LIMIT, \
                "a slow mapped read was taken for silence"
        last = toolwatch.signs(pids())
        did = toolwatch.work(first, last)
        assert did.io == 0 and did.gpu == 0 and did.cpu < toolwatch.CPU_FLOOR * 5.0, did   # faults alone tell it
        assert did.faults > toolwatch.FAULT_FLOOR * 5.0, did
    finally:
        reader.kill()
        for pid in descendants(reader.pid):
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)


# ---- the words of a fault ---------------------------------------------------------------------------------

# The image engine's run before a CUDA error inside ggml, and the error as it prints it: a refusal it recovered from,
# its memory manager's warnings, then five lines (the cause, the function, the call, the file, the fatal line) and
# faulthandler's stacks. The folders are a build machine's and an artist's.
ENGINE_ABORT = [
    "==== 2026-01-01 10:00:00 starting Qwen-Image 2.1 on port 7776 ====",
    "[sd.cpp ERROR] ggml_cuda - cudaMalloc failed: out of memory",
    "[sd.cpp INFO] sampling step 3/8",
    "[sd.cpp WARNING] model_manager.cpp:2204 - model manager cannot make enough memory available on CUDA0: need "
    "3127.18 MB device / 9707.88 MB budget",
    "[sd.cpp ERROR] ggml - CUDA error: an illegal memory access was encountered",
    r"[sd.cpp ERROR] ggml -   current device: 0, in function ggml_backend_cuda_synchronize at C:\Users\Some One"
    r"\builds\sdcpp-x\ggml\src\ggml-cuda\ggml-cuda.cu:3349",
    "[sd.cpp ERROR] ggml -   cudaStreamSynchronize(cuda_ctx->stream())",
    r"C:\Users\Some One\builds\sdcpp-x\ggml\src\ggml-cuda\ggml-cuda.cu:113: CUDA error",
    "Fatal Python error: Aborted",
    "",
    "Thread 0x00003420 (most recent call first):",
    r'  File "E:\AI\spellcast3d\code\spellcast\launchers\qwen_server.py", line 2808 in run',
    "Current thread 0x00000ce4 (most recent call first):",
    r'  File "E:\AI\spellcast3d\code\spellcast\launchers\qwen_server.py", line 1773 in generate',
]


def test_a_crash_is_said_by_its_cause_without_folders() -> None:
    block = procman.error_block(ENGINE_ABORT)
    assert block == ["CUDA error: an illegal memory access was encountered",
                     "current device: 0, in function ggml_backend_cuda_synchronize at ggml-cuda.cu:3349",
                     "cudaStreamSynchronize(cuda_ctx->stream())", "ggml-cuda.cu:113: CUDA error",
                     "Fatal Python error: Aborted"]
    fault = toolwatch.Fault(toolwatch.CRASHED, " | ".join(block))
    assert fault.cause == "CUDA error: an illegal memory access was encountered"
    assert not fault.out_of_memory()            # (the refusal it recovered from is not among its last words)
    # A Python error: the exception's line, then the launcher's own hint; the folders of a path with spaces go
    assert procman.error_block(["Traceback (most recent call last):", '  File "x.py", line 3, in f', "    load()",
                                r"OSError: [Errno 28] No space left on device: 'C:\Users\Some One\out\a b\mesh.glb'",
                                "[spellcast] Pixal3D could not start (the error is above)."]) == [
        "OSError: [Errno 28] No space left on device: 'mesh.glb'", "Pixal3D could not start (the error is above)."]
    assert procman.error_block(["/home/some.one/sc/venv/lib/x.py:12: RuntimeError: boom"]) == [
        "x.py:12: RuntimeError: boom"]


def test_only_a_crashs_own_words_of_memory_count() -> None:
    def memory(words: str) -> bool:
        return toolwatch.Fault(toolwatch.CRASHED, words).out_of_memory()

    assert memory("CUDA out of memory. Tried to allocate 2.00 GiB") and memory("MemoryError")
    assert memory("ran out of GPU memory") and memory("The paging file is too small for this operation to complete")
    assert not memory("OSError: [Errno 28] No space left on device: ran out of disk space")
    assert not memory("CUDA error: an illegal memory access was encountered")


def _adapter(tool_id: str, uses_gpu: bool, name: str) -> FakeAdapter:
    adapter = FakeAdapter(tool_id, "retopo", uses_gpu, Path("."))
    adapter.display_name = name
    return adapter


def test_the_words_after_a_fault_fit_the_tool_and_the_fault() -> None:
    """The graphics card's troubles only for a tool on the card, as possibilities, with a restart of the computer;
    memory only where the crash's own words say so; for a tool off the card its own words and its log."""
    imesh, qwen = _adapter("imesh", False, "Instant Meshes"), _adapter("qwen", True, "Qwen-Image 2.1")
    crash = toolwatch.Fault(toolwatch.CRASHED, "Windows fatal exception: access violation")
    assert jobs.JobQueue._twice(imesh, crash) == (
        "Instant Meshes stopped with an error twice while making this prop (Windows fatal exception: access "
        "violation). Its log is in Settings > Debugging. Then make it again.")
    assert jobs.JobQueue._twice(qwen, toolwatch.Fault(toolwatch.CRASHED, "CUDA error: an illegal memory access was "
                                                      "encountered | ggml-cuda.cu:113: CUDA error")) == (
        "Qwen-Image 2.1 stopped with an error twice while making this prop (CUDA error: an illegal memory access was "
        "encountered). It may come from the graphics card: other programs using it, an old graphics driver, or a GPU "
        "overclock or undervolt. Restarting the computer clears a driver that stays broken. Then make it again.")
    assert jobs.JobQueue._twice(qwen, toolwatch.Fault(toolwatch.CRASHED, "CUDA out of memory")) == (
        "Qwen-Image 2.1 stopped with an error twice while making this prop (CUDA out of memory). Close other programs "
        "that use the graphics card or the computer's memory, or ask for less. Then make it again.")
    assert jobs.JobQueue._twice(imesh, toolwatch.Fault(toolwatch.CRASHED, "MemoryError")) == (
        "Instant Meshes stopped with an error twice while making this prop (MemoryError). Close other programs that "
        "use the computer's memory, or ask for less. Then make it again.")
    assert jobs.JobQueue._twice(imesh, toolwatch.Fault(toolwatch.SILENT)) == (
        "Instant Meshes stopped answering twice while making this prop. Its log is in Settings > Debugging. Then make "
        "it again.")
    for template in (jobs.RETRYING, jobs.RETRIED, jobs.TWICE, jobs.GIVEN_UP, jobs.NOT_RESTARTED):
        assert "graphics" not in jobs.fault_words(template, imesh, crash)


def test_a_prop_the_tool_was_not_started_again_for_hears_why() -> None:
    """not_made, for the per-prop and the batch path alike."""
    qwen = _adapter("qwen", True, "Qwen-Image 2.1")
    crash = toolwatch.Fault(toolwatch.CRASHED)
    assert jobs.not_made(qwen, 1, crash, crash).startswith(
        "Qwen-Image 2.1 stopped with an error while making this prop, and it could not be started again.")
    assert jobs.not_made(qwen, jobs.MAX_STOPS, crash, None).startswith(
        f"Qwen-Image 2.1 stopped with an error {jobs.MAX_STOPS} times in a row, so it was not started again")
    assert jobs.not_made(qwen, jobs.MAX_STOPS, crash, crash).startswith(f"Qwen-Image 2.1 stopped with an error "
                                                                        f"{jobs.MAX_STOPS} times in a row")
    assert jobs.not_made(qwen, 1, None, None) == ("Qwen-Image 2.1 stopped before this prop's turn. Check its log, then "
                                                  "run this prop again.")


# ---- Omni-Texture's workers -------------------------------------------------------------------------------

class _Worker(omnitexture.Worker):
    """The real Worker, running fake_worker.py."""
    script = "fake_worker.py"
    does = "fakes the work"

    def argv(self) -> list[str]:
        return [sys.executable, str(Path(__file__).with_name("fake_worker.py"))]


WORKER_ENDED = "The program that fakes the work stopped {how}. Try again; the details are in code/logs/hub.log."


def test_a_worker_answers_and_passes_on_the_artists_errors() -> None:
    worker = _Worker()
    try:
        assert worker.call({"do": "echo"}) == {"ok": True}
        with pytest.raises(StageError, match="^That mask is empty.$"):
            worker.call({"do": "error"})
        assert worker.call({"do": "echo"}) == {"ok": True} and worker.alive()
    finally:
        worker.stop()


@windows_only
def test_a_worker_that_dies_and_lingers_is_stopped_with_its_own_words(caplog: pytest.LogCaptureFixture) -> None:
    """A real abort held at its end for half a minute: the command fails long before that, with the worker's cause
    and none of a build machine's folders, once faulthandler's stacks are in the hub's log; the worker is killed."""
    worker = _Worker()
    try:
        began = time.monotonic()
        with caplog.at_level(logging.INFO, logger="spellcast.adapters.omnitexture"), \
                pytest.raises(StageError) as raised:
            worker.call({"do": "abort", "linger": 30})
        assert time.monotonic() - began < 10
        assert str(raised.value) == WORKER_ENDED.format(
            how="with an error (RuntimeError: CUDA error: an illegal memory access was encountered at attn.cu:88)")
        logged = "\n".join(r.getMessage() for r in caplog.records)
        assert "Fatal Python error: Aborted" in logged and "(most recent call first)" in logged
        deadline = time.monotonic() + 15
        while worker.alive():
            assert time.monotonic() < deadline, "the worker was not killed"
            time.sleep(0.1)
        with pytest.raises(StageError, match="stopped unexpectedly"):       # a command for the dead worker
            worker.call({"do": "echo"})
    finally:
        worker.stop()


@windows_only
@pytest.mark.parametrize("do", ["helper-aborts", "survive"])
def test_a_fatal_line_that_is_not_the_workers_end_leaves_it_alone(do: str) -> None:
    worker = _Worker()
    try:
        assert worker.call({"do": do})["ok"] is True
        time.sleep(procman.FATAL_WINDOW)
        assert worker.call({"do": "echo"}) == {"ok": True} and worker.alive()
    finally:
        worker.stop()


@windows_only
def test_a_worker_that_owes_an_answer_and_does_nothing_is_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  caplog: pytest.LogCaptureFixture) -> None:
    """Stopped, once its evidence is kept: the last looks' figures and its threads' Python stacks in the hub's log, a
    dump of where its threads stand in logs/dumps."""
    monkeypatch.setattr(toolwatch, "SILENCE_LIMIT", 2.0)
    monkeypatch.setattr(toolwatch, "SAMPLE_INTERVAL", 0.3)
    monkeypatch.setattr(omnitexture.paths, "LOGS", tmp_path)
    worker = _Worker()
    try:
        assert worker.call({"do": "echo"}) == {"ok": True}
        with caplog.at_level(logging.INFO), pytest.raises(StageError) as raised:
            worker.call({"do": "sleep"})
        assert str(raised.value).startswith("The program that fakes the work stopped answering: it showed no sign of "
                                            "work (processor, graphics card, disk or memory) for ")
        said = "\n".join(r.getMessage() for r in caplog.records)
        assert "fake_worker.py showed no sign of life for " in said and "the last looks, oldest first: " in said
        assert "(most recent call first)" in said and "fake_worker.py" in said
        assert len(list((tmp_path / toolwatch.DUMPS).glob("fake_worker-*.dmp"))) == 1
        deadline = time.monotonic() + 15
        while worker.alive():
            assert time.monotonic() < deadline, "the worker was not killed"
            time.sleep(0.1)
    finally:
        worker.stop()


# ---- the process manager's watch ------------------------------------------------------------------------

def _fake_qwen(tmp_path: Path, *args: str) -> FakeAdapter:
    return FakeAdapter("qwen", "images", True, tmp_path, args=args)


async def _manager(tmp_path: Path, adapter: FakeAdapter) -> tuple[ProcessManager, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=toolwatch.AskedTransport(), trust_env=False)
    pm = ProcessManager({adapter.tool_id: adapter}, make_settings(tmp_path), client, logs_dir=tmp_path / "logs")
    await pm.startup()
    return pm, client


def _picture(tmp_path: Path, prompt: str) -> dict[str, Any]:
    out = tmp_path / "prop" / "images" / ".incoming"
    out.mkdir(parents=True, exist_ok=True)
    return {"prompt": prompt, "out_dir": str(out), "batch_count": 1}


CUDA_CRASH = ("Fake qwen stopped with an error (CUDA error: an illegal memory access was encountered); "
              + procman.RESTART_HOW)


async def _crash_at_once(tmp_path: Path, prompt: str, linger: float = 30.0) -> None:
    """A picture request whose tool dies of a CUDA error and lingers `linger` seconds: the tool is in error long before
    that, with the engine's cause for words and none of a build machine's folders, the request waiting on it hears of
    it (faulted), and its process tree is killed once faulthandler's stacks are in its log. A restart meanwhile waits
    for that kill, and the new process starts without the fault."""
    pm, client = await _manager(tmp_path, _fake_qwen(tmp_path, "--linger", str(linger)))
    try:
        tp = await pm.ensure_running("qwen")
        proc, faulted = tp.proc, tp.faulted
        request = asyncio.create_task(client.post(f"{tp.base_url}/spellcast/generate",
                                                  json=_picture(tmp_path, prompt), timeout=60))
        began = time.monotonic()
        await asyncio.wait_for(faulted.wait(), linger / 3)
        assert tp.state == ERROR and tp.fault.kind == toolwatch.CRASHED and tp.message == CUDA_CRASH
        assert tp.fault.detail.startswith("CUDA error: an illegal memory access was encountered | ")
        assert "build" not in tp.fault.detail and "build" not in tp.message
        while proc.poll() is None:
            assert time.monotonic() - began < linger / 2, "the process tree was not killed"
            await asyncio.sleep(0.05)
        with pytest.raises(httpx.HTTPError):
            await request
        log = (tmp_path / "logs" / "qwen.log").read_text(encoding="utf-8")
        fatal = log.index("Fatal Python error: Aborted")
        assert "thread 0x" in log[fatal:].lower() and "(most recent call first)" in log[fatal:]
        await pm.stop("qwen")                       # the job runner's restart: no "could not be stopped"
        assert pm.status("qwen")["state"] == "stopped"
        assert (await pm.ensure_running("qwen")).fault is None
    finally:
        await pm.stop_all()
        await client.aclose()


@windows_only
def test_a_fatal_line_printed_by_the_tools_own_thread_is_a_crash_at_once(tmp_path: Path) -> None:
    """faulthandler's line and the stacks of the tool's threads, while its abort is held up in its process."""
    asyncio.run(_crash_at_once(tmp_path, "a lamp FAKE_FATAL"))


@windows_only
def test_an_abort_held_at_its_end_is_a_crash_at_once(tmp_path: Path) -> None:
    """A real abort, its process held at its end (exit_holder.py) as a driver tearing down a faulted context holds it:
    Windows has set its exit status."""
    asyncio.run(_crash_at_once(tmp_path, "a lamp FAKE_ABORT"))


@pytest.mark.parametrize("how", ["helper-aborts", "helper-faults", "survive"])
def test_a_fatal_line_that_is_not_the_tools_end_leaves_it_alone(tmp_path: Path, how: str,
                                                                caplog: pytest.LogCaptureFixture) -> None:
    """A process the tool started dies with faulthandler's lines in the tool's console (Instant Meshes' bake worker
    shares its server's), or the tool survives an access violation in a ctypes call: the tool answers for itself and
    goes on; the hub notes the line once and leaves it alone."""

    async def main() -> None:
        pm, client = await _manager(tmp_path, _fake_qwen(tmp_path))
        try:
            tp = await pm.ensure_running("qwen")
            proc = tp.proc
            with caplog.at_level(logging.WARNING, logger="spellcast.procman"):
                answer = (await client.get(f"{tp.base_url}/fake/{how}", timeout=30)).json()
                assert answer.get("survived") or answer["code"] != 0
                deadline = time.monotonic() + procman.FATAL_WINDOW + 10
                while not any("but goes on" in r.getMessage() for r in caplog.records):
                    assert time.monotonic() < deadline, "the fatal line was never weighed"
                    await asyncio.sleep(0.1)
            assert tp.state == READY and tp.fault is None and not tp.faulted.is_set() and tp.proc is proc
            assert proc.poll() is None
            assert (await client.get(f"{tp.base_url}/health")).status_code == 200
        finally:
            await pm.stop_all()
            await client.aclose()

    asyncio.run(main())


@windows_only
def test_a_tool_that_owes_an_answer_and_does_nothing_is_stopped(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """The picture request stays unanswered while the process idles (its HTTP thread would answer): after the
    silence limit the tool is a fault, killed. One that is merely idle - nothing asked - is left alone."""
    monkeypatch.setattr(toolwatch, "SILENCE_LIMIT", 3.0)
    card_counter_seen(monkeypatch)
    monkeypatch.setattr(toolwatch, "SAMPLE_INTERVAL", 0.5)
    monkeypatch.setattr(toolwatch, "ASKED_WINDOW", 1.0)

    async def main() -> None:
        pm, client = await _manager(tmp_path, _fake_qwen(tmp_path))
        try:
            tp = await pm.ensure_running("qwen")
            await asyncio.sleep(5.0)                    # idle, nothing owed: no fault
            assert tp.state == READY and tp.fault is None
            proc, faulted = tp.proc, tp.faulted
            request = asyncio.create_task(client.post(f"{tp.base_url}/spellcast/generate",
                                                      json=_picture(tmp_path, "a lamp FAKE_FREEZE"), timeout=60))
            began = time.monotonic()
            await asyncio.wait_for(faulted.wait(), 20)
            noticed = time.monotonic() - began
            assert 3.0 <= noticed < 15.0, noticed      # (a limit of 3 s, looks every 0.5 s; a loaded PC lags)
            assert tp.fault.kind == toolwatch.SILENT and tp.state == ERROR
            assert tp.message.startswith("Fake qwen stopped answering: it showed no sign of work (processor, "
                                         "graphics card, disk or memory) for ")
            with pytest.raises(httpx.HTTPError):
                await request
            while proc.poll() is None:
                assert time.monotonic() - began < 20, "the process tree was not killed"
                await asyncio.sleep(0.1)
        finally:
            await pm.stop_all()
            await client.aclose()

    asyncio.run(main())


@windows_only
def test_a_tool_the_watch_only_observes_is_noted_once_and_never_stopped(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch,
                                                                        caplog: pytest.LogCaptureFixture) -> None:
    """stopped_when_silent False: the same silence is looked at, but past the limit the hub only writes one line, with
    the last look's figures; no fault, no kill, and the request goes on waiting for its own answer or timeout."""
    monkeypatch.setattr(toolwatch, "SILENCE_LIMIT", 2.0)
    monkeypatch.setattr(toolwatch, "SAMPLE_INTERVAL", 0.5)
    card_counter_seen(monkeypatch)
    adapter = _fake_qwen(tmp_path)
    adapter.stopped_when_silent = False

    async def main() -> None:
        pm, client = await _manager(tmp_path, adapter)
        try:
            tp = await pm.ensure_running("qwen")
            request = asyncio.create_task(client.post(f"{tp.base_url}/spellcast/generate",
                                                      json=_picture(tmp_path, "a lamp FAKE_FREEZE"), timeout=60))
            with caplog.at_level(logging.WARNING, logger="spellcast.procman"):
                await asyncio.sleep(7.0)                # past the limit twice over
            assert tp.state == READY and tp.fault is None and not tp.faulted.is_set() and tp.alive()
            assert not request.done()
            noted = [r.getMessage() for r in caplog.records if "the watch only observes it" in r.getMessage()]
            assert len(noted) == 1, noted
            assert noted[0].startswith("Fake qwen showed no sign of work for ") and "page faults" in noted[0]
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
        finally:
            await pm.stop_all()
            await client.aclose()

    asyncio.run(main())


def test_an_exit_nobody_asked_for_is_a_crash(tmp_path: Path) -> None:
    async def main() -> None:
        pm, client = await _manager(tmp_path, _fake_qwen(tmp_path, "--crash-after", "1"))
        try:
            tp = await pm.ensure_running("qwen")
            await asyncio.wait_for(tp.faulted.wait(), 10)
            assert tp.fault.kind == toolwatch.CRASHED and tp.fault.out_of_memory()   # "CUDA out of memory"
            assert await wait_state(pm, "qwen", {"error"}) == "error"
        finally:
            await pm.stop_all()
            await client.aclose()

    asyncio.run(main())


def test_the_tools_are_started_with_faulthandler(tmp_path: Path) -> None:
    async def main() -> None:
        pm, client = await _manager(tmp_path, _fake_qwen(tmp_path))
        try:
            tp = await pm.ensure_running("qwen")
            echo = (await client.get(f"{tp.base_url}/echo")).json()
            assert echo["pid"] in [tp.proc.pid, *descendants(tp.proc.pid)] and echo["faulthandler"] is True
        finally:
            await pm.stop_all()
            await client.aclose()

    asyncio.run(main())


@windows_only
def test_a_tool_is_watched_only_while_it_starts_or_is_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tool in any other state (in error, being stopped) is not watched however long its request stays open; once
    ready again, the same silence stops it."""
    monkeypatch.setattr(toolwatch, "SILENCE_LIMIT", 2.0)
    monkeypatch.setattr(toolwatch, "SAMPLE_INTERVAL", 0.3)
    monkeypatch.setattr(toolwatch, "FAULT_FLOOR", 50.0)     # (the fake's own polls fault a few pages)
    looks: list[bool] = []
    real = toolwatch.Silence

    def counted(needs_card: bool = False) -> toolwatch.Silence:
        clock = real(needs_card)
        clock.card_seen = True
        look = clock.look
        clock.look = lambda owed, found, now: (looks.append(owed), look(owed, found, now))[1]  # type: ignore
        return clock

    monkeypatch.setattr(toolwatch, "Silence", counted)

    async def main() -> None:
        pm, client = await _manager(tmp_path, _fake_qwen(tmp_path))
        try:
            tp = await pm.ensure_running("qwen")
            request = asyncio.create_task(client.post(f"{tp.base_url}/spellcast/generate",
                                                      json=_picture(tmp_path, "a lamp FAKE_FREEZE"), timeout=60))
            tp.state = ERROR
            looks.clear()
            while looks.count(False) < 3 * toolwatch.SILENCE_LIMIT / toolwatch.SAMPLE_INTERVAL:
                await asyncio.sleep(0.1)
            assert tp.fault is None and tp.alive()
            tp.state = READY
            await asyncio.wait_for(tp.faulted.wait(), 30)
            assert tp.fault.kind == toolwatch.SILENT
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
        finally:
            await pm.stop_all()
            await client.aclose()

    asyncio.run(main())


class _Ending:
    """A tool's process that a kill does not end at once (its driver still holds it): poll() says it runs until
    `ended` is set; kill() is accepted, or refused (`refused`)."""

    def __init__(self, ended: threading.Event, refused: bool = False) -> None:
        self.pid, self.args, self.ended, self.refused = 2 ** 31 - 5, ["tool"], ended, refused

    def poll(self) -> int | None:
        return 1 if self.ended.is_set() else None

    def kill(self) -> None:
        if self.refused:
            raise PermissionError("Access is denied")

    def send_signal(self, sig: int) -> None:
        pass


def _ending_tool(tmp_path: Path, proc: _Ending, monkeypatch: pytest.MonkeyPatch) -> tuple[ProcessManager, Any]:
    monkeypatch.setattr(procman, "kill_tree", lambda pid: None)
    monkeypatch.setattr(procman, "BREAK_WAIT", 0.2)
    monkeypatch.setattr(procman, "KILL_WAIT", 0.2, raising=False)   # (the 5 s a kill was given before)
    pm = ProcessManager({"qwen": _fake_qwen(tmp_path)}, make_settings(tmp_path), httpx.AsyncClient(),
                        logs_dir=tmp_path / "logs")
    tp = pm.get("qwen")
    tp.proc, tp.state = proc, READY
    return pm, tp


def test_a_stop_waits_for_a_killed_tool_that_is_still_being_ended(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """Killed, it does not end at once (a driver tearing down a graphics-card context holds it): the stop waits for
    it, and the tool is stopped, not "could not be stopped". A kill the system refuses is "could not be stopped"."""
    ended = threading.Event()
    pm, tp = _ending_tool(tmp_path, _Ending(ended), monkeypatch)

    async def main() -> None:
        stop = pm.request_stop("qwen")
        await asyncio.sleep(1.0)                        # (well past a kill's former 5 + 5 s, here patched to 0.2)
        assert not stop.done() and tp.state == procman.STOPPING
        ended.set()
        await asyncio.wait_for(stop, 5)
        assert tp.state == procman.STOPPED and tp.proc is None

        refused = threading.Event()
        tp.proc, tp.state = _Ending(refused, refused=True), READY
        await asyncio.wait_for(pm.stop("qwen"), 5)
        assert tp.state == ERROR and tp.message.startswith("Fake qwen could not be stopped.")
        refused.set()

    asyncio.run(main())


def test_a_stop_waits_for_the_faulted_tools_evidence_and_kill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The job runner's restart after a silence (procman.stop) waits until the tool's evidence is kept and its tree
    killed; whoever waited on the tool heard of the fault at once."""
    ended, kept = threading.Event(), []
    pm, tp = _ending_tool(tmp_path, _Ending(ended), monkeypatch)

    def keep(*args: Any) -> None:
        time.sleep(0.5)
        kept.append(args[1])

    monkeypatch.setattr(toolwatch, "keep_evidence", keep)
    monkeypatch.setattr(procman, "kill_tree", lambda pid: (kept.append("killed"), ended.set()))

    async def main() -> None:
        proc = tp.proc
        pm._fault(tp, proc, toolwatch.Fault(toolwatch.SILENT), "silent", evidence=("showed no sign", Silence()))
        assert tp.faulted.is_set() and tp.state == ERROR and kept == []
        await asyncio.wait_for(pm.stop("qwen"), 10)
        assert kept == ["showed no sign", "killed"] and tp.state == procman.STOPPED

    asyncio.run(main())


@windows_only
def test_a_silent_tools_evidence_is_kept_before_it_is_killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            caplog: pytest.LogCaptureFixture) -> None:
    """The last looks' figures in the hub's log at a level written by default, a small dump of where its threads
    stand in logs/dumps, and the stacks of its Python threads in its own log; then it is killed, and the fault it
    was stopped for stays its own once its process ended."""
    monkeypatch.setattr(toolwatch, "SILENCE_LIMIT", 3.0)
    monkeypatch.setattr(toolwatch, "SAMPLE_INTERVAL", 0.5)
    monkeypatch.setattr(toolwatch, "FAULT_FLOOR", 50.0)
    card_counter_seen(monkeypatch)

    async def main() -> None:
        pm, client = await _manager(tmp_path, _fake_qwen(tmp_path))
        try:
            tp = await pm.ensure_running("qwen")
            proc = tp.proc
            request = asyncio.create_task(client.post(f"{tp.base_url}/spellcast/generate",
                                                      json=_picture(tmp_path, "a lamp FAKE_FREEZE"), timeout=60))
            with caplog.at_level(logging.WARNING):
                await asyncio.wait_for(tp.faulted.wait(), 30)
                await asyncio.wait_for(tp.kill_task, 60)
            await asyncio.to_thread(proc.wait, 30)          # (killed)
            await asyncio.wait_for(tp.monitor_task, 10)
            assert tp.fault.kind == toolwatch.SILENT and tp.message.startswith("Fake qwen stopped answering")
            said = "\n".join(r.getMessage() for r in caplog.records)
            assert "Fake qwen showed no sign of life for " in said and "the last looks, oldest first: " in said
            dumps = list((tmp_path / "logs" / toolwatch.DUMPS).glob("qwen-*.dmp"))
            # (one, or two where a loaded PC kept the processor above its floor: the card's idle time is noted too)
            assert dumps and all(0 < dump.stat().st_size < 50e6 for dump in dumps)
            log = (tmp_path / "logs" / "qwen.log").read_text(encoding="utf-8")
            assert "(most recent call first)" in log and "fake_tool.py" in log
            await asyncio.gather(request, return_exceptions=True)
        finally:
            await pm.stop_all()
            await client.aclose()

    asyncio.run(main())


def test_only_the_newest_dumps_are_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / toolwatch.DUMPS
    folder.mkdir()
    for n in range(toolwatch.KEPT_DUMPS + 2):
        (folder / f"old-{n}.dmp").write_bytes(b"x")
        os.utime(folder / f"old-{n}.dmp", (1000 + n, 1000 + n))
    monkeypatch.setattr(toolwatch.winproc, "write_dump", lambda pid, path: (path.write_bytes(b"dump"), True)[1])
    kept = toolwatch.keep_dump(tmp_path, "qwen", 1234)
    assert kept is not None and kept.read_bytes() == b"dump"
    left = sorted(f.name for f in folder.glob("*.dmp"))
    assert len(left) == toolwatch.KEPT_DUMPS and kept.name in left and "old-0.dmp" not in left


# ---- the job runner's side ---------------------------------------------------------------------------------

def test_a_prop_whose_tool_faulted_hears_of_it_though_its_request_stays_open() -> None:
    """_unless_faulted: a tool found dead whose connection stays open (a killed process's socket outliving it, or a
    tool that stopped answering) fails the prop's work at once; a prop that let go of the tool finishes its own."""

    class Tool:
        message = "Fake qwen stopped answering"

    async def main() -> None:
        faulted, never, cancelled = asyncio.Event(), asyncio.Event(), []

        async def work() -> None:
            try:
                await never.wait()
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        waiting = asyncio.ensure_future(jobs.JobQueue._unless_faulted(Tool(), faulted, work(), None))
        await asyncio.sleep(0.05)
        faulted.set()
        with pytest.raises(ToolNeedsRestart) as raised:
            await asyncio.wait_for(waiting, 5)
        assert raised.value.crash and str(raised.value) == Tool.message and cancelled == [True]

        faulted, released, done = asyncio.Event(), asyncio.Event(), asyncio.Event()
        released.set()

        async def rest() -> str:
            await done.wait()
            return "made"

        finishing = asyncio.ensure_future(jobs.JobQueue._unless_faulted(Tool(), faulted, rest(), released))
        faulted.set()
        await asyncio.sleep(0.1)
        assert not finishing.done()
        done.set()
        assert await asyncio.wait_for(finishing, 5) == "made"

    asyncio.run(main())


class _Proc:
    def __init__(self, code: int | None) -> None:
        self.code = code

    def poll(self) -> int | None:
        return self.code


def test_what_the_job_runner_takes_for_a_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """_fault_of: the process manager's fault, an exit, or a crash the tool or its connection says; not after a cancel
    or once the prop let go of the tool, and not for a process that lives on and said nothing of a crash."""
    from types import SimpleNamespace
    monkeypatch.setattr(jobs, "FAULT_WORD_WAIT", 0.2)
    silent = toolwatch.Fault(toolwatch.SILENT)

    def fault_of(error: Exception, code: int | None = None, fault: toolwatch.Fault | None = None,
                 cancelled: bool = False, let_go: bool = False) -> toolwatch.Fault | None:
        proc = _Proc(code)
        tp = SimpleNamespace(proc=proc, fault=fault)
        released = asyncio.Event()
        if let_go:
            released.set()

        async def main() -> toolwatch.Fault | None:
            return await jobs.JobQueue._fault_of(None, SimpleNamespace(cancel_requested=cancelled), tp, proc, error,
                                                 released)

        return asyncio.run(main())

    assert fault_of(StageError("timed out"), fault=silent) is silent
    assert fault_of(StageError("connection dropped"), code=3).kind == toolwatch.CRASHED      # it exited
    assert fault_of(ToolNeedsRestart("restart", crash=True)).kind == toolwatch.CRASHED
    assert fault_of(StageError("timed out")) is None                   # it lives on, nothing said it crashed
    assert fault_of(ToolNeedsRestart("busy")) is None
    assert fault_of(StageError("x"), code=3, fault=silent, cancelled=True) is None
    assert fault_of(StageError("x"), code=3, fault=silent, let_go=True) is None

