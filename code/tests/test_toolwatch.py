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

from spellcast import procman, toolwatch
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


def test_a_tool_on_the_card_is_watched_only_once_its_work_there_was_seen() -> None:
    """Where the counter of the card's work never moves for a tool (blind to it), its silence never counts; once it
    moved, the clock runs as for any tool, for the life of the clock."""
    idle = {7: Signs(cpu=1.0, io=0, gpu=0)}
    blind = Silence(needs_card=True)
    for now in range(0, 300, 5):
        assert blind.look(True, idle, float(now)) == 0.0
    seen = Silence(needs_card=True)
    seen.look(True, idle, 0.0)
    assert seen.look(True, {7: Signs(cpu=1.0, io=0, gpu=10)}, 5.0) == 0.0 and seen.card_seen
    assert seen.look(True, {7: Signs(cpu=1.0, io=0, gpu=10)}, 100.0) == 95.0
    assert seen.look(False, None, 105.0) == 0.0 and seen.card_seen          # kept when nothing is owed
    seen.look(True, idle, 110.0)
    assert seen.look(True, idle, 210.0) == 100.0
    plain = Silence()                                   # a tool off the card needs no such proof
    plain.look(True, idle, 0.0)
    assert plain.look(True, idle, 100.0) == 100.0


def test_the_silence_clock_runs_only_while_an_answer_is_owed() -> None:
    signs = {7: Signs(cpu=1.0, io=0, gpu=0)}
    clock = Silence()
    assert clock.look(True, signs, 100.0) == 0.0
    assert clock.look(True, signs, 105.0) == 5.0
    assert clock.look(True, signs, 190.0) == 90.0
    assert clock.look(False, None, 195.0) == 0.0         # nothing owed: it starts again
    assert clock.look(True, signs, 200.0) == 0.0
    assert clock.look(True, {7: Signs(cpu=1.0, io=0, gpu=1)}, 205.0) == 0.0        # it worked: from now
    assert clock.look(True, {7: Signs(cpu=1.0, io=0, gpu=1)}, 250.0) == 45.0
    assert clock.look(True, None, 255.0) == 0.0          # nothing can be told: never silent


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
    def do_GET(self) -> None:
        time.sleep(0.6)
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
            await asyncio.sleep(0.3)
            assert ASKED._open.get(port) == 1           # open while it is answered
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
        done, said = threading.Event(), []
        watch = threading.Thread(target=toolwatch.guard, args=(pids, done, said.append, toolwatch.Silence(), "reader"))
        watch.start()
        time.sleep(5.0)
        last = toolwatch.signs(pids())
        done.set()
        watch.join(5)
        assert said == [], "a slow mapped read was taken for silence"
        did = toolwatch.work(first, last)
        assert did.io == 0 and did.gpu == 0 and did.cpu < toolwatch.CPU_FLOOR * 5.0, did   # faults alone tell it
        assert did.faults > toolwatch.FAULT_FLOOR * 5.0, did
    finally:
        reader.kill()
        for pid in descendants(reader.pid):
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)


@windows_only
def test_a_worker_that_owes_an_answer_and_does_nothing_is_reported_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """guard (Omni-Texture's workers): a process that sleeps through its command is reported silent, once; one whose
    answer came (done) is not."""
    monkeypatch.setattr(toolwatch, "SILENCE_LIMIT", 2.0)
    monkeypatch.setattr(toolwatch, "SAMPLE_INTERVAL", 0.3)
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"],
                               stdout=subprocess.PIPE)
    try:
        assert sleeper.stdout.readline().strip() == b"up"     # (its start is work)
        time.sleep(0.5)
        done, said = threading.Event(), []
        watch = threading.Thread(target=toolwatch.guard, args=(
            lambda: [sleeper.pid, *descendants(sleeper.pid)], done, said.append, toolwatch.Silence(), "sleeper"))
        watch.start()
        watch.join(15)
        assert not watch.is_alive() and len(said) == 1 and said[0] >= 2.0
        done.set()
        quiet = threading.Thread(target=toolwatch.guard,
                                 args=(lambda: [sleeper.pid], done, said.append, toolwatch.Silence(), "sleeper"))
        quiet.start()
        quiet.join(5)
        assert not quiet.is_alive() and len(said) == 1
    finally:
        sleeper.kill()
        for pid in descendants(sleeper.pid):
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)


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


def test_a_fatal_line_is_a_crash_at_once_whatever_the_process_still_does(tmp_path: Path) -> None:
    """faulthandler's line: the tool is in error at once with its last words and the request waiting on it hears of
    it (faulted); its process tree is killed STACKS_WAIT later - its threads' stacks are in its log by then - though
    it would stay for half a minute. A restart in the meantime waits for that kill."""

    async def main() -> None:
        pm, client = await _manager(tmp_path, _fake_qwen(tmp_path, "--linger", "30"))
        try:
            tp = await pm.ensure_running("qwen")
            proc, faulted = tp.proc, tp.faulted
            request = asyncio.create_task(client.post(f"{tp.base_url}/spellcast/generate",
                                                      json=_picture(tmp_path, "a lamp FAKE_FATAL"), timeout=60))
            began = time.monotonic()
            await asyncio.wait_for(faulted.wait(), 10)
            noticed = time.monotonic() - began
            assert noticed < 2.0, noticed
            assert tp.state == ERROR and tp.fault.kind == toolwatch.CRASHED
            assert "illegal memory access" in tp.fault.detail and "Fatal Python error: Aborted" in tp.fault.detail
            assert tp.message.startswith("Fake qwen stopped with an error (")
            assert proc.poll() is None                  # (its stacks are still being written)
            while proc.poll() is None:
                assert time.monotonic() - began < 10, "the process tree was not killed"
                await asyncio.sleep(0.05)
            killed = time.monotonic() - began
            assert procman.STACKS_WAIT <= killed < procman.STACKS_WAIT + 3, killed
            log = (tmp_path / "logs" / "qwen.log").read_text(encoding="utf-8")
            assert log.index("Fatal Python error: Aborted") < log.index("Thread 0x00001234 (most recent call first):")
            with pytest.raises(httpx.HTTPError):
                await request
            await pm.stop("qwen")                       # the job runner's restart: no "could not be stopped"
            assert pm.status("qwen")["state"] == "stopped"
            assert (await pm.ensure_running("qwen")).fault is None      # a new process starts without the fault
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
