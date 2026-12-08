"""The hub's background installation (installer_bg.py): progress, tools in the "installing" state, jobs that
wait for their tool, another installer's lock, and the installer dying with the hub.

A scripted stand-in replaces install.py: it follows the steps of a JSON file (write a progress file, record
a component as installed, wait for a file, exit with a code).
Run with the hub venv:  <venv>\\Scripts\\python.exe -m pytest code\\tests -q
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import msvcrt
import os
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from spellcast import installer_bg, paths
from spellcast.gpu import GpuInfo
from spellcast.installer_bg import IDLE, PROGRESS_FILE, STOPPED_EARLY, BackgroundInstall, installer_argv, tail_lines
from spellcast.jobs import WAITING, JobQueue
from spellcast.procman import ProcessManager, ToolError
from spellcast.projects import ProjectStore
from spellcast.server import create_app
from test_core import FakeAdapter, make_settings, pid_alive

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Spellcast3D is Windows-only")

FAKE_INSTALLER = r'''
import json, os, sys, time
steps = json.load(open(sys.argv[1], encoding="utf-8"))
progress = sys.argv[sys.argv.index("--progress-file") + 1]
for kind, *args in steps:
    if kind == "progress":
        with open(progress + ".tmp", "w", encoding="utf-8") as f:
            json.dump(args[0], f)
        os.replace(progress + ".tmp", progress)
    elif kind == "state":
        with open(args[0], "w", encoding="utf-8") as f:
            json.dump(args[1], f)
    elif kind == "wait_for":
        while not os.path.exists(args[0]):
            time.sleep(0.02)
    elif kind == "sleep":
        time.sleep(args[0])
    elif kind == "print":
        print(args[0], flush=True)
    elif kind == "pid":
        with open(args[0], "w") as f:
            f.write(str(os.getpid()))
    elif kind == "exit":
        sys.exit(args[0])
'''


def progress(current: str | None, **components: tuple[str, str, float | None]) -> dict[str, Any]:
    """A progress file as install.py writes it: component=(status, step, fraction)."""
    return {"running": True, "finished": False, "error": None, "current": current,
            "components": {cid: {"status": status, "step": step, "fraction": fraction, "step_fraction": None,
                                 "bytes_done": None, "bytes_total": None, "message": ""}
                           for cid, (status, step, fraction) in components.items()}}


class Installer:
    """A BackgroundInstall running the stand-in installer with a script of steps."""

    def __init__(self, tmp_path: Path, steps: list[list[Any]]):
        self.script = tmp_path / "fake_install.py"
        self.script.write_text(FAKE_INSTALLER, encoding="utf-8")
        self.steps_file = tmp_path / "steps.json"
        self.set_steps(steps)
        self.lines: list[str] = []
        self.progress_file = tmp_path / "install-progress.json"
        self.bg = BackgroundInstall([sys.executable, str(self.script), str(self.steps_file), "--if-needed",
                                     "--skip", "hub", "--progress-file", str(self.progress_file)],
                                    cwd=tmp_path, progress_file=self.progress_file,
                                    lock_file=tmp_path / ".install.lock", echo=self.lines.append, lock_poll=0.1,
                                    page_url="http://127.0.0.1:7770", ready_quiet=0.0)

    def set_steps(self, steps: list[list[Any]]) -> None:
        self.steps_file.write_text(json.dumps(steps), encoding="utf-8")


class InstallingAdapter(FakeAdapter):
    """A fake tool whose install state is read from a file the stand-in installer writes."""

    def __init__(self, state_file: Path, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.state_file = state_file

    def install_status(self) -> dict[str, Any]:
        """The state file maps a tool to its status, or to [status, the installer's reason]."""
        try:
            entry = json.loads(self.state_file.read_text(encoding="utf-8")).get(self.tool_id, "not_installed")
        except (OSError, ValueError):
            entry = "not_installed"
        status, reason = entry if isinstance(entry, list) else (entry, "its download failed")
        return {"status": status, "reason": "" if status == "installed" else reason}


def adapters_with_state(tmp_path: Path, installed: dict[str, str]) -> tuple[Path, dict[str, InstallingAdapter]]:
    state = tmp_path / "state.json"
    state.write_text(json.dumps(installed), encoding="utf-8")
    return state, {"forge": InstallingAdapter(state, "forge", "images", True, tmp_path),
                   "imesh": InstallingAdapter(state, "imesh", "retopo", False, tmp_path)}


@contextlib.asynccontextmanager
async def running(tmp_path: Path, adapters: dict[str, Any], bg: BackgroundInstall) -> AsyncIterator[ProcessManager]:
    async with httpx.AsyncClient(trust_env=False) as client:
        pm = ProcessManager(adapters, make_settings(tmp_path), client, logs_dir=tmp_path / "logs", install=bg)
        await pm.startup()
        bg.start()
        try:
            yield pm
        finally:
            await pm.stop_all()
            await bg.close()


async def until(predicate: Any, timeout: float = 20.0, what: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


# ---- tools and jobs while installing ----------------------------------------------------------------

def test_tools_being_installed_wait_and_their_jobs_resume(tmp_path: Path) -> None:
    state, adapters = adapters_with_state(tmp_path, {"imesh": "installed"})
    go = tmp_path / "go"
    installer = Installer(tmp_path, [
        ["progress", progress("forge", forge=("running", "Downloading torch", 0.45), imesh=("skipped", "", None))],
        ["print", "Installing Forge Neo"],
        ["wait_for", str(go)],
        ["state", str(state), {"imesh": "installed", "forge": "installed"}],
        ["progress", {**progress(None, forge=("done", "", 1.0), imesh=("skipped", "", None)), "running": False,
                      "finished": True}],
        ["exit", 0]])
    store = ProjectStore(tmp_path / "projects")
    store.create_project("Demo")
    ids = [store.add_prop("Demo", f"Box {i}")["id"] for i in range(2)]
    order: list[tuple[str, dict[str, Any]]] = []
    adapters["forge"].calls = adapters["imesh"].calls = order

    async def main() -> None:
        async with running(tmp_path, adapters, installer.bg) as pm:
            await until(installer.bg.settled, what="the installer's plan")
            forge = pm.status("forge")
            assert forge["state"] == "installing" and not forge["installed"]
            assert forge["message"] == "Fake forge is being installed (45%): Downloading torch"
            assert pm.status("imesh")["state"] == "stopped"
            with pytest.raises(ToolError, match="being installed") as e:
                pm.start("forge")
            assert e.value.status_code == 409
            snap = installer.bg.snapshot()
            assert (snap["running"], snap["finished"], snap["current"], snap["error"]) == (True, False, "forge", None)
            assert snap["components"]["forge"]["fraction"] == 0.45 and snap["message"] is None

            queue = JobQueue(pm, store, pm.settings, adapters, pm.client)
            queue.start()
            images = await queue.submit("images", "Demo", [ids[0]])        # accepted: it waits
            await until(lambda: queue.get(images["id"])["progress"]["message"]
                        == "Waiting for Fake forge to finish installing (45%)", what="the waiting message")
            shared = await queue.submit("retopo", "Demo", [ids[0]], {"method": "imesh"})   # the same box: after its image
            other = await queue.submit("retopo", "Demo", [ids[1]], {"method": "imesh"})    # another box: goes first
            await until(lambda: queue.get(other["id"])["status"] == "done", what="the other job")
            assert queue.get(images["id"])["status"] == "queued"
            assert queue.get(shared["id"])["status"] == "queued"
            assert queue.get(shared["id"])["progress"]["message"] == WAITING
            assert "Installing Forge Neo" in installer.lines

            go.touch()
            await until(lambda: queue.get(shared["id"])["status"] == "done", what="the waiting jobs")
            assert queue.get(images["id"])["status"] == "done"
            assert [prop for prop, _params in order] == [ids[1], ids[0], ids[0]]
            await until(lambda: installer.bg.snapshot()["finished"], what="the installer to finish")
            snap = installer.bg.snapshot()
            assert snap["running"] is False and snap["error"] is None and snap["current"] is None
            assert snap["components"]["forge"]["status"] == "done"
            assert pm.status("forge")["installed"] is True
            await queue.close()

    asyncio.run(main())


@pytest.mark.parametrize("code, error", [
    (1, "Some parts of Spellcast3D could not be installed. The details are in code/logs/install.log."),
    (3, "another Spellcast3D installer was busy"),
    (7, "The installer stopped unexpectedly (exit code 7)")])
def test_a_failed_installation_is_reported(tmp_path: Path, code: int, error: str) -> None:
    state, adapters = adapters_with_state(tmp_path, {"imesh": "installed"})
    installer = Installer(tmp_path, [["progress", progress("forge", forge=("running", "Installing", 0.2),
                                                           imesh=("pending", "", None))], ["exit", code]])

    async def main() -> None:
        async with running(tmp_path, adapters, installer.bg) as pm:
            await until(lambda: installer.bg.snapshot()["finished"], what="the installer to end")
            snap = installer.bg.snapshot()
            assert error in snap["error"] and snap["running"] is False
            assert snap["components"]["forge"] == {"status": "failed", "step": "Installing", "fraction": 0.2,
                                                   "step_fraction": None, "bytes_done": None, "bytes_total": None,
                                                   "message": STOPPED_EARLY}
            forge = pm.status("forge")
            assert forge["state"] == "not_installed" and "its download failed" in forge["message"]
            assert pm.status("imesh")["state"] == "stopped"         # still installed: usable
            sentence = "A disk is full (drive C:). Free up some space, then start Spellcast3D again."
            state.write_text(json.dumps({"imesh": "installed", "forge": ["failed", sentence]}), encoding="utf-8")
            assert pm.status("forge")["message"] == f"Fake forge is not installed. {sentence}"
            assert pm.install_wait("forge") is None
            queue = JobQueue(pm, ProjectStore(tmp_path / "projects"), pm.settings, adapters, pm.client)
            queue.store.create_project("Demo")
            pid = queue.store.add_prop("Demo", "Box")["id"]
            with pytest.raises(ToolError, match="not installed"):
                await queue.submit("images", "Demo", [pid])

    asyncio.run(main())


def test_nothing_starts_before_the_plan_nor_while_another_installer_runs(tmp_path: Path) -> None:
    state, adapters = adapters_with_state(tmp_path, {"imesh": "installed"})
    installer = Installer(tmp_path, [["sleep", 0.6], ["progress", progress(None, imesh=("skipped", "", None),
                                                                           forge=("pending", "", None))],
                                     ["wait_for", str(tmp_path / "never")]])
    with open(tmp_path / ".install.lock", "a+b") as lock:           # an installer in another window
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)

        async def main() -> None:
            async with running(tmp_path, adapters, installer.bg) as pm:
                await asyncio.sleep(0.3)
                snap = installer.bg.snapshot()
                assert (snap["running"], snap["finished"]) == (False, False) and installer.bg.proc is None
                assert "another window" in snap["message"]
                assert pm.status("forge")["state"] == "installing"
                assert pm.status("forge")["message"] == "Fake forge is about to be installed."
                assert "another window" in pm.install_wait("imesh")
                pm.start("imesh")                                   # installed: it waits for the plan
                await asyncio.sleep(0.3)
                assert pm.status("imesh")["state"] == "starting" and pm.get("imesh").proc is None

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)  # the other installer finished
                await until(lambda: installer.bg.proc is not None, what="the installer to start")
                assert installer.bg.snapshot()["running"] and not installer.bg.settled()
                assert pm.install_wait("imesh") == "Checking which parts of Spellcast3D still need installing…"
                await until(lambda: pm.status("imesh")["state"] == "ready", what="Instant Meshes to start")
                assert pm.status("forge")["message"] == "Fake forge is waiting to be installed."
                assert pm.install_wait("imesh") is None
                assert pm.install_wait("forge") == "Waiting for Fake forge to finish installing…"

        asyncio.run(main())


def test_gpu_jobs_wait_while_the_card_is_calibrated_for_pixal3d(tmp_path: Path) -> None:
    """While the background installer's Pixal3D step measures the graphics card (its step text says so), a job for
    a GPU tool waits (the measurement must be of a quiet card); a CPU tool's job and any job afterwards go ahead."""
    from spellcast.install import progress as install_progress

    state, adapters = adapters_with_state(tmp_path, {"imesh": "installed", "forge": "installed"})
    calibrating = progress("pixal3d", pixal3d=("running", f"{install_progress.CALIBRATING_STEP} (a few minutes)", 0.98))
    installer = Installer(tmp_path, [["progress", calibrating], ["sleep", 0.8],
                                     ["progress", progress("pixal3d", pixal3d=("running", "Checking", 0.99))],
                                     ["sleep", 0.8], ["done"]])

    async def main() -> None:
        async with running(tmp_path, adapters, installer.bg) as pm:
            await until(lambda: pm.calibrating(), what="the calibration step to show")
            assert "calibration" in (pm.install_wait("forge") or "")        # the GPU tool waits
            assert pm.install_wait("imesh") is None                          # the CPU tool does not
            await until(lambda: not pm.calibrating(), what="the calibration step to end")
            assert pm.install_wait("forge") is None

    asyncio.run(main())


def test_the_hubs_own_gpu_tools_leave_the_card_for_the_calibration(tmp_path: Path) -> None:
    """An image generator left loaded is idle, so the calibration's look at the card's load would pass with most of a
    small card's memory taken: while the installer measures, the hub stops every GPU tool that has no job (one at
    work first finishes it), starts none, and tells the installer in the card file when the card is free of them."""
    from spellcast.install import progress as install_progress
    from spellcast.procman import CALIBRATION_WAIT

    state, adapters = adapters_with_state(tmp_path, {"imesh": "installed", "forge": "installed"})
    measure, done = tmp_path / "measure", tmp_path / "done"
    calibrating = progress("pixal3d", pixal3d=("running", f"{install_progress.CALIBRATING_STEP} · waiting", 0.98),
                           forge=("skipped", "", None), imesh=("skipped", "", None))
    installer = Installer(tmp_path, [
        ["progress", progress("pixal3d", pixal3d=("running", "Downloading the AI models", 0.5),
                              forge=("skipped", "", None), imesh=("skipped", "", None))],
        ["wait_for", str(measure)], ["progress", calibrating], ["wait_for", str(done)], ["exit", 0]])
    card = tmp_path / "calibration-card.json"
    at_work: set[str] = {"forge"}
    word = lambda: json.loads(card.read_text(encoding="utf-8")) if card.exists() else None      # noqa: E731

    async def main() -> None:
        async with running(tmp_path, adapters, installer.bg) as pm:
            installer.bg.on_tick = lambda: pm.free_card_for_calibration(at_work, card_file=card)
            await until(installer.bg.settled, what="the installer's plan")
            pm.start("forge")
            pm.start("imesh")
            await until(lambda: pm.status("forge")["state"] == pm.status("imesh")["state"] == "ready", what="the tools")
            await asyncio.sleep(1.2)
            assert word() is None and pm.get("forge").alive()               # not calibrating: nothing is touched
            measure.write_text("go", encoding="utf-8")
            await until(lambda: word() is not None, what="the hub's word to the installer")
            assert word() == {"free": False, "waiting_for": ["Fake forge"]}
            await asyncio.sleep(1.2)
            assert pm.get("forge").alive(), "a tool a job runs on finishes it first"
            at_work.clear()
            await until(lambda: (word() or {}).get("free") is True, what="the card to be free")
            assert not pm.get("forge").alive() and pm.status("forge")["state"] == "stopped"
            assert pm.status("imesh")["state"] == "ready", "a tool off the card stays"
            with pytest.raises(ToolError) as e:
                pm.start("forge")                                           # no GPU tool starts meanwhile
            assert str(e.value) == CALIBRATION_WAIT
            assert pm.start_early("forge") is False and pm.warm("forge") is False
            card.unlink()               # a calibration that begins removes it: the same word is written again
            await until(lambda: (word() or {}).get("free") is True, what="the word written again")
            done.write_text("go", encoding="utf-8")
            await until(lambda: installer.bg.snapshot()["finished"], what="the installer to end")
            pm.start("forge")
            await until(lambda: pm.status("forge")["state"] == "ready", what="the tool to start once it is measured")

    asyncio.run(main())


# ---- early starts while the installer has the tool ---------------------------------------------------

def errors_logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


def launches(pm: ProcessManager, tool: str) -> int:
    return sum(line.startswith("==== ") and " starting " in line for line in pm.log_tail(tool, 2000))


def test_an_early_start_while_the_installer_has_the_tool_waits_and_then_happens(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The page asks for the image generator as the artist arrives, before the installer has said what it installs,
    and the installer then updates that tool: the tool waits for the installer (no error), then starts early once."""
    state, adapters = adapters_with_state(tmp_path, {"imesh": "installed", "forge": "installed"})
    go = tmp_path / "go"
    installer = Installer(tmp_path, [
        ["sleep", 0.6], ["progress", progress(None, forge=("pending", "", None), imesh=("skipped", "", None))],
        ["wait_for", str(go)],
        ["progress", progress("forge", forge=("running", "Installing torch", 0.3), imesh=("skipped", "", None))],
        ["sleep", 0.6], ["state", str(state), {"imesh": "installed", "forge": "installed"}],
        ["progress", progress(None, forge=("done", "", 1.0), imesh=("skipped", "", None))],
        ["wait_for", str(tmp_path / "never")]])
    seen: set[str] = set()

    def forge_state(pm: ProcessManager) -> str:
        seen.add(pm.status("forge")["state"])
        return pm.status("forge")["state"]

    async def main() -> None:
        async with running(tmp_path, adapters, installer.bg) as pm:
            assert pm.warm("forge", {"stage": "images"}, displace=True) is False     # nothing began yet
            await until(lambda: forge_state(pm) == "installing", what="the installer's plan")
            assert pm.status("forge")["message"] == "Fake forge is waiting to be installed."
            assert pm.warm("forge", {"stage": "images"}) is False                    # the artist arrives again
            go.touch()
            await until(lambda: forge_state(pm) == "ready", what="the tool to start once it is installed")
            assert installer.bg.snapshot()["running"], "started once the installer was through with it"
            await asyncio.sleep(1.0)
            assert forge_state(pm) == "ready" and launches(pm, "forge") == 1
            assert "error" not in seen

    asyncio.run(main())
    assert errors_logged(caplog) == []


def test_an_early_start_of_a_tool_still_to_be_installed_happens_once_it_is(tmp_path: Path) -> None:
    """A first install: the tool is not there yet when the page asks for it; it starts once the installer has it."""
    state, adapters = adapters_with_state(tmp_path, {"imesh": "installed"})
    go = tmp_path / "go"
    installer = Installer(tmp_path, [
        ["progress", progress("forge", forge=("running", "Installing torch", 0.3), imesh=("skipped", "", None))],
        ["wait_for", str(go)], ["state", str(state), {"imesh": "installed", "forge": "installed"}],
        ["progress", progress(None, forge=("done", "", 1.0), imesh=("skipped", "", None))], ["exit", 0]])

    async def main() -> None:
        async with running(tmp_path, adapters, installer.bg) as pm:
            await until(lambda: pm.status("forge")["state"] == "installing", what="the installer's plan")
            assert pm.warm("forge") is False
            go.touch()
            await until(lambda: pm.status("forge")["state"] == "ready", what="the tool to start once it is installed")

    asyncio.run(main())


def test_an_early_start_of_a_tool_the_installer_fails_leaves_the_installers_reason(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    state, adapters = adapters_with_state(tmp_path, {"imesh": "installed", "forge": "installed"})
    sentence = "A disk is full (drive C:). Free up some space, then start Spellcast3D again."
    installer = Installer(tmp_path, [
        ["sleep", 0.6],
        ["progress", progress("forge", forge=("running", "Installing torch", 0.3), imesh=("skipped", "", None))],
        ["sleep", 0.6], ["state", str(state), {"imesh": "installed", "forge": ["failed", sentence]}], ["exit", 1]])

    async def main() -> None:
        async with running(tmp_path, adapters, installer.bg) as pm:
            pm.warm("forge")
            await until(lambda: installer.bg.snapshot()["finished"], what="the installer to end")
            await asyncio.sleep(1.0)
            forge = pm.status("forge")
            assert forge["state"] == "not_installed" and forge["message"] == f"Fake forge is not installed. {sentence}"
            assert pm.get("forge").state == "stopped" and launches(pm, "forge") == 0
            assert installer.bg.snapshot()["components"]["forge"]["status"] == "failed"

    asyncio.run(main())
    assert errors_logged(caplog) == []


def test_an_early_start_that_fails_once_the_tool_is_installed_is_an_error(tmp_path: Path) -> None:
    state, _ = adapters_with_state(tmp_path, {"forge": "installed"})
    adapters = {"forge": InstallingAdapter(state, "forge", "images", True, tmp_path, ("--exit-now",))}
    installer = Installer(tmp_path, [
        ["sleep", 0.6], ["progress", progress(None, forge=("pending", "", None))], ["sleep", 0.6],
        ["progress", progress(None, forge=("done", "", 1.0))], ["wait_for", str(tmp_path / "never")]])

    async def main() -> None:
        async with running(tmp_path, adapters, installer.bg) as pm:
            pm.warm("forge")
            await until(lambda: pm.status("forge")["state"] == "error", what="the start to fail")
            assert "stopped while starting (exit code 2)" in pm.status("forge")["message"]

    asyncio.run(main())


def test_a_start_before_the_plan_of_a_tool_the_installer_then_installs_is_no_error(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Settings > Debugging's start in the hub's first seconds: the installer then says it installs the tool."""
    state, adapters = adapters_with_state(tmp_path, {"forge": "installed"})
    installer = Installer(tmp_path, [
        ["sleep", 0.6], ["progress", progress("forge", forge=("running", "Installing torch", 0.3))],
        ["wait_for", str(tmp_path / "never")]])

    async def main() -> None:
        async with running(tmp_path, adapters, installer.bg) as pm:
            pm.start("forge")
            await until(lambda: pm.status("forge")["state"] == "installing", what="the installer's plan")
            await asyncio.sleep(0.5)
            assert pm.get("forge").state == "stopped" and launches(pm, "forge") == 0

    asyncio.run(main())
    assert errors_logged(caplog) == []


def test_a_job_that_asks_first_drops_an_early_start_waiting_for_the_installer(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """As the page's early start is refused while jobs wait or run, one that waits for the installer is dropped when a
    job comes: the card is the job's tool's first."""
    state, adapters = adapters_with_state(tmp_path, {"imesh": "installed", "forge": "installed"})
    go = tmp_path / "go"
    installer = Installer(tmp_path, [
        ["sleep", 0.6], ["progress", progress("forge", forge=("running", "Installing torch", 0.3),
                                              imesh=("skipped", "", None))],
        ["wait_for", str(go)], ["progress", progress(None, forge=("done", "", 1.0), imesh=("skipped", "", None))],
        ["wait_for", str(tmp_path / "never")]])
    store = ProjectStore(tmp_path / "projects")
    store.create_project("Demo")
    pid = store.add_prop("Demo", "Box")["id"]

    async def main() -> None:
        async with running(tmp_path, adapters, installer.bg) as pm:
            pm.warm("forge")
            queue = JobQueue(pm, store, pm.settings, adapters, pm.client)
            queue.start()
            job = await queue.submit("retopo", "Demo", [pid], {"method": "imesh"})
            await until(lambda: queue.get(job["id"])["status"] == "done", what="the job")
            go.touch()
            await until(lambda: installer.bg.component("forge") is None, what="the installer to be through")
            await asyncio.sleep(1.0)
            assert pm.status("forge")["state"] == "stopped" and launches(pm, "forge") == 0
            await queue.close()

    asyncio.run(main())
    assert errors_logged(caplog) == []


def test_a_progress_file_of_an_earlier_run_is_ignored(tmp_path: Path) -> None:
    installer = Installer(tmp_path, [["exit", 0]])
    installer.progress_file.write_text(json.dumps(progress("forge", forge=("running", "Old", 0.5))), encoding="utf-8")

    async def main() -> None:
        installer.bg.start()
        await until(lambda: installer.bg.snapshot()["finished"], what="the installer to end")
        assert installer.bg.snapshot() == {"running": False, "finished": True, "error": None, "current": None,
                                           "components": {}, "message": None}
        assert not installer.progress_file.exists()
        assert installer.bg.component("forge") is None and installer.bg.settled()
        await installer.bg.close()

    asyncio.run(main())


def test_the_installer_can_run_again_and_dies_with_the_hub_for_good(tmp_path: Path) -> None:
    pidfile = tmp_path / "installer.pid"
    installer = Installer(tmp_path, [["exit", 3]])

    async def main() -> None:
        installer.bg.start()
        await until(lambda: installer.bg.snapshot()["finished"], what="the run that fails")
        installer.set_steps([["pid", str(pidfile)], ["progress", progress("pixal3d", pixal3d=(
            "running", "Downloading the AI models", 0.1))], ["wait_for", str(tmp_path / "never")]])
        installer.bg.restart()                                      # "Try again" after a failure
        await until(lambda: pidfile.exists() and pidfile.read_text(), what="the installer")
        pid = int(pidfile.read_text())
        with pytest.raises(ToolError) as e:
            installer.bg.restart()
        assert e.value.status_code == 409
        await installer.bg.close()
        assert not pid_alive(pid)
        # The hub is going: who waited for the installer to be through (Hi3D's measurement runs it once more) starts
        # no new one behind the hub's back.
        killed = installer.bg.proc
        pidfile.unlink()
        installer.bg.restart()
        await asyncio.sleep(0.5)
        assert installer.bg.proc is killed and installer.bg.finished() and not pidfile.exists()

    asyncio.run(main())


def test_the_installer_command_and_its_python(monkeypatch: pytest.MonkeyPatch) -> None:
    assert installer_argv(Path("C:/py/python.exe")) == [
        str(Path("C:/py/python.exe")), str(paths.CODE / "install.py"), "--if-needed", "--skip", "hub",
        "--progress-file", str(PROGRESS_FILE)]
    assert PROGRESS_FILE == paths.INSTALL_PROGRESS == paths.VENVS / "install-progress.json"
    monkeypatch.setenv("SPELLCAST_BASE_PYTHON", '"D:\\dev\\python.exe"')
    assert installer_bg.base_python() == Path("D:/dev/python.exe")
    monkeypatch.delenv("SPELLCAST_BASE_PYTHON")
    monkeypatch.setattr(paths, "PORTABLE_PYTHON", Path("Z:/missing/python.exe"))
    assert installer_bg.base_python() == Path(sys._base_executable)


def test_tail_lines_of_a_big_log(tmp_path: Path) -> None:
    log = tmp_path / "install.log"
    log.write_text("".join(f"line {i:07d}\n" for i in range(60_000)), encoding="utf-8")     # 780 KB
    assert tail_lines(log, 3) == ["line 0059997", "line 0059998", "line 0059999"]
    assert len(tail_lines(log, 5000)) == 2000
    assert all(line.startswith("line ") and len(line) == 12 for line in tail_lines(log, 2000))
    assert tail_lines(log, 0) == [] and tail_lines(tmp_path / "missing.log", 5) == []


# ---- HTTP API --------------------------------------------------------------------------------------

@pytest.fixture
def app_with(tmp_path: Path) -> Iterator[Any]:
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<h1>Spellcast3D</h1>", encoding="utf-8")

    def build(installer: BackgroundInstall | None, adapters: dict[str, Any]) -> TestClient:
        app = create_app(adapters, settings=make_settings(tmp_path), store=ProjectStore(tmp_path / "projects"),
                         static_dir=static, logs_dir=tmp_path / "logs", installer=installer,
                         gpu_probe=lambda: GpuInfo(0, "Fake RTX 3060", 8.6, 12288, 3000, "580.10"))
        return TestClient(app, base_url="http://127.0.0.1")

    yield build


def _poll(client: TestClient, key: Any, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get("/api/status").json()
        if key(status):
            return status
        time.sleep(0.05)
    raise AssertionError(f"/api/status never matched: {status}")


def test_api_install_status_log_and_retry(tmp_path: Path, app_with: Any) -> None:
    state, adapters = adapters_with_state(tmp_path, {"imesh": "installed"})
    go = tmp_path / "go"
    installer = Installer(tmp_path, [["progress", progress("forge", forge=("running", "Installing torch", 0.3),
                                                           imesh=("skipped", "", None))],
                                     ["wait_for", str(go)], ["state", str(state), {"imesh": "installed",
                                                                                   "forge": "installed"}],
                                     ["exit", 0]])
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "install.log").write_text("first\nsecond\nthird\n", encoding="utf-8")
    with app_with(installer.bg, adapters) as client:
        status = _poll(client, lambda s: s["install"]["components"])
        assert status["install"]["running"] and status["install"]["current"] == "forge"
        assert status["tools"]["forge"]["state"] == "installing"
        assert "30%" in status["tools"]["forge"]["message"]
        started = client.post("/api/tools/forge/start")
        assert started.status_code == 409 and "being installed" in started.json()["detail"]
        assert client.post("/api/install/start").status_code == 409
        assert client.get("/api/install/log?tail=2").json() == {"lines": ["second", "third"]}

        go.touch()
        status = _poll(client, lambda s: s["install"]["finished"])
        assert status["install"]["error"] is None and status["tools"]["forge"]["state"] == "stopped"
        again = client.post("/api/install/start").json()           # runs the installer once more
        assert again["finished"] is False
        _poll(client, lambda s: s["install"]["finished"])

    _, plain = adapters_with_state(tmp_path, {"forge": "installed", "imesh": "installed"})
    with app_with(None, plain) as client:
        assert client.get("/api/status").json()["install"] == IDLE
        refused = client.post("/api/install/start")
        assert refused.status_code == 409 and "run-spellcast3d.bat" in refused.json()["detail"]


def test_the_console_says_how_to_open_the_page_when_the_installer_is_through() -> None:
    from spellcast.installer_bg import done_banner

    lines = done_banner("http://127.0.0.1:7770", True)
    assert any("Spellcast3D is ready to use." in line for line in lines)
    assert any("enter 127.0.0.1:7770 into its address bar" in line for line in lines)
    assert not any("already open" in line for line in lines)            # no aside after the one thing to do
    lines = done_banner("http://127.0.0.1:7770", False)
    assert any("needs another try" in line for line in lines)


def test_the_ready_banner_waits_for_a_quiet_console(tmp_path: Path) -> None:
    """installer_bg._say_ready: the banner comes after READY_QUIET seconds without a console line, so that it is
    the last thing in the window (the tools a waiting job starts print right after the installer)."""
    from spellcast import installer_bg
    from spellcast.installer_bg import BackgroundInstall, console_echo, console_touched

    lines: list[str] = []
    bg = BackgroundInstall(["x"], cwd=tmp_path, progress_file=tmp_path / "p.json", lock_file=tmp_path / "l",
                           echo=lines.append, page_url="http://127.0.0.1:7770", ready_quiet=0.3)

    async def main() -> None:
        console_touched()
        task = asyncio.create_task(bg._say_ready(True))
        await asyncio.sleep(0.15)
        console_touched()                       # a tool said something: the clock starts again
        await asyncio.sleep(0.2)
        assert lines == [], "not yet: the console was busy 0.2 s ago"
        await asyncio.sleep(0.25)
        await asyncio.wait_for(task, 2)
        assert any("ready to use" in line for line in lines)
        console_echo("")                                        # the real echo counts as console activity
        assert installer_bg.console_quiet_for() < 0.1

    asyncio.run(main())
