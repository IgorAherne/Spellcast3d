"""Every venv's packages are pinned: its lock (install/constraints-<venv>.txt) holds an exact version of every package
that any way of installing into it brings, and the check after an install tells real conflicts from those left on
purpose. No network: the files and the installer's constants are read."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from spellcast import paths
from spellcast.install import components, venv_locks, sdcpp, venvs
from spellcast.install import wheels as prebuilt
from spellcast.install.runner import Ctx, Output

SYSTEMS = ("win32", "linux")
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]+\])?==([^\s;]+)$")
_URL = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*) @ https://\S+/([A-Za-z0-9_.]+)-([0-9][^-]*)-[^/]+\.whl$")


def _lock(venv_id: str, system: str) -> dict[str, str]:
    return venv_locks.read_lock(venv_locks.lock_file(venv_id), system)


def _version(wheel: str) -> tuple[str, str]:
    name, version = Path(wheel).name.split("-")[:2]
    return venv_locks.key(name), version


def _requirement_files() -> dict[str, list[Path]]:
    retopo = {c.id: [p for p in c.requirement_files().values() if p.is_file()]
              for c in components.COMPONENTS if isinstance(c, components._RetopoTool)}
    return {paths.HUB: [components.HUB_REQUIREMENTS], paths.IMESH: [components.IMESH_REQUIREMENTS],
            paths.QWEN: [components.Qwen().requirements_file()], **retopo}


def test_every_venv_has_a_lock_or_is_declared_without_one() -> None:
    assert set(venv_locks.LOCKED) | set(venv_locks.NOT_LOCKED) == set(paths.ALL_VENV_IDS)
    assert not set(venv_locks.LOCKED) & set(venv_locks.NOT_LOCKED)
    assert set(venv_locks.UNMET) == set(venv_locks.LOCKED)
    for venv_id in venv_locks.LOCKED:
        for system in SYSTEMS:
            assert _lock(venv_id, system), f"{venv_id}: an empty lock for {system}"


def test_a_lock_takes_exact_pins_alone(tmp_path: Path) -> None:
    lock = tmp_path / "constraints-x.txt"
    for bad in ("numpy>=1.24", "numpy", "numpy==2.2.6 ; python_version < '3.12'", "numpy @ https://example.org/n.whl"):
        lock.write_text(f"# a comment\n{bad}\n", encoding="utf-8")
        with pytest.raises(venv_locks.LockError):
            venv_locks.read_lock(lock, "win32")
    lock.write_text("numpy==2.2.6\nNumPy==2.2.6\n", encoding="utf-8")
    with pytest.raises(venv_locks.LockError, match="twice"):
        venv_locks.read_lock(lock, "win32")
    lock.write_text('a==1 ; sys_platform == "win32"\na==2 ; sys_platform == "linux"\nb_c==3\n', encoding="utf-8")
    assert venv_locks.read_lock(lock, "win32") == {"a": "1", "b-c": "3"}
    assert venv_locks.read_lock(lock, "linux") == {"a": "2", "b-c": "3"}


def test_every_requirement_is_an_exact_pin_and_the_locks_version() -> None:
    for venv_id, files in _requirement_files().items():
        for file in files:
            lines = [line.strip() for line in file.read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.lstrip().startswith("#")]
            for system, here in (("win32", lines), ("linux", components.requirements_elsewhere(lines))):
                lock = _lock(venv_id, system)
                for line in here:
                    m = _PIN.match(line) or _URL.match(line)
                    assert m is not None, f"{file.name}: {line!r} is no exact pin"
                    name, version = venv_locks.key(m.group(1)), m.group(3)
                    assert lock.get(name) == version, f"{file.name} ({system}): {line} - the lock has {lock.get(name)}"


def test_the_installers_own_pins_are_locked() -> None:
    held = {paths.PIXAL3D: components.HI3D_PACKAGES + (components.HF_XET, components.PIXAL3D_SPACES),
            paths.QWEN: tuple(pin for pin in components.PROFILER_PINS.values() if pin != components.TORCH[0])}
    for venv_id in venv_locks.LOCKED:
        for system in SYSTEMS:
            lock = _lock(venv_id, system)
            assert lock["pip"] == venvs.PIP_VERSION
            for pin in held.get(venv_id, ()):
                name, version = pin.split("==")
                assert lock.get(venv_locks.key(name)) == version, f"{venv_id} ({system}): {pin}"
    for pin in sdcpp.CUDA_PACKAGES:         # Qwen-Image's CUDA runtime off Windows
        name, version = pin.split("==")
        assert _lock(paths.QWEN, "linux")[venv_locks.key(name)] == version


def test_what_the_installer_pins_on_its_command_lines_is_in_no_lock() -> None:
    """One owner per pin: what a component pins itself (pinned_here: PyTorch's build, with CU126's CUDA packages over
    it) is in components.py alone."""
    def keys(pins: tuple[str, ...]) -> set[str]:
        return {venv_locks.key(pin.split("==")[0]) for pin in pins}

    for c in components.COMPONENTS:
        if c.id in venv_locks.NOT_LOCKED:
            continue
        cu126 = keys(components.CU126.torch + components.CU126.over) if c.needs_torch else set()
        owned = keys(c.pinned_here()) | cu126
        for system in SYSTEMS:
            assert not owned & set(_lock(c.id, system)), c.id


def test_the_prebuilt_wheels_are_locked() -> None:
    windows = {paths.IMESH: [components.XATLAS_WHEEL, components.Imesh.wheel()],
               **{c.id: list(c.wheels) for c in components.COMPONENTS if isinstance(c, components._RetopoTool)}}
    if not prebuilt.WINDOWS:        # (there these are this system's downloads, which their pins below speak for)
        windows = {}
    for venv_id, files in windows.items():
        for wheel in files:
            if wheel is None or not wheel.is_file():
                assert wheel is not None and wheel.parent == prebuilt.PIXAL3D_WHL, f"{wheel} is missing"
                continue        # code/pixal3d is a submodule: not checked out here
            name, version = _version(wheel.name)
            assert _lock(venv_id, "win32")[name] == version, f"{venv_id}: {wheel.name}"
    pinned = json.loads((venv_locks.INSTALL_DIR / "linux-wheels.json").read_text(encoding="utf-8"))
    linux = {paths.IMESH: components.Imesh.linux_wheels, paths.PIXAL3D: prebuilt.PIXAL3D_LINUX,
             **{c.id: c.wheel_projects for c in components.COMPONENTS if isinstance(c, components._RetopoTool)}}
    for venv_id, projects in linux.items():
        for project in projects:
            name, version = _version(pinned[project]["file"])
            version = pinned[project].get("version", version)     # what its METADATA declares, where that differs
            assert _lock(venv_id, "linux")[name] == version, f"{venv_id}: {pinned[project]['file']}"


def test_pixal3ds_install_py_asks_for_locked_packages_alone() -> None:
    if not (paths.PIXAL3D_DIR / "install.py").is_file():
        pytest.skip("code/pixal3d is not checked out")
    general, torch_index = components._pixal3d_pip_pins()
    assert general and components._pixal3d_unlocked(general + torch_index) == []
    _, tree = components._pixal3d_install_py()
    lock = _lock(paths.PIXAL3D, "win32")
    for name in ("UTILS3D_WHEEL", "UTILS3D_MOGE_ARCHIVE", "MOGE_ARCHIVE"):
        url = components._str_assigned(tree, name)
        assert url.endswith(".whl") or re.search(r"/archive/[0-9a-f]{40}\.zip$", url), f"{name} is not pinned: {url}"
    assert lock["utils3d"] == "0.0.2" and lock["utils3d-moge"] and lock["moge"]
    for wheel in prebuilt.PIXAL3D_WHL.glob("*.whl"):
        name, version = _version(wheel.name)
        if name != "pillow-simd":       # never installed (install.py --no-pillow-simd)
            assert lock[name] == version, wheel.name


def test_an_install_py_pin_the_lock_does_not_hold_is_named() -> None:
    assert components._pixal3d_unlocked(("trimesh==4.10.1", "ninja", "gradio==6.14.0")) == []
    assert components._pixal3d_unlocked(("gradio==6.0.1",)) == ["gradio==6.0.1 (the lock: 6.14.0)"]
    assert components._pixal3d_unlocked(("trimesh==9.9", "brand-new")) == [
        "trimesh==9.9 (the lock: 4.10.1)", "brand-new (not in the lock)"]


def test_the_unmet_requirements_belong_to_locked_packages() -> None:
    for venv_id, entries in venv_locks.UNMET.items():
        assert len(set(entries)) == len(entries)
        for entry in entries:
            for system in SYSTEMS:
                assert venv_locks.key(entry.package) in _lock(venv_id, system), f"{venv_id}: {entry}"
            assert entry.why


def test_the_build_lock_pins_what_builds_a_source_package() -> None:
    """MoGe and utils3d-moge (archives) and the two locked packages PyPI has as source alone are built in pip's
    isolated build environment: setuptools, wheel and wheel's packaging there are pinned too."""
    for system in SYSTEMS:
        pins = venv_locks.read_lock(venv_locks.BUILD_LOCK, system)
        assert set(pins) == {"setuptools", "wheel", "packaging"}
    sources = {"antlr4-python3-runtime": "4.9.3", "pyopengl": "3.1.0"}       # no wheel on PyPI at these versions
    assert sources.items() <= _lock(paths.TRIFLOW, "win32").items()


def test_every_pip_install_takes_the_venvs_lock() -> None:
    for venv_id in venv_locks.LOCKED:
        options = venv_locks.pip_options(venv_id)
        assert options[:4] == ["-c", str(venv_locks.lock_file(venv_id)), "--build-constraint",
                               str(venv_locks.BUILD_LOCK)]
        assert ("--no-warn-conflicts" in options) == bool(venv_locks.UNMET[venv_id])
    assert venv_locks.pip_options(paths.FORGE) == []


# ---- the check after an install ---------------------------------------------------------------------------

def test_every_install_ends_with_the_check_of_its_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """install/main.py: a component's install() is followed by its check (before it is called ready); a repair, which
    installs no package, is not."""
    import argparse

    from spellcast.install import main as install_main, preflight, state
    from spellcast.install.main import Pending

    monkeypatch.setattr(paths, "INSTALL_STATE", tmp_path / "install-state.json")
    monkeypatch.setattr(install_main.venvs, "ensure", lambda *a, **k: None)
    monkeypatch.setattr(install_main, "_gpu_info", lambda: None)
    hub = components.Hub()
    steps: list[str] = []
    monkeypatch.setattr(hub, "prepare", lambda ctx: None)
    monkeypatch.setattr(hub, "install", lambda ctx: steps.append("install"))
    monkeypatch.setattr(hub, "repair", lambda ctx: steps.append("repair"))
    monkeypatch.setattr(hub, "check_packages", lambda ctx: steps.append("check"))
    args = argparse.Namespace(reinstall=(), force_pixal3d=False)
    ctx = Ctx(_Out(), False, Path(sys.executable))
    assert install_main._install_one(ctx, hub, preflight.Report(), args, Pending("an update changed it"))[0] \
        == state.INSTALLED
    assert steps == ["install", "check"]
    steps.clear()
    install_main._install_one(ctx, hub, preflight.Report(), args, Pending("models are missing", repair=True))
    assert steps == ["repair"]


class _Out(Output):
    def __init__(self) -> None:
        super().__init__(transient=False)
        self.lines: list[str] = []
        self.logged: list[str] = []

    def line(self, text: str = "") -> None:
        self.lines.append(text)

    def log_only(self, text: str) -> None:
        self.logged.append(text)


def _check(monkeypatch: pytest.MonkeyPatch, venv_id: str, installed: dict[str, str], pip_check: list[str],
           pinned_here: dict[str, str] | None = None, required_by: dict[str, list[str]] | None = None,
           logged: list[str] | None = None) -> list[str]:
    """venv_locks.check on a venv that pip inspect / pip check / pip show (test doubles) describe so -> the console's
    lines (`required_by`: {name: the installed packages that require it}, none where absent; `logged` collects the
    log's lines)."""
    def pip(ctx: Ctx, venv: str, *args: str) -> subprocess.CompletedProcess[str]:
        if args[0] == "inspect":
            dists = [{"metadata": {"name": name, "version": version}} for name, version in installed.items()]
            return subprocess.CompletedProcess(args, 0, json.dumps({"version": "1", "installed": dists}), "")
        if args[0] == "show":
            blocks = [f"Name: {name}\nVersion: {installed[name]}\nRequires: \n"
                      f"Required-by: {', '.join((required_by or {}).get(name, []))}" for name in args[1:]]
            return subprocess.CompletedProcess(args, 0, "\n---\n".join(blocks) + "\n", "")
        lines = "\n".join(pip_check) or "No broken requirements found."
        return subprocess.CompletedProcess(args, 1 if pip_check else 0, lines + "\n", "")

    monkeypatch.setattr(venv_locks, "_pip", pip)
    ctx = Ctx(_Out(), False, Path(sys.executable))
    venv_locks.check(ctx, venv_id, "Pixal3D", pinned_here or {})
    if logged is not None:
        logged.extend(ctx.out.logged)       # type: ignore[attr-defined]
    return ctx.out.lines        # type: ignore[attr-defined]


def _pixal3d_as_locked() -> dict[str, str]:
    return _lock(paths.PIXAL3D, sys.platform)


MOGE = ["moge 3.0.0 requires matplotlib, which is not installed.",
        "moge 3.0.0 requires pipeline, which is not installed.",
        "moge 3.0.0 has requirement trimesh>=4.11, but you have trimesh 4.10.1."]


def test_the_conflicts_left_on_purpose_say_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing on the console; the log says once that they are expected, each with its reason, and not pip's lines."""
    logged: list[str] = []
    assert _check(monkeypatch, paths.PIXAL3D, _pixal3d_as_locked(), MOGE, logged=logged) == []
    unmet = venv_locks.UNMET[paths.PIXAL3D]
    assert logged == [
        "Pixal3D's packages leave these requirements unmet on purpose, as expected (nothing to fix; pip check names "
        "them):",
        *(f"    {e.package} -> {e.requirement}: {e.why}" for e in unmet),
        f"Pixal3D's {len(_pixal3d_as_locked())} packages are the tested ones."]
    assert not any(line in text for line in MOGE for text in logged)


def test_a_real_conflict_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    real = "accelerate 1.13.0 has requirement numpy<2, but you have numpy 2.2.6."
    logged: list[str] = []
    lines = _check(monkeypatch, paths.PIXAL3D, _pixal3d_as_locked(), MOGE + [real], logged=logged)
    assert lines[0] == "Warning: Pixal3D's packages do not all fit together (pip check):"
    assert lines[1] == f"    {real}" and len(lines) == 3 and "may not work" in lines[2]
    # of pip's own lines only the real conflict's is shown; the expected ones are named as such, once
    assert not any(line in text for line in MOGE for text in logged)
    assert sum("unmet on purpose, as expected" in text for text in logged) == 1
    # an unmet requirement of the listed package at another version than the lock's is no entry either
    other = _pixal3d_as_locked() | {"moge": "3.1.0"}
    lines = _check(monkeypatch, paths.PIXAL3D, other, [line.replace("3.0.0", "3.1.0") for line in MOGE])
    assert "    moge 3.1.0, tested: 3.0.0" in lines and f"    {MOGE[0].replace('3.0.0', '3.1.0')}" in lines
    # a line pip check prints in another form is reported as it is
    odd = "torch 2.8.0 is not supported on this platform"
    assert f"    {odd}" in _check(monkeypatch, paths.PIXAL3D, _pixal3d_as_locked(), MOGE + [odd])


def test_another_version_and_a_package_a_locked_one_requires_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    installed = _pixal3d_as_locked() | {"numpy": "2.3.0", "fsspec-extra": "1.0", "xformers": "0.0.32"}
    lines = _check(monkeypatch, paths.PIXAL3D, installed, MOGE,
                   required_by={"fsspec-extra": ["xformers", "accelerate"]})
    assert lines[0].startswith("Warning: Pixal3D's packages are not the tested ones (")
    assert set(lines[1:3]) == {"    numpy 2.3.0, tested: 2.2.6",
                               "    fsspec-extra 1.0, not in the lock (required by accelerate)"}
    assert len(lines) == 4 and "may not work as tested" in lines[3]
    # what the installer pins on its own command lines is no departure
    assert _check(monkeypatch, paths.PIXAL3D, _pixal3d_as_locked() | {"torch": "2.8.0+cu128"}, MOGE,
                  {"torch": "2.8.0+cu128"}) == []


def test_a_package_no_locked_one_requires_is_named_in_the_log_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """What an older install left (1.1.2's gradio brought aiofiles and ffmpy; xformers came with an older Pixal3D)
    or a developer added cannot change what was tested: the artist is told nothing. A package only such a leftover
    requires (pytest's pluggy) is one too."""
    leftovers = {"aiofiles": "24.1.0", "ffmpy": "1.0.0", "xformers": "0.0.32.post2", "pytest": "9.0.0",
                 "pluggy": "1.6.0"}
    logged: list[str] = []
    lines = _check(monkeypatch, paths.PIXAL3D, _pixal3d_as_locked() | leftovers, MOGE,
                   required_by={"pluggy": ["pytest"]}, logged=logged)
    assert lines == []
    assert any(all(f"{name} {version}" in text for name, version in leftovers.items()) for text in logged)
    assert any(f"{len(_pixal3d_as_locked())} packages are the tested ones" in text for text in logged)


def test_the_check_names_each_tool_as_the_owner_in_plain_english() -> None:
    assert venv_locks.possessive("Pixal3D") == "Pixal3D's"
    assert venv_locks.possessive("Instant Meshes") == "Instant Meshes'"


def test_a_listed_requirement_that_no_longer_is_unmet_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = _check(monkeypatch, paths.PIXAL3D, _pixal3d_as_locked(), MOGE[:2])
    assert "is out of date" in lines[0] and lines[1:] == ["    moge -> trimesh"]
