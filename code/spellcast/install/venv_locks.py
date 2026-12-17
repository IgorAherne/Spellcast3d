"""The packages of each venv, pinned: its lock, and the check of the venv after an install.

A venv's lock (constraints-<venv>.txt) names the exact version of every package it may hold. Every pip install into
the venv takes it as constraints (Ctx.pip), so a new release of any package, however deep in the dependencies,
changes nothing. After an install, check() compares the venv with it (pip inspect) and asks pip which requirements
of the installed packages are unmet (pip check): the ones UNMET lists are left so on purpose, named in the log once
with their reasons, as expected; anything else is reported as a problem, and so is a listed one that no longer holds,
so the list cannot rot.
A package the lock does not name is a hole in it only if a package of the lock requires it; one that none requires
(left by an older install, or added by hand) cannot change what was tested, and is named in the log alone.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from .. import paths

if TYPE_CHECKING:
    from .runner import Ctx

INSTALL_DIR = Path(__file__).parent
LOCKED = (paths.HUB, paths.IMESH, paths.QWEN, paths.PIXAL3D, paths.LATO2, paths.TRIFLOW)
# Forge Neo's own launcher (code/forge/launch.py) installs its packages, some over another's requirement (gradio 4.40.0
# asks for pillow below 11, Forge's requirements pin 12.3.0): no single lock holds that, and Forge Neo has none.
NOT_LOCKED = (paths.FORGE,)

_LINE = re.compile(r'^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+?)(?:\s*;\s*sys_platform\s*==\s*"(win32|linux)")?$')


class LockError(Exception):
    pass


class Unmet(NamedTuple):
    """A requirement of an installed package that the venv leaves unmet on purpose."""
    package: str
    requirement: str
    why: str


_MOGE_RUNS = "Pixal3D runs moge.model.v2 alone, which imports no more than torch, numpy and utils3d"
_LATO2_VOXEL = "only o_voxel's io and rasterize import it; LATO.2's launcher loads o_voxel.convert alone"
_ROOTPATH = "a test tool of rootpath's own tests; TriFlow's torchsparse imports rootpath for its path helpers"
UNMET: dict[str, tuple[Unmet, ...]] = {
    paths.HUB: (),
    paths.IMESH: (),
    paths.QWEN: (),
    paths.PIXAL3D: (
        Unmet("moge", "matplotlib", f"its colour maps (moge/utils/vis.py), never drawn: {_MOGE_RUNS}"),
        Unmet("moge", "pipeline", f"its training and test data loaders, never run: {_MOGE_RUNS}"),
        Unmet("moge", "trimesh", f"4.11 or newer for its scripts' mesh export, never run: {_MOGE_RUNS}; the 3D stage "
                                 f"is tested on the pinned trimesh"),
    ),
    paths.LATO2: (
        Unmet("flash-attn", "einops", "only flash_attn's layers, models and padding helpers import it; LATO.2 calls "
                                      "flash_attn_varlen_func"),
        Unmet("o-voxel", "easydict", _LATO2_VOXEL),
        Unmet("o-voxel", "plyfile", _LATO2_VOXEL),
        Unmet("o-voxel", "zstandard", _LATO2_VOXEL),
    ),
    paths.TRIFLOW: (
        Unmet("meshiki", "kiui", "meshiki's __init__ needs numpy and trimesh alone; TriFlow uses no more"),
        Unmet("meshiki", "pymeshlab", "GPL and never imported by the meshiki TriFlow uses"),
        Unmet("rootpath", "codecov", _ROOTPATH),
        Unmet("rootpath", "colour-runner", _ROOTPATH),
        Unmet("rootpath", "coverage", _ROOTPATH),
        Unmet("rootpath", "deepdiff", _ROOTPATH),
        Unmet("rootpath", "tox", _ROOTPATH),
        Unmet("torchsparse", "backports-cached-property", "torchsparse takes functools.cached_property, which "
                                                          "Python 3.8 and newer have"),
        Unmet("torchsparse", "wheel", "a build tool of its source build, never imported"),
    ),
}


def key(name: str) -> str:
    """A project name as pip compares them ("Jinja2" / "nest_asyncio" -> "jinja2" / "nest-asyncio")."""
    return re.sub(r"[-_.]+", "-", name).lower()


def possessive(title: str) -> str:
    """The title as the owner in a sentence: Pixal3D's, Instant Meshes'."""
    return f"{title}'" if title.endswith("s") else f"{title}'s"


def lock_file(venv_id: str) -> Path:
    return INSTALL_DIR / f"constraints-{venv_id}.txt"


BUILD_LOCK = INSTALL_DIR / "constraints-build.txt"


def read_lock(file: Path, system: str = sys.platform) -> dict[str, str]:
    """{project key: version} of a lock file for that system ("win32" or "linux")."""
    pins: dict[str, str] = {}
    for number, raw in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if m is None:
            raise LockError(f"{file.name} line {number} is not name==version (with at most a sys_platform marker): "
                            f"{line}")
        name, version, only = m.groups()
        if only not in (None, system):
            continue
        if key(name) in pins:
            raise LockError(f"{file.name} pins {name} twice for {system}")
        pins[key(name)] = version
    return pins


def pip_options(venv_id: str) -> list[str]:
    """What every `pip install` into the venv adds: its lock as constraints, the build lock as the constraints of
    a source package's build, and - where its packages leave requirements unmet on purpose - no conflict warning from
    pip's resolver (check() reports every conflict instead, and pip prints that list after any install that touches a
    package such a requirement belongs to)."""
    if venv_id in NOT_LOCKED:
        return []
    quiet = ["--no-warn-conflicts"] if UNMET[venv_id] else []
    return ["-c", str(lock_file(venv_id)), "--build-constraint", str(BUILD_LOCK), *quiet]


def check(ctx: Ctx, venv_id: str, title: str, pinned_here: dict[str, str], unmet_here: tuple[Unmet, ...] = ()) -> None:
    """After an install: the venv holds its lock's versions (or `pinned_here`'s: {key: version} the installer pins on
    its own command lines), nothing else that a locked package requires, and every unmet requirement is one of
    UNMET's (or `unmet_here`'s). What is not is printed as a warning; nothing is printed when all is as tested."""
    whose = possessive(title)
    if ctx.dry_run:
        ctx.out.line(f"  > (the check of {whose} packages: pip inspect, pip check)")
        return
    try:
        installed, exact = _inspect(ctx, venv_id)
        broken = _pip_check(ctx, venv_id)
        allowed = {**read_lock(lock_file(venv_id)), **exact, **pinned_here}
        outside = [(name, version) for name, version in installed if key(name) not in allowed]
        required_by = _required_by(ctx, venv_id, [name for name, _ in outside])
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        ctx.out.line(f"Warning: {whose} packages could not be checked ({e}).")
        return
    differ = [f"{name} {version}, tested: {allowed[key(name)]}" for name, version in installed
              if key(name) in allowed and allowed[key(name)] != version]
    leftovers = []
    for name, version in outside:
        locked_requirers = [r for r in required_by[key(name)] if key(r) in allowed]
        if locked_requirers:
            differ.append(f"{name} {version}, not in the lock (required by {', '.join(locked_requirers)})")
        else:
            leftovers.append(f"{name} {version}")
    on_purpose = UNMET[venv_id] + unmet_here
    versions = {key(name): version for name, version in installed}
    met: set[Unmet] = set()
    problems = []
    for line in broken:
        entry = _unmet_entry(line, on_purpose, versions, allowed)
        if entry is None:
            problems.append(line)
        else:
            met.add(entry)
    rotten = [e for e in on_purpose if e not in met]
    expected = [e for e in on_purpose if e in met]
    if expected:
        ctx.out.log_only(f"{whose} packages leave these requirements unmet on purpose, as expected (nothing to fix; "
                         f"pip check names them):")
        for e in expected:
            ctx.out.log_only(f"    {e.package} -> {e.requirement}: {e.why}")
    lock = paths.shown(lock_file(venv_id))
    if differ:
        ctx.out.line(f"Warning: {whose} packages are not the tested ones ({lock}):")
        for text in differ:
            ctx.out.line(f"    {text}")
    if problems:
        ctx.out.line(f"Warning: {whose} packages do not all fit together (pip check):")
        for text in problems:
            ctx.out.line(f"    {text}")
    if rotten:
        ctx.out.line(f"Warning: Spellcast3D's list of the requirements {whose} packages leave unmet on purpose "
                     f"(install/venv_locks.py) is out of date. Met or gone now:")
        for e in rotten:
            ctx.out.line(f"    {e.package} -> {e.requirement}")
    if differ or problems:
        ctx.out.line(f"  {title} may not work as tested. Please report this, with "
                     f"{paths.shown(paths.log_file('install'))}.")
    if leftovers:
        ctx.out.log_only(f"{whose} venv also holds packages its lock does not name and none of its packages "
                         f"requires (left by an older install, or added by hand): {', '.join(leftovers)}.")
    if not (differ or problems or rotten):
        ctx.out.log_only(f"{whose} {len(installed) - len(leftovers)} packages are the tested ones.")


_REQUIRES = re.compile(r"^(\S+) (\S+) requires (\S+), which is not installed\.$")
_HAS = re.compile(r"^(\S+) (\S+) has requirement .+, but you have (\S+) \S+\.$")


def _unmet_entry(line: str, on_purpose: tuple[Unmet, ...], versions: dict[str, str],
                 allowed: dict[str, str]) -> Unmet | None:
    """The entry of `on_purpose` a line of pip check's is, or None: the package at its tested version, and the
    requirement named. A line of any other form is no entry."""
    m = _REQUIRES.match(line) or _HAS.match(line)
    if m is None:
        return None
    package, version, requirement = key(m.group(1)), m.group(2), key(m.group(3))
    if versions.get(package) != version or allowed.get(package) != version:
        return None
    return next((e for e in on_purpose if key(e.package) == package and key(e.requirement) == requirement), None)


def _pip(ctx: Ctx, venv_id: str, *args: str) -> subprocess.CompletedProcess[str]:
    ctx.out.log_only(f"check: pip {' '.join(args)}")
    return subprocess.run([str(paths.venv_python(venv_id)), "-m", "pip", *args, "--disable-pip-version-check"],
                          cwd=paths.venv_dir(venv_id), env=ctx.env(venv_id, {"PYTHONUTF8": "1"}),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=300)


def _inspect(ctx: Ctx, venv_id: str) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """([(name, version)] of the venv's packages, {key: version} that its torch pins exactly - NVIDIA's CUDA packages
    and triton on Linux: they come with that PyTorch and no other)."""
    res = _pip(ctx, venv_id, "inspect")
    if res.returncode != 0:
        raise ValueError(f"pip inspect failed: {res.stderr.strip()[-300:]}")
    installed, exact = [], {}
    for dist in json.loads(res.stdout)["installed"]:
        meta = dist["metadata"]
        installed.append((meta["name"], meta["version"]))
        if key(meta["name"]) == "torch":
            for requirement in meta.get("requires_dist", []):     # (a package without requirements has no key)
                m = re.match(r"^([A-Za-z0-9._-]+)==([^\s;]+)\s*(;.*)?$", requirement)
                if m and "extra" not in (m.group(3) or ""):
                    exact[key(m.group(1))] = m.group(2)
    return installed, exact


def _required_by(ctx: Ctx, venv_id: str, names: list[str]) -> dict[str, list[str]]:
    """{key: [names of the installed packages that require it]} for those packages, as pip show tells it: pip weighs
    each requirement's environment markers, and leaves out those of extras."""
    if not names:
        return {}
    res = _pip(ctx, venv_id, "show", *names)
    if res.returncode != 0:
        raise ValueError(f"pip show failed: {res.stderr.strip()[-300:]}")
    found: dict[str, list[str]] = {}
    name = None
    for line in res.stdout.splitlines():
        field, _, value = line.partition(":")
        if field == "Name":
            name = key(value.strip())
        elif field == "Required-by" and name is not None:
            found[name] = [r.strip() for r in value.split(",") if r.strip()]
    missing = [n for n in names if key(n) not in found]
    if missing:
        raise ValueError(f"pip show named no requirers for {', '.join(missing)}")
    return found


def _pip_check(ctx: Ctx, venv_id: str) -> list[str]:
    """pip check's lines: none when every requirement of every package is met (exit 0). Not logged here: check() says
    which of them are left so on purpose, and prints the others."""
    res = _pip(ctx, venv_id, "check")
    if res.returncode == 0:
        return []
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return lines or [f"pip check failed: {res.stderr.strip()[-300:]}"]
