"""A submodule that is not cloned yet is fetched from its pinned line only (install/submodules.py), never from its
remote's default branch: by the installer, by TriFlow's nested checkouts, by a release build and by the update
scripts. Local bare repositories stand in for a tool's fork whose default branch holds a large file the pinned
branch does not. No network."""

from __future__ import annotations

import functools
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

from spellcast import paths
from spellcast.install import components, main, submodules
from spellcast.install.runner import Ctx, Output

GIT = shutil.which("git") or (str(paths.PORTABLE_GIT) if paths.PORTABLE_GIT.exists() else None)
pytestmark = pytest.mark.skipif(GIT is None, reason="git is not installed")
BIG = 2_000_000             # bytes of the default branch's demo file (random: it does not compress)
SUB = "code/tool"

Git = Callable[..., str]


@pytest.fixture
def git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Git:
    """git -C <folder> ... under a user config of the test's own, which lets a submodule be fetched from a folder of
    this PC (as git's own submodule clone does from GitHub)."""
    config = tmp_path / "gitconfig"
    config.write_text("[core]\n\tautocrlf = false\n[user]\n\tname = t\n\temail = t@t\n[init]\n\tdefaultBranch = main\n"
                      "[protocol \"file\"]\n\tallow = always\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))

    def run(cwd: Path, *args: str, check: bool = True) -> str:
        done = subprocess.run([GIT, "-C", str(cwd), *args], capture_output=True, text=True)
        assert done.returncode == 0 or not check, f"git {' '.join(args)}: {done.stdout}{done.stderr}"
        return done.stdout.strip()

    return run


class Fork:
    """A tool's fork: `main`, its default branch, holds a demo file of BIG bytes; `spellcast3d` does not."""

    def __init__(self, tmp_path: Path, git: Git) -> None:
        src = tmp_path / "fork-src"
        src.mkdir()
        git(src, "init", "-q", "-b", "main")
        (src / "tool.py").write_bytes(b"a = 1\nb = 2\n")
        git(src, "add", "-A")
        git(src, "commit", "-qm", "the original project")
        git(src, "branch", "spellcast3d")
        (src / "demo.bin").write_bytes(random.Random(0).randbytes(BIG))
        git(src, "add", "-A")
        git(src, "commit", "-qm", "demo files")
        self.big = git(src, "rev-parse", "HEAD:demo.bin")
        git(src, "switch", "-q", "spellcast3d")
        (src / "tool.py").write_bytes(b"a = 1\nb = 3\n")
        git(src, "commit", "-qam", "Spellcast3D's change")
        git(src, "switch", "-q", "main")
        self.bare = tmp_path / "fork.git"
        git(tmp_path, "clone", "-q", "--bare", str(src), str(self.bare))
        self.src, self.git = src, git

    def advance(self) -> None:
        """A commit on `spellcast3d` after the one the hub pins: the pin is behind the branch's tip."""
        self.git(self.src, "switch", "-q", "spellcast3d")
        (self.src / "later.py").write_bytes(b"later\n")
        self.git(self.src, "add", "-A")
        self.git(self.src, "commit", "-qm", "later")
        self.git(self.src, "push", "-q", str(self.bare), "spellcast3d")


def _hub(tmp_path: Path, git: Git, fork: Fork, branch: str | None, name: str = "hub",
         sub: str = SUB) -> tuple[Path, str]:
    """A superproject pinning the fork's `spellcast3d` tip at `sub`, .gitmodules naming `branch` (None: none), and
    a fresh clone of it without its submodules (as a release copy or an update meets a new tool). Returns that
    clone and the pinned commit."""
    hub = tmp_path / name
    hub.mkdir()
    git(hub, "init", "-q", "-b", "main")
    git(hub, "submodule", "add", "-q", "-b", "spellcast3d", fork.bare.as_uri(), sub)
    if branch is None:
        git(hub, "config", "-f", ".gitmodules", "--unset", f"submodule.{sub}.branch")
    else:
        git(hub, "config", "-f", ".gitmodules", f"submodule.{sub}.branch", branch)
    git(hub, "add", "-A")
    git(hub, "commit", "-qm", "pin the tool")
    pinned = git(hub, "rev-parse", f"HEAD:{sub}")
    clone = tmp_path / f"{name}-clone"
    git(tmp_path, "clone", "-q", hub.as_uri(), str(clone))
    assert not (clone / sub / ".git").exists()
    return clone, pinned


def _objects_bytes(git: Git, checkout: Path) -> int:
    objects = Path(git(checkout, "rev-parse", "--path-format=absolute", "--git-path", "objects"))
    return sum(f.stat().st_size for f in objects.rglob("*") if f.is_file())


def _has_object(checkout: Path, oid: str) -> bool:
    return subprocess.run([GIT, "-C", str(checkout), "cat-file", "-e", oid], capture_output=True).returncode == 0


def _assert_pinned_line_only(git: Git, clone: Path, sub: str, pinned: str, fork: Fork) -> None:
    checkout = clone / sub
    assert git(checkout, "rev-parse", "HEAD") == pinned
    assert (checkout / "tool.py").read_bytes() == b"a = 1\nb = 3\n"
    assert not _has_object(checkout, fork.big), "the default branch's demo file was downloaded"
    assert _objects_bytes(git, checkout) < BIG // 10
    # git's own layout: the data under the superproject's .git/modules, the checkout points there
    assert (checkout / ".git").is_file()
    assert git(clone, "submodule", "status", "--", sub).split()[0] == pinned


def _ctx() -> Ctx:
    return Ctx(Output(transient=False), dry_run=False, base_python=Path(sys.executable))


def _checkout(monkeypatch: pytest.MonkeyPatch, clone: Path) -> list[str]:
    """components.checkout_submodule (the installer's) for code/tool in `clone`; returns what it said."""
    said: list[str] = []
    monkeypatch.setattr(paths, "ROOT", clone)
    monkeypatch.setattr(components, "git_exe", lambda: GIT)
    ctx = _ctx()
    monkeypatch.setattr(ctx.out, "line", lambda text="": said.append(text))
    components.checkout_submodule(ctx, clone / SUB, "tool.py", "Tool")
    return said


# ---- the installer ---------------------------------------------------------------------------------------------

def test_the_installer_clones_a_new_tool_from_its_branch_only(tmp_path: Path, git: Git,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    fork = Fork(tmp_path, git)
    clone, pinned = _hub(tmp_path, git, fork, "spellcast3d")
    said = _checkout(monkeypatch, clone)
    _assert_pinned_line_only(git, clone, SUB, pinned, fork)
    assert f"{SUB}: cloned from its branch spellcast3d only (depth 1), not from its remote's default branch" in said
    # later updates ask the remote for that branch only
    assert git(clone / SUB, "config", "--get-all", "remote.origin.fetch") == \
        "+refs/heads/spellcast3d:refs/remotes/origin/spellcast3d"


def test_a_pin_behind_the_branch_tip_is_fetched_at_depth_one(tmp_path: Path, git: Git,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    fork = Fork(tmp_path, git)
    clone, pinned = _hub(tmp_path, git, fork, "spellcast3d")
    fork.advance()
    assert git(fork.bare, "rev-parse", "spellcast3d") != pinned
    _checkout(monkeypatch, clone)
    _assert_pinned_line_only(git, clone, SUB, pinned, fork)
    assert git(clone / SUB, "rev-list", "--count", pinned) == "1"           # depth 1: the commit alone


def test_without_the_branch_git_s_own_clone_runs_as_before(tmp_path: Path, git: Git,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    fork = Fork(tmp_path, git)
    clone, pinned = _hub(tmp_path, git, fork, "gone")           # .gitmodules names a branch the fork does not have
    said = _checkout(monkeypatch, clone)
    assert any(line.startswith(f"{SUB}: could not be cloned from its branch gone (") and
               line.endswith("), so git's own clone follows") for line in said), said
    assert git(clone / SUB, "rev-parse", "HEAD") == pinned
    assert (clone / SUB / ".git").is_file()                     # nothing of the attempt is left in the way
    assert _has_object(clone / SUB, fork.big)                   # (the present way: the default branch first)


def test_a_tool_cloned_already_is_left_to_git_submodule_update(tmp_path: Path, git: Git) -> None:
    fork = Fork(tmp_path, git)
    clone, pinned = _hub(tmp_path, git, fork, "spellcast3d")
    git(clone, "submodule", "update", "--init", "--depth", "1", "--", SUB)       # as every install has it
    before = sorted(p.relative_to(clone).as_posix() for p in (clone / ".git" / "modules").rglob("*"))
    commands: list[list[str]] = []
    said: list[str] = []
    submodules.update_submodules(GIT, clone, [SUB], lambda argv, cwd: commands.append(argv), said.append)
    assert said == [] and len(commands) == 1
    assert commands[0][1:] == ["-C", str(clone), "submodule", "update", "--init", "--depth", "1", "--", SUB]
    assert sorted(p.relative_to(clone).as_posix() for p in (clone / ".git" / "modules").rglob("*")) == before
    # its data alone, its work tree gone (git keeps that data): git's own command again
    shutil.rmtree(clone / SUB)
    (clone / SUB).mkdir()
    assert submodules.clone_pinned_line(GIT, clone, SUB) is None


def test_a_dry_run_clones_nothing(tmp_path: Path, git: Git) -> None:
    fork = Fork(tmp_path, git)
    clone, _pinned = _hub(tmp_path, git, fork, "spellcast3d")
    commands: list[list[str]] = []
    submodules.update_submodules(GIT, clone, [SUB], lambda argv, cwd: commands.append(argv), print,
                                 ("core.autocrlf=false",), dry_run=True)
    assert [c[1:4] for c in commands] == [["-c", "core.autocrlf=false", "-C"]]
    assert not (clone / SUB / ".git").exists() and not (clone / ".git" / "modules").exists()


# ---- TriFlow's nested submodules: no branch named, so the pinned commit itself --------------------------------

def test_a_nested_triflow_checkout_takes_its_pinned_commit_only_byte_identical(
        tmp_path: Path, git: Git, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fork = Fork(tmp_path, git)
    triflow, pinned = _hub(tmp_path, git, fork, None, name="triflow")
    # A user whose Git says autocrlf=true: the checkout must still write the files as committed.
    git(tmp_path, "config", "--global", "core.autocrlf", "true")
    monkeypatch.setattr(submodules, "TRIFLOW_NESTED", (("", (SUB,)),))
    monkeypatch.setattr(submodules, "TRIFLOW_LANDMARKS", {SUB: "tool.py"})
    submodules.init_triflow(GIT, lambda argv, cwd: subprocess.run(argv, cwd=cwd, check=True, capture_output=True),
                            triflow)
    _assert_pinned_line_only(git, triflow, SUB, pinned, fork)
    assert capsys.readouterr().out == (f"{SUB}: cloned from its pinned commit {pinned[:7]} only (depth 1), not from "
                                       f"its remote's default branch\n")
    assert git(triflow / SUB, "config", "--local", "core.autocrlf") == "false"
    assert submodules.byte_identity_problems(GIT, triflow / SUB) == []


# ---- a release build -------------------------------------------------------------------------------------------

@functools.cache
def _prepare_release() -> Any:
    sys.path.insert(0, str(paths.ROOT))
    try:
        import prepare_release
    finally:
        sys.path.remove(str(paths.ROOT))
    return prepare_release


def test_a_release_build_stages_each_tool_from_its_branch_only(tmp_path: Path, git: Git,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    pr = _prepare_release()
    fork = Fork(tmp_path, git)
    _clone, pinned = _hub(tmp_path, git, fork, "spellcast3d")
    hub = tmp_path / "hub"                                      # the developer's repository a release is cloned from
    git(hub, "remote", "add", "origin", "https://example.invalid/hub.git")
    monkeypatch.setattr(pr, "ROOT", hub)
    monkeypatch.setattr(pr, "git_exe", lambda: GIT)
    monkeypatch.setattr(pr, "on_remote_branch", lambda repo: (True, ""))
    staging = tmp_path / "staging"
    pr.stage_committed(staging, allow_unpushed=False, system="linux")
    _assert_pinned_line_only(git, staging, SUB, pinned, fork)
    assert git(staging / SUB, "config", "--local", "core.autocrlf") == "false"      # (a Linux release's)


# ---- an update: tools/update.bat and update.sh -----------------------------------------------------------------

def test_the_update_scripts_step_clones_only_the_new_tool(tmp_path: Path, git: Git,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    fork = Fork(tmp_path, git)
    clone, pinned = _hub(tmp_path, git, fork, "spellcast3d")
    # as a release copy: its sparse checkout leaves .gitmodules out of the folder (git reads the index's copy)
    git(clone, "sparse-checkout", "set", "--no-cone", "/*", "!/.gitmodules")
    assert not (clone / ".gitmodules").exists()
    monkeypatch.setattr(paths, "ROOT", clone)
    monkeypatch.setattr(main, "git_exe", lambda: GIT)
    monkeypatch.setattr(paths, "log_file", lambda name: tmp_path / "logs" / f"{name}.log")
    assert main._clone_new_submodules() == main.EXIT_OK
    assert "cloned from its branch spellcast3d only" in (tmp_path / "logs" / "install.log").read_text("utf-8")
    git(clone, "submodule", "update", "--init", "--depth", "1")  # the scripts' own step after it
    _assert_pinned_line_only(git, clone, SUB, pinned, fork)
    assert main._clone_new_submodules() == main.EXIT_OK         # cloned already: nothing to do
    assert (tmp_path / "logs" / "install.log").read_text("utf-8").count("cloned from") == 1


def test_the_update_scripts_step_writes_triflow_as_committed(tmp_path: Path, git: Git,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """TriFlow new in an update, under a user's Git that says autocrlf=true: its files stay as committed."""
    fork = Fork(tmp_path, git)
    clone, pinned = _hub(tmp_path, git, fork, "spellcast3d", sub="code/triflow")
    git(tmp_path, "config", "--global", "core.autocrlf", "true")
    monkeypatch.setattr(paths, "ROOT", clone)
    monkeypatch.setattr(paths, "TRIFLOW_DIR", clone / "code" / "triflow")
    monkeypatch.setattr(main, "git_exe", lambda: GIT)
    monkeypatch.setattr(paths, "log_file", lambda name: tmp_path / f"{name}.log")
    main._clone_new_submodules()
    git(clone, "-c", "core.autocrlf=false", "submodule", "update", "--init", "--depth", "1", "--", "code/triflow")
    _assert_pinned_line_only(git, clone, "code/triflow", pinned, fork)
    assert submodules.byte_identity_problems(GIT, clone / "code" / "triflow") == []
