"""spellcast/ram.py: the PC's RAM as the hub and every launcher count it - on Linux no more than a container's own."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from spellcast import ram
from spellcast.adapters import omnitexture

GIB = 2 ** 30
HOST = "MemTotal:       67108864 kB\nMemFree:         1048576 kB\nMemAvailable:   41943040 kB\nCached: 9 kB\n"


def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int | None = None, limit: str = "",
            used: int | None = None, cache: int = 0, shared: int = 0) -> None:
    """A Linux machine of 64 GiB with 40 GiB available - and, with `version`, inside a container whose cgroup of
    that version says `limit`, uses `used` bytes (None: unreadable) and holds `cache` bytes of them as file cache,
    `shared` of those as tmpfs files and shared memory."""
    tmp_path.mkdir(exist_ok=True)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(HOST)
    monkeypatch.setattr(ram, "MEMINFO", meminfo)
    groups = tuple((tmp_path / f"v{v}" / "limit", tmp_path / f"v{v}" / "usage", tmp_path / f"v{v}" / "stat")
                   for v in (2, 1))
    monkeypatch.setattr(ram, "CGROUPS", groups)
    if version is None:
        return
    limit_file, usage_file, stat_file = groups[0 if version == 2 else 1]
    limit_file.parent.mkdir()
    limit_file.write_text(limit + "\n")
    if used is not None:
        usage_file.write_text(f"{used}\n")
        names = ("file", "shmem") if version == 2 else ("total_cache", "total_shmem")
        stat_file.write_text(f"anon 5\n{names[0]} {cache}\n{names[1]} {shared}\nslab 7\n")


def test_a_pc_has_what_its_meminfo_says(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    machine(tmp_path, monkeypatch)
    assert ram.linux() == (64 * GIB, 40 * GIB)


@pytest.mark.parametrize("version", [2, 1])
def test_a_container_has_no_more_than_its_cgroup_leaves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        version: int) -> None:
    """The host's /proc/meminfo shows through a container, so a tool that went by it took RAM the container did not
    have. Its limit is the total; free is the limit less what the cgroup holds besides its file cache, which the
    kernel gives back on demand."""
    machine(tmp_path, monkeypatch, version, limit=str(16 * GIB), used=10 * GIB, cache=3 * GIB)
    assert ram.linux() == (16 * GIB, 9 * GIB)


@pytest.mark.parametrize("version", [2, 1])
def test_shared_memory_in_the_file_cache_is_not_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     version: int) -> None:
    """A cgroup counts tmpfs files and shared memory with its file cache, and the kernel does not give those back."""
    machine(tmp_path, monkeypatch, version, limit=str(16 * GIB), used=10 * GIB, cache=3 * GIB, shared=2 * GIB)
    assert ram.linux() == (16 * GIB, 7 * GIB)


def test_a_cgroup_without_a_limit_of_its_own_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    machine(tmp_path, monkeypatch, 2, limit="max", used=10 * GIB)
    assert ram.linux() == (64 * GIB, 40 * GIB)
    machine(tmp_path / "one", monkeypatch, 1, limit="9223372036854771712", used=10 * GIB)       # version 1's "none"
    assert ram.linux() == (64 * GIB, 40 * GIB)


def test_a_limit_whose_use_cannot_be_read_still_bounds_what_is_free(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    machine(tmp_path, monkeypatch, 2, limit=str(16 * GIB))
    assert ram.linux() == (16 * GIB, 16 * GIB)


def test_the_host_never_looks_freer_than_it_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    machine(tmp_path, monkeypatch, 2, limit=str(48 * GIB), used=2 * GIB)
    assert ram.linux() == (48 * GIB, 40 * GIB)


def test_megabytes_and_an_unreadable_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    machine(tmp_path, monkeypatch, 2, limit=str(16 * GIB), used=10 * GIB, cache=3 * GIB)
    monkeypatch.setattr(ram, "os", SimpleNamespace(name="posix"))      # (the module's own view of the system)
    assert (ram.total_mb(), ram.free_mb()) == (16 * 1024, 9 * 1024)
    monkeypatch.setattr(ram, "MEMINFO", tmp_path / "missing")
    assert ram.total_and_free() is None and ram.free_mb() is None and ram.total_mb() is None


def test_a_fixed_page_file_never_grows_and_one_windows_manages_grows_as_its_drive_allows() -> None:
    """What the page files can still grow by, added to what Windows can commit now: none for a size fixed by hand (a
    tester's 6,000 MB), up to the maximum set for a range, and for one Windows manages up to three times the RAM, an
    eighth of its drive and its drive's free room (less what is kept free)."""
    def disk(size: int, free: int, drive: int):
        return lambda path: (size, free, drive)

    ram_mb = 32_694
    assert ram.page_file_growth_mb(["C:\\pagefile.sys 6000 6000"], ram_mb, disk(6_000, 100_000, 500_000)) == 0
    assert ram.page_file_growth_mb(["D:\\pagefile.sys 4096 16384"], ram_mb, disk(4_096, 100_000, 500_000)) == 12_288
    assert ram.page_file_growth_mb(["D:\\pagefile.sys 4096 16384"], ram_mb, disk(4_096, 5_000, 500_000)) == \
        5_000 - ram.DRIVE_KEPT_MB, "no further than the drive has room"
    assert ram.page_file_growth_mb(["E:\\pagefile.sys 0 0"], ram_mb, disk(26_624, 260_000, 953_751)) == \
        3 * ram_mb - 26_624
    assert ram.page_file_growth_mb(["?:\\pagefile.sys"], ram_mb, disk(2_048, 260_000, 240_000)) == \
        240_000 // 8 - 2_048, "managed on every drive: no more than an eighth of the drive"
    assert ram.page_file_growth_mb([], ram_mb, disk(0, 0, 0)) == 0, "no page file"


def test_what_windows_can_still_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Linux has no commit limit to plan for; under Windows the limit's room plus the page files' growth, and no
    more than a test's per-process limit leaves (SPELLCAST_COMMIT_LIMIT_MB, as a job object holds a process to)."""
    monkeypatch.setattr(ram, "os", SimpleNamespace(name="posix", environ={}))
    assert ram.commit_free_mb() is None and ram.committed_mb() is None


@pytest.mark.skipif(ram.os.name != "nt", reason="Windows' commit")
def test_this_pcs_commit_can_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    own, free = ram.committed_mb(), ram.commit_free_mb()
    assert own is not None and own > 0 and free is not None and free > 0
    monkeypatch.setenv(ram.COMMIT_LIMIT_ENV, str(own + 500))
    assert 0 <= ram.commit_free_mb() <= 500 + 50


def test_omni_texture_reads_the_same_ram() -> None:
    assert omnitexture.free_ram_mb is ram.free_mb
