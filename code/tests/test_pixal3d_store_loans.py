"""The staged engine's page-locked loans (code/pixal3d/pixal3d/staged/store.py: PropStore.lend_pinned, give_back), on
the CPU with CUDA's runtime stood in for: a loan larger than the room the PC can spare is refused before anything is
locked, a loan the driver refuses is not unlocked, and every loan given back is unlocked at its own address. The real
locking on a card is spellcast/profiling/p3d_checks/check_store_loans.py's.

Runs in the pixal3d venv with the card hidden (CUDA_VISIBLE_DEVICES=-1); skipped in the hub venv (no torch).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Iterator

import pytest

from spellcast import paths

torch = pytest.importorskip("torch")
if not (paths.PIXAL3D_DIR / "pixal3d" / "staged" / "store.py").is_file():
    pytest.skip("the Pixal3D checkout has no staged engine", allow_module_level=True)

sys.path.insert(0, str(paths.PIXAL3D_DIR))
try:
    from pixal3d.staged import store as store_module  # noqa: E402
finally:
    sys.path.remove(str(paths.PIXAL3D_DIR))

MIB = 1 << 20


class Runtime:
    """cudaHostRegister / cudaHostUnregister as the store calls them, each call kept; `refuse` makes the next
    register fail with that error code."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.refuse = 0

    def cudaHostRegister(self, pointer: int, nbytes: int, flags: int) -> int:
        self.calls.append(("register", pointer, nbytes))
        code, self.refuse = self.refuse, 0
        return code

    def cudaHostUnregister(self, pointer: int) -> int:
        self.calls.append(("unregister", pointer))
        return 0

    def cudaGetErrorString(self, code: int) -> str:
        return f"error {code}"


@pytest.fixture
def card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, Runtime]]:
    """A PropStore that takes itself for a card's, CUDA's runtime replaced by Runtime, 64 MiB of room."""
    runtime = Runtime()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda card=None: type("Stream", (), {
        "synchronize": lambda self: None})())
    monkeypatch.setattr(store_module, "_pending_error", lambda device: None)
    store = store_module.PropStore(tmp_path / "work", "cpu", ram_mib=64, slots=0, slot_mib=1)
    store._cuda = True
    monkeypatch.setattr(store, "pinned_room", lambda: 64 * MIB)
    yield store, runtime
    store.close()


def test_a_loan_larger_than_the_room_is_refused_before_anything_is_locked(card: tuple[Any, Runtime]) -> None:
    store, runtime = card
    with pytest.raises(torch.OutOfMemoryError, match="page-locked RAM"):
        store.lend_pinned(64 * MIB + 1)
    assert runtime.calls == [] and store.stats()["lent_bytes"] == 0
    buffer = store.lend_pinned(64 * MIB)
    assert buffer.numel() == 64 * MIB and store.stats()["lent_bytes"] == 64 * MIB
    store.give_back(buffer)


def test_every_loan_given_back_is_unlocked_at_its_own_address(card: tuple[Any, Runtime]) -> None:
    store, runtime = card
    first, second = store.lend_pinned(3 * MIB), store.lend_pinned(5 * MIB)
    pointers = {first.data_ptr(): 3 * MIB, second.data_ptr(): 5 * MIB}
    assert runtime.calls == [("register", pointer, size) for pointer, size in pointers.items()]
    assert store.stats()["lent_bytes"] == 8 * MIB
    runtime.calls.clear()
    store.give_back(second)
    store.give_back(first)
    assert runtime.calls == [("unregister", second.data_ptr()), ("unregister", first.data_ptr())]
    assert store.stats()["lent_bytes"] == 0


def test_a_loan_the_driver_refuses_is_not_lent_nor_unlocked(card: tuple[Any, Runtime]) -> None:
    store, runtime = card
    runtime.refuse = 2
    with pytest.raises(torch.OutOfMemoryError, match="did not lock"):
        store.lend_pinned(2 * MIB)
    assert [call[0] for call in runtime.calls] == ["register"] and store.stats()["lent_bytes"] == 0
