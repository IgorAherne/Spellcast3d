"""The card's video memory as the driver counts it (spellcast/vram.py): what a process may plan for, what other
programs hold, and which card a tool's CUDA device is. The driver's readers are put aside: no card is needed."""
from __future__ import annotations

import os

import pytest

from spellcast import vram


def _card(monkeypatch: pytest.MonkeyPatch, free: int, used: int, held: dict[int, int] | None) -> list[str]:
    asked: list[str] = []

    def card(which: str | None = None) -> vram.CardMemory:
        asked.append(which or vram.visible_card())
        return vram.CardMemory(free + used, used, free)

    monkeypatch.setattr(vram, "card", card)
    monkeypatch.setattr(vram, "held_mb", lambda pids, which=None: None if held is None
                        else sum(held.get(pid, 0) for pid in pids))
    return asked


def test_a_process_may_plan_for_what_the_card_has_free_and_what_it_holds_less_the_margin(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The room counts the process's own memory back in, so it stays the same while the process fills it."""
    _card(monkeypatch, free=10_000, used=2_288, held={os.getpid(): 300})
    assert vram.room_mb() == 10_000 + 300 - vram.MARGIN_MB and vram.room_mb(margin_mb=0) == 10_300
    _card(monkeypatch, free=6_000, used=6_288, held={os.getpid(): 4_300})
    assert vram.room_mb() == 10_300 - vram.MARGIN_MB, "the same card, the process holding 4 GB more"
    _card(monkeypatch, free=10_000, used=2_288, held=None)
    assert vram.room_mb() is None, "what the process holds cannot be told: no room is made up"
    monkeypatch.setattr(vram, "card", lambda which=None: None)
    assert vram.room_mb() is None


def test_an_own_figure_beyond_what_the_card_uses_does_not_inflate_the_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows' per-process counter read 67,270 MiB for one process on a card where NVML counted 796 MiB used: what a
    process holds is never more than the card's whole use, so its room is never more than the card's size."""
    _card(monkeypatch, free=11_491, used=796, held={os.getpid(): 67_270})
    assert vram.room_mb(margin_mb=0) == 11_491 + 796 == 12_287


def test_other_programs_hold_what_the_card_uses_beyond_ours(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _card(monkeypatch, free=7_000, used=5_288, held={11: 2_000, 12: 300, 99: 9_999})
    assert vram.others_mb([11, 12], "GPU-1") == (5_288 - 2_300, 12_288) and asked == ["GPU-1"]
    _card(monkeypatch, free=7_000, used=5_288, held=None)
    assert vram.others_mb([11], "0") is None


def test_on_linux_a_process_nvml_does_not_list_cannot_be_told(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside a container NVML lists the host's numbers: none of ours found is no answer, not nothing held."""
    monkeypatch.setattr(vram.os, "name", "posix")
    monkeypatch.setattr(vram, "_nvml_processes", lambda which: {500: 4_000, 501: 100})
    assert vram.held_mb([500, 7], "0") == 4_000
    assert vram.held_mb([7], "0") is None
    monkeypatch.setattr(vram, "_nvml_processes", lambda which: None)
    assert vram.held_mb([500], "0") is None


def test_on_windows_the_gpu_counters_count_every_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vram.os, "name", "nt")
    monkeypatch.setattr(vram, "_windows_dedicated", lambda: {500: 4_000, 501: 100})
    assert vram.held_mb([500, 7]) == 4_000 and vram.held_mb([7]) == 0, "a process without video memory holds none"
    monkeypatch.setattr(vram, "_windows_dedicated", lambda: None)
    assert vram.held_mb([500]) is None


@pytest.mark.parametrize("visible, card", [("", "0"), ("GPU-5b2e,1", "GPU-5b2e"), ("1", "1"), (" 2 , 0", "2")])
def test_a_tools_cuda_device_is_the_first_card_it_is_shown(monkeypatch: pytest.MonkeyPatch, visible: str,
                                                           card: str) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert vram.visible_card() == card


@pytest.mark.skipif(os.name != "nt", reason="Windows' GPU counters")
def test_windows_counters_can_be_read_here() -> None:
    held = vram._windows_dedicated()
    assert held is None or all(isinstance(pid, int) and mib >= 0 for pid, mib in held.items())
