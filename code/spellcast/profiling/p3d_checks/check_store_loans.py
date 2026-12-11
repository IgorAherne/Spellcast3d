"""PropStore's page-locked loans on the card (lend_pinned / give_back), measured by the process's resident RAM: a
loan locks what it is asked for and no more (PyTorch's page-locked cache would lock the next power of two), copies
from it run without waiting, giving it back leaves nothing locked, loans of other sizes and two at once behave the
same, and one larger than the store can spare is refused in words with CUDA left working.

    python check_store_loans.py --repo <fork worktree> [--mib 1536] [--lock DIR]     (GPU, the lock; ~2 x --mib RAM)
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from spellcast.profiling.gpu_lock import gpu_lock  # noqa: E402

MIB = 1 << 20
SLACK = 64 * MIB                # what the process's RAM may drift by between two readings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--mib", type=int, default=1536, help="the first loan's size (not a power of two)")
    parser.add_argument("--lock", default=None, help="the GPU lock's folder (gpu_lock's own by default)")
    args = parser.parse_args()
    sys.path.insert(0, args.repo)
    import psutil
    import torch

    from pixal3d.staged.store import PropStore

    process = psutil.Process()

    def resident() -> int:
        return process.memory_info().rss

    failures = []

    def check(ok: bool, words: str) -> None:
        print(("PASS  " if ok else "FAIL  ") + words, flush=True)
        if not ok:
            failures.append(words)

    lock = {"lock": Path(args.lock), "other_mib": 6000} if args.lock else {}
    with gpu_lock("store-loans", "PropStore page-locked loans", 2, **lock), tempfile.TemporaryDirectory() as work:
        torch.zeros(1, device="cuda").cpu()        # CUDA's own first-use RAM before any reading
        store = PropStore(Path(work), "cuda", ram_mib=64, slots=0)
        warm = store.lend_pinned(16 * MIB)          # the first copy from page-locked RAM sets CUDA up
        warm.to("cuda", non_blocking=True)
        store.give_back(warm)
        del warm
        sizes = (args.mib * MIB + 12_345, args.mib * MIB // 2 + 6_789)
        for size in sizes:
            before = resident()
            buffer = store.lend_pinned(size)
            grown = resident() - before
            check(buffer.numel() == size and buffer.is_pinned(), f"a loan of {size / MIB:.1f} MiB is that many "
                                                                 f"page-locked bytes")
            check(abs(grown - size) <= SLACK, f"it locks {grown / MIB:.0f} MiB of RAM for {size / MIB:.0f} asked")
            buffer[:MIB].fill_(7)
            on_card = buffer[:MIB].to("cuda", non_blocking=True)
            check(int(on_card.sum()) == 7 * MIB, "a copy from it to the card carries its bytes")
            store.give_back(buffer)
            del buffer, on_card
            check(abs(resident() - before) <= SLACK and store.stats()["lent_bytes"] == 0,
                  f"given back, the RAM is as before ({(resident() - before) / MIB:+.0f} MiB)")
        before = resident()
        first, second = store.lend_pinned(sizes[1]), store.lend_pinned(sizes[1] // 2)
        check(abs(resident() - before - sizes[1] - sizes[1] // 2) <= SLACK, "two loans at once lock both")
        store.give_back(second)
        store.give_back(first)
        del first, second
        check(abs(resident() - before) <= SLACK, "both given back, in the other order: the RAM is as before")
        too_much = store.pinned_room() + 256 * MIB      # (the room moves a little between two readings)
        try:
            store.give_back(store.lend_pinned(too_much))
            check(False, "a loan beyond pinned_room is refused")
        except torch.OutOfMemoryError as error:
            check("page-locked RAM" in str(error), f"a loan beyond pinned_room is refused: {error}")
        check(int(torch.ones(8, device="cuda").sum()) == 8, "CUDA works after the refusal")
        store.close()
    print(f"{'FAILED' if failures else 'PASSED'}: {len(failures)} of the checks failed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
