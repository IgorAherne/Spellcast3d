"""Omni-Texture's detail pass: the pictures Qwen-Image painted, made larger by a network before they lie on the model.

Qwen-Image paints a prop's views in sheets of up to 2048 px, a view some 900 px tall in them: less than a 4096 px
texture can hold. A prop asks for more with its setting omnitexture.settings.detail (projects.OMNITEXTURE_DETAILS):
"original" leaves it as painted; the other kinds name a network here (NETWORKS). The pass runs once for a job, after
its last prop is painted (QwenAdapter.run_after), so Qwen-Image is loaded once and a network once, whatever the
number of props:

0. While the job still paints, the pass's program is started and reads its code from the disk (`ahead`): on a PC
   whose file cache Qwen-Image's models have filled that takes a quarter of a minute, which the pass then need not
   wait for. Nothing of it is on the graphics card yet.
1. Qwen-Image leaves the graphics card (AfterContext.lend_card): the network has the card to itself, and the PC's
   memory.
2. launchers/detail_worker.py (Pixal3D's venv: PyTorch) loads a kind's network and makes every picture of every
   prop of that kind twice as large - each as it went onto the model (omnitexture.went_on), kept beside it as
   <kind>.png and held to it, so colours and outlines stay where they were.
3. Behind the card, on the CPU, each prop's result is composed again from those (omnitexture.enlarged): one more
   step after the result as painted, which Ctrl+Z shows again. The worker that does it takes the plan the job's
   worker kept for it (omnitexture.PLAN), so no camera is looked through twice.

A prop the pass cannot improve keeps its result as painted, and the artist is told why (a warning of the job's).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .. import paths, projects
from ..install import models
from . import omnitexture
from .base import RESTING, WAITING, WORKING, AfterContext, BatchItem, StageError

log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Network:
    """A kind of detail: what its network needs on disk (in paths.MODELS_DETAIL), what the artist reads while a
    prop's pictures are on the card (the job's step in the page's status line, the prop's own words), and the share
    of the prop's progress bar the pass takes (its time beside the painting's, on a 4096 prop)."""
    files: tuple[str, ...]
    doing: str
    share: float


def _in_detail(names: Any) -> tuple[str, ...]:
    """The install's names of files in models/qwen-image/detail (install/models.py), relative to that folder."""
    detail = paths.MODELS_DETAIL.relative_to(paths.MODELS_QWEN).as_posix() + "/"
    return tuple(name.removeprefix(detail) for name in names)


# The kinds with a network, in the order a job takes them (each is loaded once).
NETWORKS: dict[str, Network] = {
    "upscaled": Network(files=_in_detail([f"detail/{models.DETAIL_UPSCALER}"]), doing="Upscaling the painted views",
                        share=0.2),
    "detailed": Network(files=_in_detail([*models.SEEDVR2_FILES, *models.SEEDVR2_WHEELS,
                                          f"{models.SEEDVR2_CODE}/{models.SEEDVR2_CODE_LANDMARK}"]),
                        doing="Drawing the painted views in detail", share=0.4),
}
LENT = "making Omni-Texture's painted views larger"     # what the card is busy with (ProcessManager.lend_card)
COMPOSING = "Putting the larger views onto the model…"
WAITS = "Waiting for its painted views to be made larger…"
ENLARGE_SHARE = 0.5             # of a prop's bar: its pictures on the card; the rest, its result composed again
KEPT = "This prop keeps its texture as Qwen-Image painted it."
NOT_HERE = ("Its painted views were not made larger: the network for that is not on this PC yet. Spellcast3D "
            "downloads it at its next start. " + KEPT)
# Results composed again at the same time, when the PC has the RAM for the workers (each a worker's planning peak).
COMPOSE_MOST = 2
# With less RAM free than this nothing is started ahead of the pass: the painting has the PC's memory first.
AHEAD_RAM_MB = 4000


wanted = omnitexture.detail_asked


def available(kind: str) -> bool:
    """Whether `kind`'s network can run here: its files are in the models folder, and Pixal3D's venv - the one
    with PyTorch - is installed."""
    network = NETWORKS.get(kind)
    return (network is not None and paths.venv_python(paths.PIXAL3D).is_file()
            and all((paths.MODELS_DETAIL / name).is_file() for name in network.files))


def kinds() -> list[dict[str, Any]]:
    """Every kind a prop may ask for and whether it can run here, for the page (GET /api/status)."""
    return [{"kind": kind, "ready": kind == projects.OMNITEXTURE_DETAILS[0] or available(kind)}
            for kind in projects.OMNITEXTURE_DETAILS]


def afterwards(items: list[BatchItem]) -> list[BatchItem]:
    """Of the props a job painted, those whose painted views are to be made larger (ToolAdapter.afterwards). A
    plan kept for a prop that is none of them goes."""
    taken = [item for item in items
             if wanted(item.params) and not item.params.get("retouch")
             and not projects.omnitexture_own(item.prop) and projects.omnitexture_fresh(item.prop)]
    for item in items:
        if item not in taken:
            with contextlib.suppress(OSError):
                _plan_of(item).unlink(missing_ok=True)
    return taken


def _plan_of(item: BatchItem) -> Path:
    """Where the job's worker kept its plan for the prop's pass (if it did): gone once used, or never to be."""
    return omnitexture.kept_plan(item.prop_dir, str((item.prop.get("omnitexture") or {}).get("glb")))


class DetailWorker(omnitexture.Worker):
    """detail_worker.py in Pixal3D's venv, one command at a time (blocking: call it in a thread)."""
    venv = paths.PIXAL3D
    script = "detail_worker.py"
    does = "makes the painted views larger"
    uses_gpu = True


class _Ahead:
    """The pass's program, started while its job still paints and told to read its kinds' code (its "prepare").
    `take` hands it to the pass; `over` - the job's end - stops it when no pass took it."""

    def __init__(self, kinds: list[str]) -> None:
        self._worker: DetailWorker | None = None
        self._taken = False
        self._starting = threading.Thread(target=self._start, args=(kinds,), name="detail-ahead", daemon=True)
        self._starting.start()

    def _start(self, kinds: list[str]) -> None:
        worker: DetailWorker | None = None
        try:
            worker = DetailWorker()
            for kind in kinds:
                worker.call({"cmd": "prepare", "kind": kind, "models": str(paths.MODELS_DETAIL)})
            self._worker = worker
        except Exception as exc:        # the pass starts one of its own
            log.info("Omni-Texture: the detail pass's program was not started ahead (%s)", exc)
            if worker is not None:
                worker.stop()

    def take(self) -> DetailWorker | None:
        """The program, once it has read its code (blocking), or None when it did not start or has ended."""
        self._taken = True
        self._starting.join()
        worker, self._worker = self._worker, None
        return worker if worker is not None and worker.alive() else None

    def over(self) -> None:
        global _ahead
        if _ahead is self:
            _ahead = None
        if not self._taken:
            threading.Thread(target=self._stop, name="detail-ahead-over", daemon=True).start()

    def _stop(self) -> None:
        worker = self.take()
        if worker is not None:
            worker.stop()


_ahead: _Ahead | None = None        # what the job that paints now started for its pass


def share(item: BatchItem) -> float:
    """ToolAdapter.after_share: the pass's share of the prop's bar, when its kind can run here (a masked repaint has
    no pass)."""
    kind = wanted(item.params)
    return NETWORKS[kind].share if kind in NETWORKS and not item.params.get("retouch") and available(kind) else 0.0


def ahead(items: list[BatchItem]) -> Callable[[], None] | None:
    """ToolAdapter.ahead for a job that paints `items`: the module doc's step 0, when any of them asks for a kind
    that can run here and the PC has the RAM to spare."""
    global _ahead
    kinds = [kind for kind in NETWORKS if available(kind)
             and any(wanted(item.params) == kind and not item.params.get("retouch") for item in items)]
    free = omnitexture.free_ram_mb()
    if not kinds or (free is not None and free < AHEAD_RAM_MB):
        return None
    started = _ahead = _Ahead(kinds)
    return started.over


def _pictures(item: BatchItem) -> list[Path]:
    """The pictures of the prop's result that went onto its model, each to be made larger."""
    block = item.prop.get("omnitexture") or {}
    root, _repaints = omnitexture.parts_of(block, block.get("glb"))
    folders = omnitexture.painted_folders(item.prop_dir, block, omnitexture.views_of(block, root))
    return [omnitexture.went_on(folder) for folder in folders]


def _compose_room(items: list[BatchItem]) -> int:
    """How many results may be composed again at once: as many workers as the free RAM holds, COMPOSE_MOST at
    most (asked once Qwen-Image has left)."""
    free = omnitexture.free_ram_mb()
    if free is None:
        return 1
    need = max(omnitexture.ram_needed(omnitexture.SPARE_MIN_RAM_MB, omnitexture.SPARE_HOLDS_MB,
                                      item.prop_dir / str((item.prop.get("mesh") or {}).get("glb")))
               for item in items)
    return max(1, min(COMPOSE_MOST, free // need))


async def run(ctx: AfterContext, items: list[BatchItem]) -> None:
    """The pass (the module doc), for the props `afterwards` named (ToolAdapter.run_after). A prop whose kind's
    network is not on this PC is told so and keeps its painting: the card is not lent for it (every prop asks for
    "detailed" until the artist picks another, whether its network was downloaded or not)."""
    plans = [_plan_of(item) for item in items]
    here = [item for item in items if available(str(wanted(item.params)))]
    for item in items:
        if not any(item is other for other in here):
            ctx.warn(item.prop_id, NOT_HERE)
            await ctx.finish(item.prop_id, None)
    items = here
    if not items:
        for plan in plans:
            with contextlib.suppress(OSError):
                plan.unlink(missing_ok=True)
        return
    total = len(items)
    for item in items:
        ctx.update(item.prop_id, WAITING, 0.0, WAITS)
    composing: list[asyncio.Task[None]] = []
    global _ahead
    started, _ahead = _ahead, None
    worker = await asyncio.to_thread(started.take) if started is not None else None
    async with ctx.lend_card(LENT):
        room = asyncio.Semaphore(_compose_room(items))
        try:
            position = 0
            for kind in NETWORKS:
                loaded = False
                for item in (item for item in items if wanted(item.params) == kind):
                    position += 1
                    if ctx.cancelled():
                        return
                    network = NETWORKS[kind]
                    ctx.set_part({"key": kind, "label": network.doing, "position": position, "of": total},
                                 item.prop_id)
                    began = time.monotonic()
                    try:
                        if worker is None:
                            worker = await asyncio.to_thread(DetailWorker)
                        if not loaded:
                            await asyncio.to_thread(worker.call, {"cmd": "load", "kind": kind,
                                                                  "models": str(paths.MODELS_DETAIL)})
                            loaded = True
                        await _enlarge(ctx, worker, item, kind, network)
                    except StageError as exc:
                        if not ctx.cancelled():
                            ctx.warn(item.prop_id, f"Its painted views were not made larger. {exc} {KEPT}")
                            await ctx.finish(item.prop_id, None)
                        if worker is not None and not worker.alive():       # (one starts for the next prop)
                            worker, loaded = None, False
                        continue
                    ctx.update(item.prop_id, RESTING, ENLARGE_SHARE, COMPOSING)
                    composing.append(asyncio.create_task(_compose(ctx, item, kind, room, began)))
        finally:
            if worker is not None:                  # the card is free while the last results are composed
                await asyncio.to_thread(worker.stop)
            ctx.set_part(None, None)
            if composing:
                await asyncio.gather(*composing, return_exceptions=True)
            for plan in plans:
                with contextlib.suppress(OSError):
                    plan.unlink(missing_ok=True)


async def _enlarge(ctx: AfterContext, worker: DetailWorker, item: BatchItem, kind: str, network: Network) -> None:
    """Every picture of the prop that went onto its model, twice as large, as <kind>.png beside it."""
    pictures = _pictures(item)
    for n, picture in enumerate(pictures):
        if ctx.cancelled():
            raise StageError("Cancelled.")
        count = f" ({n + 1} of {len(pictures)})" if len(pictures) > 1 else ""
        ctx.update(item.prop_id, WORKING, ENLARGE_SHARE * n / len(pictures), f"{network.doing}{count}…")
        made = picture.with_name(f"{kind}.tmp.png")
        try:
            await asyncio.to_thread(worker.call, {"cmd": "enlarge", "picture": str(picture), "out": str(made),
                                                  "depth": str(picture.with_name("1-render.png")),
                                                  "boldness": omnitexture.detail_boldness(item.params)})
            os.replace(made, picture.with_name(f"{kind}.png"))
        finally:
            made.unlink(missing_ok=True)


async def _compose(ctx: AfterContext, item: BatchItem, kind: str, room: asyncio.Semaphore, began: float) -> None:
    """The prop's result composed again from its larger pictures, and saved (ctx.finish)."""
    patch: dict[str, Any] | None = None
    async with room:
        if ctx.cancelled():
            return
        ctx.update(item.prop_id, WORKING, ENLARGE_SHARE, COMPOSING)
        try:
            patch = await asyncio.to_thread(omnitexture.enlarged, item.prop_dir, item.prop, kind, ctx.cancelled)
        except StageError as exc:
            if ctx.cancelled():
                return
            ctx.warn(item.prop_id, f"Its larger painted views could not be put onto the model. {exc} {KEPT}")
        except Exception as exc:
            log.exception("Omni-Texture: the detail pass failed for %s", item.prop_id)
            ctx.warn(item.prop_id, f"Its larger painted views could not be put onto the model "
                                   f"({type(exc).__name__}: {exc}). {KEPT}")
    if patch is not None:
        stats = dict((item.prop.get("omnitexture") or {}).get("stats") or {})
        patch["stats"] = {**stats, "detail_seconds": round(time.monotonic() - began, 1)}
    await ctx.finish(item.prop_id, patch)
