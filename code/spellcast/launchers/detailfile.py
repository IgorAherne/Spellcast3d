"""A model's detail surface on disk: the full-detail triangles a refinement starts from and a bake reads its shape
from, kept beside the prop's GLB (projects.detail_of names the file). Read and written by the launchers of two venvs
- Pixal3D's (the finish writes it, a refinement reads it) and Instant Meshes' (the bake reads it) - so numpy is its
only need, imported when a file is read or written: the module itself imports with the stdlib alone.

The file is a NumPy .npz (zip, deflated) of
    info    int64 [FORMAT, faces, points]
    low     float64 [3]   the box's lowest corner, in the GLB's frame (the frame of the model's own GLB)
    span    float64 [1]   the box's largest side
    q       uint16 [P, 3] each point's place in the box, in 65,535 steps of `span` along every axis
    first   int32 [F]     each triangle's lowest corner, as the step from the previous triangle's
    second  int32 [F]     its next corner (winding kept), less its lowest
    third   int32 [F]     its last corner, less its lowest
The points go in Morton order of their places and the triangles by their corners, so neighbours lie close in both
lists and the steps are small: a 4 M-triangle surface takes about 19 MB (float32 points and int32 corners: 35 MB), is
written in 3-4 s and read in 0.3 s. A point moves by at most half a step: 1/131,070 of the box, under 0.02 of a voxel
of the 1536 grid for a model that fills Pixal3D's cube. The triangles are the same ones, each wound as it was.

    write(path, positions, faces)   the file at `path`, whole or not at all (written beside it, then renamed)
    read(path) -> (positions float32 [P, 3], faces int32 [F, 3])
    face_count(path) -> int         from the file's info alone
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

FORMAT = 1
STEPS = 65535


class DetailError(ValueError):
    """The file is not a detail surface this code can read (another format, or its arrays disagree)."""


def _spread(values: Any) -> Any:
    """The bits of 16-bit values spread to every third bit (a Morton code's one axis)."""
    import numpy as np

    x = values.astype(np.uint64) & np.uint64(0xFFFF)
    for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F),
                        (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        x = (x | (x << np.uint64(shift))) & np.uint64(mask)
    return x


def _arrays(positions: Any, faces: Any) -> dict[str, Any]:
    import numpy as np

    points = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(triangles) and (triangles.min() < 0 or triangles.max() >= len(points)):
        raise DetailError("a triangle names a point the surface does not have")
    if not np.isfinite(points).all():
        raise DetailError("the surface has points that are not finite")
    low = points.min(0) if len(points) else np.zeros(3)
    span = float((points.max(0) - low).max()) if len(points) else 0.0
    scale = STEPS / span if span > 0 else 0.0
    q = np.rint((points - low) * scale).clip(0, STEPS).astype(np.uint16)
    order = np.argsort(_spread(q[:, 0]) | (_spread(q[:, 1]) << np.uint64(1)) | (_spread(q[:, 2]) << np.uint64(2)),
                       kind="stable")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    t = rank[triangles]
    lead = np.argmin(t, axis=1)
    rows = np.arange(len(t))
    t = np.stack((t[rows, lead], t[rows, (lead + 1) % 3], t[rows, (lead + 2) % 3]), axis=1)
    t = t[np.lexsort((t[:, 2], t[:, 1], t[:, 0]))]
    return {"info": np.array([FORMAT, len(t), len(points)], dtype=np.int64), "low": low.astype(np.float64),
            "span": np.array([span], dtype=np.float64), "q": q[order],
            "first": np.diff(t[:, 0], prepend=0).astype(np.int32), "second": (t[:, 1] - t[:, 0]).astype(np.int32),
            "third": (t[:, 2] - t[:, 0]).astype(np.int32)}


def write(path: str | Path, positions: Any, faces: Any) -> None:
    """The surface (`positions` [P, 3], `faces` [F, 3] in the GLB's frame) as the detail file at `path`. Written to a
    file beside it and renamed over it once whole, so a disk that fills up or a crash leaves the old file or none,
    never half of one; the error (OSError) is the caller's."""
    import numpy as np

    path = Path(path)
    arrays = _arrays(positions, faces)
    part = path.with_name(path.name + ".part")
    try:
        with open(part, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(part, path)
    except BaseException:
        try:
            part.unlink()
        except OSError:
            pass
        raise


def _info(data: Any) -> tuple[int, int]:
    if "info" not in data.files:
        raise DetailError("it is not a detail surface")
    info = data["info"]
    if len(info) != 3 or int(info[0]) != FORMAT:
        raise DetailError(f"its format ({int(info[0]) if len(info) else '?'}) is not {FORMAT}")
    return int(info[1]), int(info[2])


def _opened(path: str | Path, wanted: tuple[str, ...]) -> tuple[int, int, dict[str, Any]]:
    """(faces, points, the arrays named `wanted`) of the file at `path`: DetailError where it is not a detail file
    this code wrote or is damaged (a broken zip, a cut or garbled member), OSError where it cannot be opened."""
    import zipfile
    import zlib

    import numpy as np

    path = Path(path)
    with open(path, "rb"):          # (a file that is not there, or not readable: the OSError as it is)
        pass
    try:
        with np.load(path, allow_pickle=False) as data:
            faces, points = _info(data)
            return faces, points, {name: data[name] for name in wanted}
    except DetailError:
        raise
    except (zipfile.BadZipFile, zlib.error, EOFError, ValueError, KeyError, OSError) as exc:
        raise DetailError(f"it is damaged ({type(exc).__name__}: {str(exc)[:120]})") from None


def read(path: str | Path) -> tuple[Any, Any]:
    """The detail file at `path` -> (positions float32 [P, 3], faces int32 [F, 3]); DetailError where it is not one
    this code wrote or is damaged, OSError where it cannot be opened."""
    import numpy as np

    faces, points, data = _opened(path, ("q", "low", "span", "first", "second", "third"))
    q, low, span = data["q"], data["low"], float(data["span"][0])
    first, second, third = data["first"], data["second"], data["third"]
    if q.shape != (points, 3) or not (len(first) == len(second) == len(third) == faces):
        raise DetailError("its arrays disagree with its info")
    step = span / STEPS
    positions = (q.astype(np.float64) * step + low).astype(np.float32)
    lowest = np.cumsum(first, dtype=np.int64)
    triangles = np.stack((lowest, lowest + second, lowest + third), axis=1)
    if faces and (triangles.min() < 0 or triangles.max() >= points):
        raise DetailError("a triangle names a point the file does not have")
    return positions, triangles.astype(np.int32)


def face_count(path: str | Path) -> int:
    """How many triangles the detail file at `path` holds, from its info alone (DetailError, OSError as read)."""
    return _opened(path, ())[0]
