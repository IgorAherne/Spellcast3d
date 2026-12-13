"""A bake whose shape comes from the model's detail surface (launchers/detailfile.py) and whose paint comes from
the high poly: spellbake.bake(..., detail=...), highpoly.load_detail, rays.paint_hits and the crew's size.

* the detail's shape reaches the normal map and the high poly's paint the colour maps, from the same spot;
* a detail that is the high poly's own surface bakes what the high poly alone does;
* a sample whose paint is not within the ray distance is a miss, filled like one;
* a detail that is missing or unreadable leaves the high poly the shape, with a warning, the files those of a bake
  given none;
* worker processes bake the same files with a detail as the bake's own process;
* the crew's size follows the triangles of the scenes each worker builds.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("instant_meshes_brush.uv", reason="the fixtures' low OBJs are written by instant_meshes_brush.uv")

import detailfile  # noqa: E402
from bakecheck import fixtures as fx  # noqa: E402
from spellbake import bake as bakemod  # noqa: E402
from spellbake import glb, highpoly, rays  # noqa: E402
from spellbake.bake import bake  # noqa: E402
from spellbake.settings import BakeSettings  # noqa: E402
from test_pipeline import plain, plane_part, read_png, solid, texel_mask, write_low_plane  # noqa: E402

TILT = 0.1          # the detail plane's slope along x: z = TILT (x - 0.5)
RED, BLUE = (200, 30, 30), (30, 30, 200)


@pytest.fixture(scope="module")
def root(request: pytest.FixtureRequest) -> Path:
    return fx.cache_root(request.config)


def _grid(x0: float, x1: float, n: int, z: Any) -> tuple[np.ndarray, np.ndarray]:
    """A grid of n x n quads over [x0, x1] x [-0.1, 1.1] at height z(x), wound to face +z."""
    xs, ys = np.meshgrid(np.linspace(x0, x1, n + 1), np.linspace(-0.1, 1.1, n + 1))
    positions = np.stack([xs.ravel(), ys.ravel(), z(xs.ravel())], 1)
    index = np.arange(xs.size).reshape(n + 1, n + 1)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
    return positions, np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def _plane_inputs(folder: Path, paint_to: float = 1.1) -> tuple[Path, Path, Path]:
    """A flat high poly at z = 0 over x in [-0.1, paint_to], red left of x = 0.5 and blue right of it; a tilted
    detail plane (TILT) over the whole of x in [-0.1, 1.1]; the low plane at z = 0 -> (high, detail, low)."""
    folder.mkdir(parents=True, exist_ok=True)
    high, detail, low = folder / "high.glb", folder / "high.detail.npz", folder / "low.obj"
    materials = [glb.Material("red", base_color=glb.Texture(solid(RED))),
                 glb.Material("blue", base_color=glb.Texture(solid(BLUE)))]
    uv_of = lambda p: (p[:, :2] + 0.1) / 1.2  # noqa: E731
    parts = [plane_part(-0.1, min(0.5, paint_to), uv_of, 0)]
    if paint_to > 0.5:
        parts.append(plane_part(0.5, paint_to, uv_of, 1))
    glb.write_glb(high, parts, materials)
    detailfile.write(detail, *_grid(-0.1, 1.1, 32, lambda x: TILT * (x - 0.5)))
    write_low_plane(low)
    return high, detail, low


def _maps(result: Any) -> dict[str, np.ndarray]:
    return {m.id: read_png(result.folder / m.file) for m in result.maps}


def _same_files(a: Any, b: Any) -> None:
    assert [entry.id for entry in a.maps] == [entry.id for entry in b.maps]
    for entry in a.maps:
        assert (a.folder / entry.file).read_bytes() == (b.folder / entry.file).read_bytes(), entry.id
    assert (a.folder / a.glb).read_bytes() == (b.folder / b.glb).read_bytes()


def test_the_shape_comes_from_the_detail_and_the_paint_from_the_high_poly(tmp_path: Path) -> None:
    """The flat high poly alone bakes a flat normal map; with the tilted detail the normal map leans as the detail
    does, everywhere, while the colours stay the high poly's, split where its two materials meet."""
    high, detail, low = _plane_inputs(tmp_path / "in")
    flat = bake(high, low, tmp_path / "flat", plain(height=True), threads=2)
    tilted = bake(high, low, tmp_path / "tilted", plain(height=True), detail=detail, threads=2)
    left, right = texel_mask(512, 0.1, 0.45), texel_mask(512, 0.55, 0.9)
    both = left | right

    normal = _maps(tilted)["normal"][both].astype(float) / 127.5 - 1.0
    lean = np.array([-TILT, 0.0, 1.0]) / np.hypot(TILT, 1.0)        # the tilted plane's normal, in the low's frame
    assert np.abs(normal - lean).max() < 0.02
    assert np.abs(_maps(flat)["normal"][both].astype(int) - [128, 128, 255]).max() <= 1

    colour = _maps(tilted)["basecolor"]
    assert np.abs(colour[left].astype(int) - RED).max() <= 1 and np.abs(colour[right].astype(int) - BLUE).max() <= 1
    assert (colour[both] == _maps(flat)["basecolor"][both]).all()
    # the height is the detail's: from below the low plane on the left to above it on the right
    low_side, high_side = tilted.stats["height_range"]
    assert low_side == pytest.approx(-TILT * 0.45, abs=0.01) and high_side == pytest.approx(TILT * 0.45, abs=0.01)
    assert tilted.stats["detail_triangles"] == 2 * 32 * 32 and flat.stats["detail_triangles"] is None
    assert tilted.stats["miss_fraction"] == 0 and not tilted.stats["warnings"]


def _welded(positions: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One point where a mesh has several at the same place (a UV seam's), as a detail surface has."""
    unique, inverse = np.unique(np.round(positions, 9), axis=0, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    return unique, faces[keep]


def test_a_detail_that_is_the_high_polys_own_surface_bakes_what_the_high_poly_does(root: Path, tmp_path: Path) -> None:
    """The displaced sphere's high poly, welded, as its own detail: the paint is found on the very spot the detail's
    hit is (the colours within a level), and its area-weighted normals give the normal map the high poly's
    analytic ones do."""
    case = fx.sphere_case(root)
    high = highpoly.load(case.high)
    detail = tmp_path / "sphere.detail.npz"
    detailfile.write(detail, *_welded(high.positions, high.faces))
    settings = BakeSettings(texture_size=512, quality=2, ao=False, export_obj=False, export_fbx=False)
    alone = bake(case.high, case.low, tmp_path / "alone", settings, threads=4)
    shaped = bake(case.high, case.low, tmp_path / "shaped", settings, detail=detail, threads=4)
    a, b = _maps(alone), _maps(shaped)
    covered = a["normal"].any(-1)
    for key in ("basecolor", "orm"):
        assert np.abs(a[key].astype(int) - b[key].astype(int))[covered].max() <= 1, key
    na, nb = (m["normal"][covered].astype(float) / 127.5 - 1.0 for m in (a, b))
    cosine = (na * nb).sum(-1) / np.linalg.norm(na, axis=-1) / np.linalg.norm(nb, axis=-1)
    degrees = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    assert np.percentile(degrees, 50) < 0.5 and np.percentile(degrees, 99) < 2.0
    assert shaped.stats["miss_fraction"] == alone.stats["miss_fraction"] == 0


def test_a_sample_whose_paint_is_not_within_reach_is_a_miss(tmp_path: Path) -> None:
    """Paint over the left half only: the detail's right half finds none near it, so those samples miss (said in the
    warnings) and the push-pull fill gives them the colours around them; the bake does not fail."""
    high, detail, low = _plane_inputs(tmp_path / "in", paint_to=0.45)
    result = bake(high, low, tmp_path / "out", plain(), detail=detail, threads=2)
    assert 0.45 < result.stats["miss_fraction"] < 0.6
    assert any("found no high-poly surface" in warning for warning in result.stats["warnings"])
    colour = _maps(result)["basecolor"]
    assert np.abs(colour[texel_mask(512, 0.55, 0.9)].astype(int) - RED).max() <= 1


def test_a_detail_point_where_the_surface_folds_takes_its_triangles_normal() -> None:
    """A point shared with a flap folded onto the surface sums triangles facing both ways: its smooth normal turns far
    from its triangles' own and would print a speck; there the triangle's normal is taken, elsewhere the smooth one."""
    tilted = np.array([np.sin(np.radians(30)), 0.0, np.cos(np.radians(30))])
    shape = highpoly.Shape(positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                           normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                           faces=np.array([[0, 1, 2]]), double_sided=None)
    corner = np.zeros(1, dtype=np.int64), np.zeros(1), np.zeros(1), np.zeros(1, dtype=bool)   # at point 0
    shape.normals[0] = tilted
    assert shape.at(*corner).smooth_normal[0] == pytest.approx(tilted)
    shape.normals[0] = (-0.2, 0.0, -0.98)                                                       # a fold's
    assert shape.at(*corner).smooth_normal[0] == pytest.approx([0.0, 0.0, 1.0])


def test_paint_is_looked_for_along_the_ray_then_along_the_details_normal() -> None:
    """At a point just above a flat painted model, a ray line that runs along it (it grazes the model) finds nothing
    and the detail's normal finds it below; a point farther than the reach finds nothing either way."""
    positions, faces = _grid(-0.1, 1.1, 4, lambda x: np.zeros_like(x))
    with rays.Scene(positions, faces) as paint:
        at = np.array([[0.3, 0.4, 0.002], [0.6, 0.5, -0.003], [0.5, 0.5, 0.2]])
        along = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])         # the second runs along it
        normal = np.tile([0.0, 0.0, 1.0], (3, 1))
        hits = rays.paint_hits(paint, at, along, normal, 0.01)
    assert hits.hit.tolist() == [True, True, False]
    assert hits.t[:2] == pytest.approx([-0.002, 0.003], abs=1e-6)


@pytest.mark.parametrize("damage", ["missing", "not a detail", "cut short"])
def test_a_detail_that_cannot_be_read_leaves_the_high_poly_the_shape(tmp_path: Path, damage: str) -> None:
    high, detail, low = _plane_inputs(tmp_path / "in")
    if damage == "missing":
        detail.unlink()
    elif damage == "not a detail":
        detail.write_bytes(b"this is no detail surface")
    else:
        detail.write_bytes(detail.read_bytes()[:400])
    given = bake(high, low, tmp_path / "given", plain(), detail=detail, threads=2)
    none = bake(high, low, tmp_path / "none", plain(), threads=2)
    _same_files(given, none)
    [warning] = given.stats["warnings"]
    assert warning.startswith(f"The detail surface {detail.name} ")
    assert warning.endswith("The bake took the model's shape from high.glb instead, which has less detail.")
    assert ("is missing" in warning) == (damage == "missing")
    assert given.stats["detail_triangles"] is None and not none.stats["warnings"]


def test_worker_processes_bake_the_same_files_with_a_detail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    high, detail, low = _plane_inputs(tmp_path / "in")
    settings = plain(quality=2, ao=True)
    monkeypatch.setattr(bakemod, "CREW_SIZE", 0)
    own = bake(high, low, tmp_path / "own", settings, detail=detail, threads=4)
    monkeypatch.setattr(bakemod, "CREW_SIZE", 2)
    crew = bake(high, low, tmp_path / "crew", settings, detail=detail, threads=4)
    _same_files(own, crew)
    assert {k: v for k, v in own.stats.items() if k != "seconds"} == {k: v for k, v in crew.stats.items() if k != "seconds"}


def test_the_crew_is_as_large_as_ram_allows_for_the_scenes_a_worker_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each worker builds the ray scenes for itself: a 4 M-triangle detail with its 300,000-triangle painted model
    costs it about three times what the painted model alone does, and the crew shrinks to fit the free RAM less what
    the bake comes to hold besides: the maps in shared memory (720 MB at 4096 px), not yet in use when the crew is
    sized, and the three maps' fills, side by side in three workers (1280 MB each)."""
    settings = BakeSettings(texture_size=4096, quality=2)
    alone, detailed = bakemod.worker_ram_mb(300_000), bakemod.worker_ram_mb(4_300_000)
    assert 280 <= alone <= 320 and 2.5 * alone <= detailed <= 3.2 * alone
    held = bakemod.held_mb(SimpleNamespace(resolution=4096, layout=bakemod._Layout(emissive=False, height=False)))
    assert held == 720 + 3 * 1280
    monkeypatch.setattr(bakemod.crew, "free_ram_mb", lambda: 16_000)
    assert bakemod._crew_size(settings, 32, 300_000, held) == 16
    assert bakemod._crew_size(settings, 32, 4_300_000, held) == (16_000 - bakemod.CREW_LEAVES_MB - held) // detailed
    monkeypatch.setattr(bakemod.crew, "free_ram_mb", lambda: bakemod.CREW_LEAVES_MB + held + 2 * detailed)
    assert bakemod._crew_size(settings, 32, 4_300_000, held) == 2
    assert bakemod._crew_size(settings, 32, 4_300_000, held + 1) == 0       # one worker is no crew
