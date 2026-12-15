"""launchers/uv_carry.py: a coarse copy's atlas carried over to the fine mesh it was reduced from.

The meshes are made by hand: a fine grid and a coarse grid over the same square (or the same fold), the coarse one's
atlas laid out as the unwrap would leave it, and the copy's nearest triangles found by brute force, as the geometry
step's BVH finds them.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")                  # uv_carry's: the launchers' pixal3d venv has it, Instant Meshes' not

import uv_carry  # noqa: E402
import uv_islands  # noqa: E402


def grid(side: int, size: float = 1.0, z=None):
    """(positions, triangles) of a side x side grid over [0, size]^2, wound counter-clockwise from +z; z(x, y) lifts
    its points."""
    xs, ys = np.meshgrid(np.linspace(0, size, side + 1), np.linspace(0, size, side + 1), indexing="ij")
    positions = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    if z is not None:
        positions[:, 2] = z(positions[:, 0], positions[:, 1])
    tris = []
    for i in range(side):
        for j in range(side):
            a, b, c, d = i * (side + 1) + j, (i + 1) * (side + 1) + j, (i + 1) * (side + 1) + j + 1, i * (side + 1) + j + 1
            tris += [[a, b, c], [a, c, d]]
    return positions, np.asarray(tris, dtype=np.int64)


def nearest(points, positions, tris):
    """The triangle nearest to each point (brute force, as the BVH answers)."""
    a, b, c = (positions[tris[:, k]] for k in range(3))
    rows = []
    step = max(1, 1_000_000 // len(tris))
    for start in range(0, len(points), step):
        p = points[start:start + step]
        d = uv_carry._distance2(np.repeat(p, len(tris), 0), *(np.tile(x, (len(p), 1)) for x in (a, b, c)))
        rows.append(d.reshape(len(p), len(tris)).argmin(1))
    return np.concatenate(rows).astype(np.int64)


def atlas_of(positions, tris, island_of, offsets):
    """A copy's atlas: each triangle's island (island_of), every island its own split vertices, its UVs the points'
    x and y moved by the island's offset."""
    vmap, faces, uv = [], [], []
    for island, offset in enumerate(offsets):
        mine = tris[island_of == island]
        used = np.unique(mine)
        local = {v: len(vmap) + k for k, v in enumerate(used)}
        vmap += list(used)
        uv += [positions[v, :2] + offset for v in used]
        faces += [[local[v] for v in t] for t in mine]
    order = np.argsort(np.concatenate([np.flatnonzero(island_of == i) for i in range(len(offsets))]))
    return np.asarray(vmap), np.asarray(faces)[order], np.asarray(uv, dtype=np.float64)


def carry(fine, coarse, atlas):
    positions, tris = fine
    copy_positions, copy_tris = coarse
    near_vertex = nearest(positions, copy_positions, copy_tris)
    near_face = nearest(positions[tris].mean(1), copy_positions, copy_tris)
    return uv_carry.carried_atlas(positions, tris, copy_positions, copy_tris, *atlas, near_vertex, near_face)


def islands(vmap, tris):
    return uv_islands.chart_labels(tris, len(vmap))


def signed_areas(tris, uv):
    t = uv[tris]
    return 0.5 * ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0]))


def test_a_flat_copys_two_islands_come_over_exactly() -> None:
    """A flat square: the fine mesh takes the copy's two islands, each face the island under it, and the island's
    own coordinates there (a flat map is carried exactly); faces of the same island share their split vertices."""
    fine, coarse = grid(12), grid(4)
    left = (coarse[0][coarse[1]].mean(1)[:, 0] < 0.5).astype(np.int64)        # island 1: x < 0.5
    offsets = [np.array([2.0, 0.0]), np.array([0.0, 0.0])]
    vmap, tris, uv, alone = carry(fine, coarse, atlas_of(*coarse, left, offsets))
    assert alone == 0
    assert np.array_equal(vmap[tris], fine[1])                                # the same faces, in their order
    label = islands(vmap, tris)
    assert label.max() + 1 == 2
    centre_x = fine[0][fine[1]].mean(1)[:, 0]
    assert len(np.unique(label[centre_x < 0.5])) == 1 and len(np.unique(label[centre_x > 0.5])) == 1
    offset = np.where((centre_x < 0.5)[:, None], offsets[1], offsets[0])
    expected = fine[0][fine[1]][:, :, :2] + offset[:, None, :]
    assert np.allclose(uv[tris], expected, atol=1e-9)
    assert (signed_areas(tris, uv) > 0).all()


def test_a_face_takes_the_triangle_facing_its_way_on_a_thin_part() -> None:
    """Two sheets closer than the copy's triangles (a thin part): a face of the lower sheet, which faces down, is
    nearer to the upper sheet's triangles at its middle than to its own; it takes its own sheet's island, the way
    its triangle faces, not the upper one's."""
    top, bottom = grid(6), grid(6)
    top = (top[0] + [0, 0, 0.02], top[1])
    bottom = (bottom[0], bottom[1][:, ::-1])                                 # facing down
    positions = np.vstack([top[0], bottom[0]])
    tris = np.vstack([top[1], bottom[1] + len(top[0])])
    copy_top, copy_bottom = grid(2), grid(2)
    copy_positions = np.vstack([copy_top[0] + [0, 0, 0.02], copy_bottom[0]])
    copy_tris = np.vstack([copy_top[1], copy_bottom[1][:, ::-1] + len(copy_top[0])])
    island_of = np.repeat([0, 1], len(copy_top[1]))
    atlas = atlas_of(copy_positions, copy_tris, island_of, [np.array([0.0, 0.0]), np.array([3.0, 0.0])])
    # the BVH's answer for the lower sheet: the upper sheet is as near, and wins the tie here
    near_face = nearest(positions[tris].mean(1) + [0, 0, 0.011], copy_positions, copy_tris)
    near_vertex = nearest(positions + [0, 0, 0.011], copy_positions, copy_tris)
    assert (near_face[len(top[1]):] < len(copy_top[1])).all()                # every lower face got the upper sheet
    vmap, out, uv, alone = uv_carry.carried_atlas(positions, tris, copy_positions, copy_tris, *atlas, near_vertex,
                                                  near_face)
    assert alone == 0
    lower = uv[out[len(top[1]):]]
    assert (lower[..., 0] >= 3.0 - 1e-9).all()                               # the lower sheet's own island
    assert islands(vmap, out).max() + 1 == 2


def tube(around: int, along: int):
    """(positions, triangles, unrolled uv per vertex and triangle) of a tube of radius 1/(2 pi), height 1, unrolled
    into one island cut along x = r: the seam's vertices are on both banks (u = 0 and u = 1)."""
    radius = 1 / (2 * np.pi)
    positions, tris, corner_u = [], [], []
    index = lambda i, j: (i % around) * (along + 1) + j                      # noqa: E731
    for i in range(around):
        for j in range(along + 1):
            angle = 2 * np.pi * i / around
            positions.append([radius * np.cos(angle), radius * np.sin(angle), j / along])
    for i in range(around):
        for j in range(along):
            a, b, c, d = index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)
            tris += [[a, b, c], [a, c, d]]
            u0, u1 = i / around, (i + 1) / around
            corner_u += [[u0, u1, u1], [u0, u1, u0]]
    return np.asarray(positions), np.asarray(tris, dtype=np.int64), np.asarray(corner_u)


def test_an_island_on_both_banks_of_a_cut_keeps_each_bank_apart() -> None:
    """A tube unrolled into one island, cut along a line: the fine vertices on the cut get a split vertex on each
    bank (one at each end of the unrolled strip), so no face stretches across the strip."""
    fine_positions, fine_tris, _ = tube(24, 6)
    positions, tris, corner_u = tube(8, 2)
    # the copy's atlas: a split vertex per vertex and u (the seam's vertices twice)
    keys = np.round(np.stack([tris.reshape(-1), corner_u.reshape(-1) * 1000]), 6).T
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    vmap = unique[:, 0].astype(np.int64)
    uv = np.stack([unique[:, 1] / 1000, positions[vmap, 2]], axis=1)
    atlas = (vmap, inverse.reshape(-1, 3), uv)
    got_vmap, got_tris, got_uv, alone = carry((fine_positions, fine_tris), (positions, tris), atlas)
    assert alone == 0 and islands(got_vmap, got_tris).max() + 1 == 1
    assert np.ptp(got_uv[got_tris][..., 0], axis=1).max() < 0.2              # no face spans the strip
    on_cut = np.flatnonzero(np.isclose(fine_positions[:, 1], 0) & (fine_positions[:, 0] > 0))
    assert (np.bincount(got_vmap, minlength=len(fine_positions))[on_cut] == 2).all()
    area = signed_areas(got_tris, got_uv)
    assert (np.sign(area) == np.sign(area.sum())).all()


def test_a_fold_finer_than_the_copy_comes_out_the_right_way_round_or_on_its_own() -> None:
    """The fine mesh folds under itself where the copy is flat (an undercut crease): no face of an island lies
    turned over - each is laid again, moved, kept as a sliver, or laid out on its own the right way round."""
    def fold(x, y):
        return 0.05 * np.sin(np.pi * 6 * x)
    fine = grid(24, z=fold)
    positions = fine[0].copy()
    crease = np.abs(positions[:, 0] - 0.5) < 0.03
    positions[crease, 0] = 0.5 + (0.5 - positions[crease, 0]) * 1.5          # the crease's walls cross over
    fine = (positions, fine[1])
    coarse = grid(4)
    vmap, tris, uv, alone = carry(fine, coarse, atlas_of(*coarse, np.zeros(len(coarse[1]), dtype=np.int64),
                                                         [np.array([0.0, 0.0])]))
    assert np.array_equal(vmap[tris], fine[1])
    label = islands(vmap, tris)
    area = signed_areas(tris, uv)
    turn = np.sign(np.bincount(label, weights=area))
    assert (area * turn[label] > 0).all()
    assert alone < len(tris) // 10


def test_the_carried_atlas_is_the_same_every_time() -> None:
    fine, coarse = grid(10), grid(3)
    half = (coarse[0][coarse[1]].mean(1)[:, 1] < 0.5).astype(np.int64)
    atlas = atlas_of(*coarse, half, [np.array([0.0, 0.0]), np.array([0.0, 2.0])])
    first, again = carry(fine, coarse, atlas), carry(fine, coarse, atlas)
    assert all(np.array_equal(a, b) for a, b in zip(first, again))


def test_a_packed_atlas_that_is_not_square_comes_back_unstretched() -> None:
    """The binding divides xatlas's coordinates by its atlas's width and height: an atlas twice as wide as high
    comes back with every face twice as tall. packed_atlas reads that off the faces' maps and scales v back, so a
    face keeps its given shape (moved, turned and scaled alike)."""
    torch = pytest.importorskip("torch")
    import types
    import pixal3d_glb

    class Wide:
        """xatlas packing into an atlas 2 wide, 1 high: each chart turned a quarter, then u / 2 and v / 1."""

        def __init__(self) -> None:
            self.meshes = []

        def add_mesh(self, vertices, faces, uvs=None) -> None:
            self.meshes.append((faces, uvs))

        def compute_charts(self, **options) -> None:
            pass

        def pack_charts(self, **options) -> None:
            pass

        def get_mesh(self, index):
            faces, uvs = self.meshes[index]
            turned = torch.stack([-uvs[:, 1], uvs[:, 0]], dim=1) * 1e-4 + 0.5
            return (torch.arange(len(uvs), dtype=torch.int32), faces.clone(),
                    torch.stack([turned[:, 0] / 2, turned[:, 1]], dim=1).float())

    positions, tris = grid(6)
    uv = positions[:, :2] * 3.0
    _, packed_tris, packed_uv = pixal3d_glb.packed_atlas(types.SimpleNamespace(Atlas=Wide), positions,
                                                         np.arange(len(positions)), tris, uv)
    given, got = uv[tris], packed_uv.numpy().astype(np.float64)[packed_tris.numpy()]
    for k in (1, 2):                                                          # edge lengths keep one ratio
        ratio = np.linalg.norm(got[:, k] - got[:, 0], axis=1) / np.linalg.norm(given[:, k] - given[:, 0], axis=1)
        assert np.allclose(ratio, ratio[0], rtol=1e-4)


def test_xatlas_packs_the_carried_atlas_with_its_tiny_faces_in_their_islands(monkeypatch: pytest.MonkeyPatch) -> None:
    """cumesh's xatlas, packing the carried atlas as the unwrap does (pixal3d_glb.packed_atlas), keeps every face in
    its island, those whose area in the unit box is under FLT_EPSILON too (a model of millions of faces has
    thousands): handed the mesh as it is, xatlas charts them anew, each row of them a crumb. The faces come back in
    their order. CPU only."""
    pytest.importorskip("torch")
    cumesh = pytest.importorskip("cumesh")
    import pixal3d_glb

    positions, tris = grid(200, size=0.5)
    rows = np.unique(positions[:, 1])
    for r in range(0, 200, 8):                                              # every eighth row of quads squashed
        positions[np.isclose(positions[:, 1], rows[r + 1]), 1] = rows[r] + 1e-6
    corners = positions[tris]
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    assert (area <= np.finfo(np.float32).eps).sum() == 10_000
    coarse = grid(20, size=0.5)
    left = (coarse[0][coarse[1]].mean(1)[:, 0] < 0.25).astype(np.int64)
    vmap, out, uv, _ = carry((positions, tris), coarse,
                             atlas_of(*coarse, left, [np.array([1.0, 0.0]), np.array([0.0, 0.0])]))
    assert islands(vmap, out).max() + 1 == 2

    def packed_islands():
        packed_vmap, packed_tris, packed_uv = pixal3d_glb.packed_atlas(cumesh, positions.astype(np.float32), vmap,
                                                                       out, uv)
        packed_vmap, packed_tris = packed_vmap.numpy(), packed_tris.numpy().astype(np.int64)
        assert np.array_equal(packed_vmap[packed_tris], tris)
        assert packed_uv.min() >= 0 and packed_uv.max() <= 1
        return islands(packed_vmap, packed_tris).max() + 1

    assert packed_islands() == 2
    monkeypatch.setattr(pixal3d_glb, "XATLAS_SPAN", 0.5)                    # the mesh as it is: the trap
    assert packed_islands() > 2
