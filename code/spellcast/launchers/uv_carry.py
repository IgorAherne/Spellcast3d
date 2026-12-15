"""An atlas made on a coarser copy of a mesh, carried over to the mesh itself (numpy and scipy only).

xatlas's charting costs about the square of a chart's faces, and the GPU clustering before it cuts a finer mesh into
more and smaller charts: unwrapped as it is, a mesh of a million faces takes several times as long as one of 300k
and comes out in crumbs. So a fine mesh is charted, unwrapped and joined (uv_islands) as a copy reduced to the
faces of an ordinary model, whose islands follow the shape, and the mesh takes that atlas:

- each face takes the island of the copy's triangle nearest to its middle (of those facing its way: the far side of
  a part thinner than the copy's triangles is nearer to some faces); a patch of faces cut off from the rest of its
  island takes the island around it;
- each corner takes its island's coordinates where its vertex lies over its face's triangle (the vertex laid onto
  the triangle's plane, past its edges too, so a face along an island's border keeps its shape); the corners of one
  vertex in one island share a split vertex at their mean, unless they lie on the two banks of a cut into the
  island;
- a face that comes out turned over (where the mesh folds finer than the copy) has the corners around it laid again
  at the means of their neighbours, the island's border held; one still turned over at an island's border moves to
  the island across its edge where it lies the right way round there; one beside a face that lies right in its
  island is kept there as a sliver along their edge (no texel of its own: it shows the colour of that edge); any
  other is laid out on its own, in its own shape, for the caller's join to lay onto a neighbour.

Faces squeezed thin but the right way round stay as they are, in their island (few, large islands are wanted,
distortion accepted), and xatlas packs them with it. The caller joins the small islands left
and packs the atlas (xatlas from these UVs).
"""
from __future__ import annotations

import numpy as np

#: A face lies wrong when its area in UV, the right way round, is under this share of what its island's scale gives
#: it (turned over, or as good as no area: xatlas packing from these UVs would chart it anew).
WRONG = 1e-4
#: Rounds of laying the corners around the faces that lie wrong again, a ring wider each round.
RELAX_ROUNDS = 2
#: A face with an edge this many times as long in UV as in 3D (at its island's scale) lies wrong: a corner of it
#: lies on another bank of its island.
LONG = 8.0
#: A corner laid onto its triangle's plane is taken this far past the triangle's edges at most (in shares of the
#: triangle: 0 is an edge, 1 the opposite corner).
REACH = 0.25
#: Corners of one vertex in one island lie together when they are this many of their face's sizes apart at most
#: (in the island's UV scale), or when their triangles of the copy share a corner in its atlas.
TOGETHER = 2.0
#: The copy's triangles looked at around a face that faces away from its nearest, and the threads of that search.
AROUND = 16
WORKERS = 4
#: A face kept as a sliver has this share of the area its island's scale gives it (above WRONG, and in xatlas's
#: packing units far above FLT_EPSILON), and runs of such faces are squeezed in this many rounds at most.
SLIVER = 1e-3
SQUEEZE_ROUNDS = 8


def carried_atlas(positions, tris, copy_positions, copy_tris, vmap, atlas_tris, uv, near_vertex, near_face):
    """The atlas of the copy carried over to the mesh.

    positions (V, 3), tris (T, 3): the mesh. copy_positions, copy_tris: the copy, as near_vertex and near_face index
    its triangles. vmap (S,), atlas_tris (C, 3), uv (S, 2): the copy's atlas (vmap into copy_positions, the copy's
    triangles over its split vertices, in any order). near_vertex (V,), near_face (T,): the copy's triangle nearest
    to each vertex of the mesh and to the middle of each face. Returns (vmap, tris, uv, alone): the mesh's atlas
    (vmap into positions, the faces in their order) and how many faces were laid out on their own."""
    pos = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    copy = _Copy(np.asarray(copy_positions, dtype=np.float64), np.asarray(copy_tris, dtype=np.int64),
                 np.asarray(vmap, dtype=np.int64), np.asarray(atlas_tris, dtype=np.int64),
                 np.asarray(uv, dtype=np.float64))
    near_vertex = np.asarray(near_vertex, dtype=np.int64)
    p0, p1, p2 = (pos[tris[:, k]] for k in range(3))
    facing = np.cross(p1 - p0, p2 - p0)
    middle = (p0 + p1 + p2) / 3
    partner = _partners(tris)

    triangle = _facing_triangles(copy, facing, middle, np.asarray(near_face, dtype=np.int64))
    label = _settled(copy.island[triangle], partner, copy.islands)
    turn = copy.turn * _winding(copy, label, facing, triangle)
    scale = copy.scale
    # A face that took the island around it lies over the island's triangle nearest to its middle.
    lost = np.flatnonzero(copy.island[triangle] != label)
    if len(lost):
        seeds = np.concatenate([triangle[lost][:, None], triangle[np.maximum(partner[lost], 0)],
                                near_vertex[tris[lost]]], axis=1)
        triangle[lost] = copy.island_triangles(middle[lost], seeds, label[lost])

    # The corners: each vertex laid onto its face's triangle; those of one vertex and island that lie together
    # share a split vertex at their mean.
    corner_vertex, corner_island = tris.reshape(-1), np.repeat(label, 3)
    corner_triangle = np.repeat(triangle, 3)
    place = copy.place(pos[corner_vertex], corner_triangle)
    size = np.repeat(np.sqrt(np.linalg.norm(facing, axis=1)), 3)              # sqrt(2 * area): a face's size
    reach = np.sqrt(scale[corner_island]) * size * TOGETHER
    corner = _banks(corner_vertex * copy.islands + corner_island, place, reach, copy.split[corner_triangle])
    count = int(corner.max()) + 1
    split_vertex = np.zeros(count, dtype=np.int64)
    split_vertex[corner] = corner_vertex
    new_uv = np.stack([np.bincount(corner, weights=place[:, k], minlength=count) for k in range(2)], axis=1)
    new_uv /= np.bincount(corner, minlength=count)[:, None]
    corner = corner.reshape(-1, 3)
    corners3 = pos[tris]
    edges3 = ((corners3 - np.roll(corners3, 1, axis=1)) ** 2).sum(2)          # each face's edges in 3D, squared
    atlas = _Laid(split_vertex, corner, new_uv, label, 0.5 * np.linalg.norm(facing, axis=1), edges3, turn, scale)

    bad = atlas.wrong()
    if len(bad):
        atlas.relax(bad)
        atlas.move_across(atlas.wrong(), partner, copy, pos, triangle)
        atlas.squeeze(atlas.wrong(), partner)
        bad = atlas.wrong()
        atlas.alone(bad, pos, tris)
    return (*atlas.compact(), len(bad))


class _Copy:
    """The copy and its atlas, by the copy's own triangles: each triangle's corners in the atlas (split vertices and
    UVs in the triangle's own corner order) and its island; each island's winding and scale (UV area a unit of
    surface)."""

    def __init__(self, positions, tris, vmap, atlas_tris, uv):
        import uv_islands

        self.positions, self.tris = positions, tris
        rows = np.sort(np.concatenate([vmap[atlas_tris], tris]), axis=1)
        _, inverse = np.unique(rows, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        row_of = np.full(int(inverse.max()) + 1, -1, dtype=np.int64)
        row_of[inverse[:len(atlas_tris)]] = np.arange(len(atlas_tris))
        row = row_of[inverse[len(atlas_tris):]]
        split = atlas_tris[np.maximum(row, 0)]
        which = (vmap[split][:, None, :] == tris[:, :, None]).argmax(2)
        self.split = np.take_along_axis(split, which, 1)                       # (P, 3) the atlas's split vertices
        self.uv = uv[self.split]                                               # (P, 3, 2)
        chart = uv_islands.chart_labels(atlas_tris, len(vmap))
        self.island = np.where(row >= 0, chart[np.maximum(row, 0)], -1)
        self.islands = max(int(chart.max()) + 1 if len(chart) else 0, 1)
        a, b, c = (positions[tris[:, k]] for k in range(3))
        self.corners = (a, b, c)
        self.facing = np.cross(b - a, c - a)
        area = 0.5 * np.linalg.norm(self.facing, axis=1)
        signed = 0.5 * _cross2(self.uv[:, 1] - self.uv[:, 0], self.uv[:, 2] - self.uv[:, 0])
        real = self.island >= 0
        self.turn = np.where(np.bincount(self.island[real], weights=signed[real], minlength=self.islands) < 0, -1, 1)
        self.scale = (np.bincount(self.island[real], weights=np.abs(signed[real]), minlength=self.islands)
                      / np.maximum(np.bincount(self.island[real], weights=area[real], minlength=self.islands), 1e-30))
        self._partner = None

    @property
    def partner(self):
        if self._partner is None:
            self._partner = _partners(self.tris)
        return self._partner

    def place(self, points, triangle):
        """The UV of each point laid onto the plane of its triangle (n, 3 points; n triangles)."""
        weights = _on_plane(points, *(corner[triangle] for corner in self.corners))
        return (self.uv[triangle] * weights[:, :, None]).sum(1)

    def island_triangles(self, points, seeds, wanted):
        """Per point (n, 3) and island wanted: the triangle of that island nearest to the point among the rings of
        triangles around its seeds (n, k: triangles of the copy near it); its first seed where none is."""
        frontier = seeds.reshape(-1)
        owner = np.repeat(np.arange(len(points)), seeds.shape[1])
        best = seeds[:, 0].copy()
        found = np.zeros(len(points), dtype=bool)
        for _ in range(4):
            ring = np.concatenate([frontier, self.partner[frontier].reshape(-1)])
            who = np.concatenate([owner, np.repeat(owner, 3)])
            keep = (ring >= 0) & ~found[who]
            ring, who = ring[keep], who[keep]
            mine = self.island[ring] == wanted[who]
            if mine.any():
                candidate, at = ring[mine], who[mine]
                distance = _distance2(points[at], *(corner[candidate] for corner in self.corners))
                order = np.lexsort((distance, at))
                first = order[np.unique(at[order], return_index=True)[1]]
                best[at[first]] = candidate[first]
                found[at[first]] = True
            if found.all() or len(ring) == 0:
                break
            frontier, owner = np.unique(np.stack([ring, who], axis=1), axis=0).T
        return best


def _facing_triangles(copy: _Copy, facing, middle, near_face):
    """Each face's triangle of the copy: the nearest to its middle, or where that one faces the other way, the
    nearest of the AROUND around it that face its way (if any does)."""
    from scipy.spatial import cKDTree

    triangle = near_face.copy()
    away = np.flatnonzero((facing * copy.facing[triangle]).sum(1) < 0)
    if len(away) == 0:
        return triangle
    a, b, c = copy.corners
    _, around = cKDTree((a + b + c) / 3).query(middle[away], k=min(AROUND, len(a)), workers=WORKERS)
    around = around.reshape(len(away), -1)
    row, k = np.nonzero((copy.facing[around] * facing[away][:, None, :]).sum(2) > 0)
    if len(row):
        candidate = around[row, k]
        distance = _distance2(middle[away][row], a[candidate], b[candidate], c[candidate])
        order = np.lexsort((distance, row))
        first = order[np.unique(row[order], return_index=True)[1]]
        triangle[away[row[first]]] = candidate[first]
    return triangle


def _settled(label, partner, islands):
    """The faces' islands with each island's faces in one piece: a patch cut off from the largest piece of its
    island (or with no island) takes, edge by edge from outside in, the island of a neighbour that is settled."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    label = label.copy()
    face = np.repeat(np.arange(len(label)), 3)
    other = partner.reshape(-1)
    link = (other >= 0) & (label[face] >= 0) & (label[face] == label[np.maximum(other, 0)])
    graph = coo_matrix((np.ones(int(link.sum()), dtype=np.int8), (face[link], other[link])), shape=(len(label),) * 2)
    _, part = connected_components(graph, directed=False)
    size = np.bincount(part)
    part_label = np.full(len(size), -1, dtype=np.int64)
    part_label[part] = label
    biggest = np.full(islands, -1, dtype=np.int64)
    by_size = np.argsort(size, kind="stable")
    known = part_label[by_size] >= 0
    biggest[part_label[by_size][known]] = by_size[known]                     # (the last, largest, wins)
    stray = (label < 0) | (biggest[np.maximum(label, 0)] != part)
    while stray.any():
        t = np.flatnonzero(stray)
        across = partner[t]
        votes = np.where((across >= 0) & ~stray[np.maximum(across, 0)], label[np.maximum(across, 0)], -1)
        # two settled neighbours of one island outvote a third; else the first settled one
        pick = np.where(votes[:, 0] >= 0, votes[:, 0], np.where(votes[:, 1] >= 0, votes[:, 1], votes[:, 2]))
        pick = np.where((votes[:, 1] >= 0) & (votes[:, 1] == votes[:, 2]), votes[:, 1], pick)
        moved = pick >= 0
        if not moved.any():
            break
        label[t[moved]] = pick[moved]
        stray[t[moved]] = False
    label[label < 0] = 0                                                       # (a piece of no island at all)
    return label


def _winding(copy: _Copy, label, facing, triangle):
    """Per island, 1 or -1: whether the mesh's faces wind as the copy's triangles under them (the copy may wind a
    piece of itself the other way round)."""
    agree = (facing * copy.facing[triangle]).sum(1)
    return np.where(np.bincount(label, weights=agree, minlength=copy.islands) < 0, -1, 1)


class _Laid:
    """The mesh's atlas being laid: split vertices (vertex, uv), each face's corners over them, its island."""

    def __init__(self, split_vertex, corner, uv, label, area, edges3, turn, scale):
        self.vertex, self.corner, self.uv, self.label = split_vertex, corner, uv, label
        self.area, self.edges3, self.turn, self.scale = area, edges3, turn, scale
        self.island = np.zeros(len(split_vertex), dtype=np.int64)
        self.island[corner.reshape(-1)] = np.repeat(label, 3)

    def signed(self, faces):
        tri = self.uv[self.corner[faces]]
        return 0.5 * _cross2(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * self.turn[self.label[faces]]

    def wrong(self, faces=None):
        """The faces (all, or those given) turned over, as good as without area in UV, or reaching across their
        island (an edge LONG times as long as in 3D at its island's scale: a corner on another bank of it)."""
        faces = np.arange(len(self.corner)) if faces is None else faces
        expected = self.area[faces] * self.scale[self.label[faces]]
        return faces[(self.signed(faces) < WRONG * expected) | self.stretched(self.uv[self.corner[faces]], faces,
                                                                               self.label[faces])]

    def stretched(self, tri, faces, islands):
        """Per face: is an edge of its UV triangle (n, 3, 2) LONG times as long as in 3D, at the island's scale?"""
        edges = ((tri - np.roll(tri, 1, axis=1)) ** 2).sum(2)
        return (edges > LONG ** 2 * self.edges3[faces] * self.scale[islands][:, None]).any(1)

    def add(self, vertices, uvs, islands):
        ids = len(self.vertex) + np.arange(len(vertices))
        self.vertex = np.concatenate([self.vertex, vertices])
        self.uv = np.concatenate([self.uv, uvs])
        self.island = np.concatenate([self.island, islands])
        return ids

    def relax(self, bad):
        """The corners of the faces that lie wrong, and a ring around them, each at the mean of its neighbours (the
        rest held, Tutte's embedding), a ring wider each round; corners on an island's border are held."""
        from scipy.sparse import csr_matrix

        edges = np.concatenate([self.corner[:, [0, 1]], self.corner[:, [1, 2]], self.corner[:, [2, 0]]])
        near = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(self.vertex),) * 2)
        near = (near + near.T).tocsr()
        near.data[:] = 1.0
        border = np.bincount(self.vertex)[self.vertex] > 1
        free = np.zeros(len(self.vertex), dtype=bool)
        free[self.corner[bad].reshape(-1)] = True
        for _ in range(RELAX_ROUNDS):
            free[np.unique(near[np.flatnonzero(free)].indices)] = True
            free &= ~border
            _hold_two(near, free, self.uv)
            if not free.any():
                return
            _tutte(near, free, self.uv)
            patch = np.flatnonzero(free[self.corner].any(1))
            still = self.wrong(patch)
            if len(still) == 0:
                return
            free[self.corner[still].reshape(-1)] = True

    def move_across(self, bad, partner, copy: _Copy, pos, triangle):
        """Each face that lies wrong into the island across one of its edges, where it lies right there: its corners
        that island's split vertices where the vertex has one, the rest laid onto the triangle of the face across."""
        rows = np.repeat(np.arange(len(bad)), 3)
        across = partner[bad].reshape(-1)
        other = np.where(across >= 0, self.label[np.maximum(across, 0)], -1)
        ok = (other >= 0) & (other != self.label[bad][rows])
        rows, across, other = rows[ok], across[ok], other[ok]
        if len(rows) == 0:
            return
        islands = len(self.turn)
        key = self.vertex * islands + self.island
        order = np.argsort(key, kind="stable")
        vertices = self.vertex[self.corner[bad[rows]]]
        wanted = vertices * islands + other[:, None]
        at = np.minimum(np.searchsorted(key[order], wanted), len(key) - 1)
        existing = np.where(key[order][at] == wanted, order[at], -1)
        under = triangle[across]
        place = np.stack([np.where((existing[:, k] >= 0)[:, None], self.uv[np.maximum(existing[:, k], 0)],
                                   copy.place(pos[vertices[:, k]], under)) for k in range(3)], axis=1)
        signed = 0.5 * _cross2(place[:, 1] - place[:, 0], place[:, 2] - place[:, 0]) * self.turn[other]
        fits = ((copy.island[under] == other) & (signed >= WRONG * self.area[bad[rows]] * self.scale[other])
                & ~self.stretched(place, bad[rows], other))
        pick = np.flatnonzero(fits)
        pick = pick[np.unique(rows[pick], return_index=True)[1]]              # the first island it fits in
        if len(pick) == 0:
            return
        faces = bad[rows[pick]]
        missing = existing[pick] < 0
        fresh, slot = np.unique(wanted[pick][missing], return_inverse=True)
        slot = slot.reshape(-1)
        spots = np.stack([np.bincount(slot, weights=place[pick][missing][:, k], minlength=len(fresh))
                          for k in range(2)], axis=1) / np.bincount(slot, minlength=len(fresh))[:, None]
        ids = existing[pick].copy()
        ids[missing] = self.add(fresh // islands, spots, fresh % islands)[slot]
        self.corner[faces] = ids
        self.label[faces] = other[pick]

    def squeeze(self, bad, partner):
        """Each face that lies wrong beside a face that lies right, kept in that face's island (its own island's
        first) as a sliver along the edge they share: its third corner a split vertex of its own off the edge's
        middle, on the face's side, its area SLIVER of what the island's scale gives it. Round after round, so a run
        of such faces follows the first one in."""
        for _ in range(SQUEEZE_ROUNDS):
            flag = np.zeros(len(self.corner), dtype=bool)
            flag[bad] = True
            across = partner[bad]
            beside = across >= 0
            beside[beside] &= ~flag[across[beside]]
            score = beside * (1 + (self.label[np.maximum(across, 0)] == self.label[bad][:, None]))
            # (an edge of next to no length in UV cannot carry a sliver: its third corner would be thrown far off)
            edge_uv = self.uv[np.roll(self.corner[bad], -1, axis=1)] - self.uv[self.corner[bad]]
            expected = self.area[bad] * self.scale[self.label[bad]]
            score = score * ((edge_uv ** 2).sum(2) >= 0.01 * expected[:, None])
            has = score.any(1)
            if not has.any():
                return
            faces, k = bad[has], score[has].argmax(1)                         # edge k: corner k to k + 1
            neighbour = across[has, :][np.arange(len(faces)), k]
            self.label[faces] = self.label[neighbour]
            # the edge's corners are the neighbour's own split vertices there (it may be a sliver just made)
            other = self.corner[neighbour]
            for j in (k, (k + 1) % 3):
                mine = self.vertex[self.corner[faces, j]]
                at = (self.vertex[other] == mine[:, None]).argmax(1)
                self.corner[faces, j] = other[np.arange(len(faces)), at]
            start, end = self.uv[self.corner[faces, k]], self.uv[self.corner[faces, (k + 1) % 3]]
            edge = end - start
            length2 = np.maximum((edge * edge).sum(1), 1e-300)
            expected = self.area[faces] * self.scale[self.label[faces]]
            # the sliver's height: SLIVER of the face's area over the edge, never more than the face's own size
            height = np.minimum(2 * SLIVER * expected / np.sqrt(length2), np.sqrt(expected))
            side = (np.stack([-edge[:, 1], edge[:, 0]], axis=1)
                    * (self.turn[self.label[faces]] * height / np.sqrt(length2))[:, None])
            third = (k + 2) % 3
            self.corner[faces, third] = self.add(self.vertex[self.corner[faces, third]], (start + end) / 2 + side,
                                                 self.label[faces])
            bad = bad[~has]

    def alone(self, bad, pos, tris):
        """Each face that lies wrong laid out on its own: its own shape at its island's scale, where it was."""
        p = pos[tris[bad]]
        e1 = p[:, 1] - p[:, 0]
        length = np.linalg.norm(e1, axis=1)
        axis = e1 / np.maximum(length, 1e-30)[:, None]
        normal = np.cross(e1, p[:, 2] - p[:, 0])
        up = np.cross(normal / np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None], axis)
        flat = np.zeros((len(bad), 3, 2))
        flat[:, 1, 0] = length
        flat[:, 2, 0] = ((p[:, 2] - p[:, 0]) * axis).sum(1)
        flat[:, 2, 1] = ((p[:, 2] - p[:, 0]) * up).sum(1) * self.turn[self.label[bad]]
        flat *= np.sqrt(self.scale[self.label[bad]])[:, None, None]
        flat += (self.uv[self.corner[bad]].mean(1) - flat.mean(1))[:, None, :]
        self.corner[bad] = self.add(tris[bad].reshape(-1), flat.reshape(-1, 2),
                                    np.repeat(self.label[bad], 3)).reshape(-1, 3)

    def compact(self):
        """(vmap, tris, uv) without the split vertices no face uses any more."""
        used = np.zeros(len(self.vertex), dtype=bool)
        used[self.corner.reshape(-1)] = True
        return self.vertex[used], (np.cumsum(used) - 1)[self.corner], self.uv[used]


def _banks(keys, places, reach, touching) -> np.ndarray:
    """Per item (a corner): its group - the items of one key (vertex and island) that lie near each other, or whose
    triangles of the copy share a split vertex of its atlas (`touching`, n x 3: those triangles' split vertices).
    An island that reaches round a vertex on both banks of a cut into it has a group on each bank."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    near = _together(keys, places, reach)
    pair = np.repeat(keys, 3) * (int(touching.max()) + 1) + touching.reshape(-1)
    _, shared = np.unique(pair, return_inverse=True)
    n, groups = len(keys), int(near.max()) + 1
    item = np.arange(n)
    rows = np.concatenate([np.repeat(item, 3), item])
    cols = np.concatenate([n + groups + shared.reshape(-1), n + near])
    size = n + groups + int(shared.max()) + 1
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(size, size))
    _, part = connected_components(graph, directed=False)
    return np.unique(part[:n], return_inverse=True)[1].reshape(-1)


def _together(keys, places, reach) -> np.ndarray:
    """Per item: its group, the items of one key whose places (n, 2) lie within `reach` (per item) of the first of
    the key's items left, round after round."""
    order = np.argsort(keys, kind="stable")
    key, place, near = keys[order], places[order], reach[order]
    start = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]]))
    of = np.repeat(np.arange(len(start)), np.diff(np.append(start, len(key))))
    group = np.full(len(key), -1, dtype=np.int64)
    rounds = 0
    while (group < 0).any():
        left = np.flatnonzero(group < 0)
        lead = np.full(len(start), -1, dtype=np.int64)
        lead[of[left[::-1]]] = left[::-1]                                     # each key's first item left
        mine = lead[of[left]]
        join = np.linalg.norm(place[left] - place[mine], axis=1) <= np.maximum(near[left], near[mine])
        group[left[join]] = rounds
        rounds += 1
    _, compact = np.unique(of * rounds + group, return_inverse=True)
    out = np.empty(len(keys), dtype=np.int64)
    out[order] = compact.reshape(-1)
    return out


def _hold_two(near, free, uv) -> None:
    """Every connected run of free corners (`near`: the split vertices' edges) that touches fewer than two held
    ones gets its leftmost and rightmost corners held: laid at its neighbours' means a run held at one corner or
    none would shrink to a point."""
    from scipy.sparse.csgraph import connected_components

    moving = np.flatnonzero(free)
    if len(moving) == 0:
        return
    _, part = connected_components(near[moving][:, moving], directed=False)
    part = part.astype(np.int64)
    row, col = near[moving].nonzero()
    held = ~free[col]
    pairs = np.unique(part[row[held]] * len(free) + col[held])
    touching = np.bincount(pairs // len(free), minlength=int(part.max()) + 1)
    loose = np.flatnonzero(touching < 2)
    if len(loose) == 0:
        return
    order = np.lexsort((uv[moving, 0], part))
    free[moving[order[np.searchsorted(part[order], loose, "left")]]] = False
    free[moving[order[np.searchsorted(part[order], loose, "right") - 1]]] = False


def _tutte(near, free, uv) -> None:
    """The free corners each at the mean of its neighbours, the others held (Tutte's embedding, solved at once)."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu

    moving = np.flatnonzero(free)
    rows = near[moving]
    degree = np.asarray(rows.sum(axis=1)).reshape(-1)
    system = (diags(degree) - rows[:, moving]).tocsc()
    uv[moving] = splu(system).solve(rows @ np.where(free[:, None], 0.0, uv))


def _partners(tris: np.ndarray) -> np.ndarray:
    """The face across each edge of each face (edge k runs from corner k to k + 1), -1 on a border. Where more than
    two faces meet at an edge, they are paired in a chain."""
    count = int(tris.max()) + 1 if len(tris) else 0
    a, b = tris, np.roll(tris, -1, axis=1)
    key = (np.minimum(a, b).astype(np.int64) * count + np.maximum(a, b)).reshape(-1)
    order = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[order][1:] == key[order][:-1])
    partner = np.full(len(key), -1, dtype=np.int64)
    partner[order[same]] = order[same + 1] // 3
    partner[order[same + 1]] = order[same] // 3
    return partner.reshape(-1, 3)


def _cross2(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _distance2(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Squared distance from each point p[i] to the triangle (a[i], b[i], c[i]) (Ericson's region test)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = 1.0 / (va + vb + vc)
        q = a + ab * (vb * denom)[:, None] + ac * (vc * denom)[:, None]       # inside the face
        t_ab = np.clip(d1 / (d1 - d3), 0, 1)
        t_ac = np.clip(d2 / (d2 - d6), 0, 1)
        t_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1)
    for mask, point in (
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * t_ab[:, None]),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * t_ac[:, None]),
            ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + (c - b) * t_bc[:, None]),
            ((d1 <= 0) & (d2 <= 0), a), ((d3 >= 0) & (d4 <= d3), b), ((d6 >= 0) & (d5 <= d6), c)):
        q = np.where(mask[:, None], point, q)
    q = np.where(np.isfinite(q), q, a)
    return ((p - q) ** 2).sum(1)


def _on_plane(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The barycentric coordinates (n, 3) of each point laid onto the plane of its triangle, drawn back towards the
    triangle's middle where one of them is beyond -REACH or 1 + REACH (so they still sum to one)."""
    e1, e2, d = b - a, c - a, p - a
    g11, g12, g22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    r1, r2 = (d * e1).sum(1), (d * e2).sum(1)
    det = g11 * g22 - g12 * g12
    safe = np.where(det != 0, det, 1.0)
    beta = np.where(det != 0, (g22 * r1 - g12 * r2) / safe, 1.0 / 3)
    gamma = np.where(det != 0, (g11 * r2 - g12 * r1) / safe, 1.0 / 3)
    away = np.stack([1.0 - beta - gamma, beta, gamma], axis=1) - 1.0 / 3
    with np.errstate(divide="ignore", invalid="ignore"):
        room = np.where(away < 0, (-REACH - 1.0 / 3) / away, np.where(away > 0, (1.0 + REACH - 1.0 / 3) / away, np.inf))
    return 1.0 / 3 + away * np.minimum(room.min(axis=1), 1.0)[:, None]
