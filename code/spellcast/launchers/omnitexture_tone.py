"""Colour and tone for Omni-Texture's worker; what is mixed, is mixed in linear light.

keep_colour: a painting's colour at its albedo's brightness. tone_table / recolour: a picture brought to the tone
of another, per colour, read from the surface both show; tone_by_place / retone: then place by place on the model,
where the two still differ. match_tone: the model's own texture, where no camera painted, retinted to the tone of
the paintings near it on the model."""

from __future__ import annotations

import numpy as np

GAMMA = 2.2                  # the albedo add-on writes linear albedo with this gamma
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)      # Rec. 709 luminance of linear RGB
DARK = (0.002, 0.02)         # linear luminance: a pixel this dark has no colour to keep or compare
CLAY = (126, 133, 145)       # sRGB, the page's bare clay: viewer3d.js CLAY
LAYER_GREY = CLAY            # a view's layer where the view painted nothing
# match_tone. Where no camera painted, the model's own texture stays, lighter and blander than the paintings
# around it: it takes their tone, read from patches of the surface, the smallest half the blend's reach across,
# each twice the size of the one before.
TONE_FULL = 0.25             # of a patch's texels: painted this much, the patch's own change is taken whole; less,
TONE_TEXELS = 8              # (or fewer texels than this) the larger patch's around it is mixed in
TONE_LIMIT = (0.4, 2.5)      # the most a colour is dimmed or brightened (per channel)
# tone_table. Pictures painted apart differ in tone, and they meet on the model. The difference is one per
# colour, not one curve per channel, and is read from the surface both pictures show: never from a picture's
# empty background, whatever share of it that is.
AGREE_BINS = 8               # per channel: the cells of a picture's colours its change is read in
AGREE_PAIRS = 2000           # texels two pictures must share, alike in both, to be matched at all
AGREE_SUPPORT = 300.0        # texels of a colour at which what was read for it counts half (fewer: the change of all)
AGREE_ALIKE = 1.6            # a texel brighter by more than this in one picture than in the other, in any channel
                             # (past the change of all): not the same thing in both (an edge, a detail), left out
AGREE_LIMIT = (1 / 1.7, 1.7)  # the most a colour is changed, either way; pictures apart by more overall are not matched
AGREE_WEAK = 1 / 16          # of the brightest channel's light on the surface compared: a channel with less in both
                             # pictures is nearly dark there, and is not compared by itself (_comparable)
# tone_by_place. In one tone overall, two pictures still differ from part to part of the model (each keeps what its
# own lighting left there), and where they meet that shows as a border. The difference is read in patches of the
# surface AGREE_PATCH of the model's longest side across: wide enough that no painted detail of one picture is laid
# into the other, narrow enough to follow the tone from one part to the next. A patch's texels count when the two
# pictures differ there as most of the patch's do (AGREE_ALIKE about the patch's own middle difference, not the
# whole picture's: on a part far darker in one picture nearly none would count).
AGREE_PATCH = 1 / 32
AGREE_FLOOR = 0.003          # added to compare channels by (a channel near nothing has no ratio)

BETWEEN_TABLE = 1 << 22      # cells: up to this many, _between keeps a table of the grid (16 MB at the most)
BETWEEN_AT_ONCE = 1 << 18    # places _between works out at a time

_LINEAR = (np.arange(256, dtype=np.float32) / 255.0) ** GAMMA      # every byte's (v / 255) ** GAMMA, float32


def _linear(rgb: np.ndarray) -> np.ndarray:
    """(rgb / 255) ** GAMMA: looked up for bytes (float32, the values float32 bytes give), computed for floats."""
    return _LINEAR[rgb] if rgb.dtype == np.uint8 else (rgb / 255.0) ** GAMMA


def _levels(linear: np.ndarray) -> np.ndarray:
    """Linear light back to levels (0..255, not rounded)."""
    return np.clip(linear, 0.0, 1.0) ** (1.0 / GAMMA) * 255.0


def to_bytes(levels: np.ndarray) -> np.ndarray:
    """Levels rounded to bytes (bytes are given back as they are)."""
    return levels if levels.dtype == np.uint8 else np.clip(np.round(levels), 0, 255).astype(np.uint8)


def laid_over(under: np.ndarray, over: np.ndarray, share: np.ndarray) -> np.ndarray:
    """`over` on `under` at `share` ((n, 1), 0..1) of it: a plain blend of the sRGB levels, as bytes."""
    return to_bytes(under * (1.0 - share) + over * share)


def on_clay(colours: np.ndarray, share: np.ndarray) -> np.ndarray:
    """A layer's colours: a picture's `share` of its `colours` over the page's bare clay."""
    return laid_over(np.array(LAYER_GREY), colours, share)


def keep_colour(albedo: np.ndarray, painting: np.ndarray) -> np.ndarray:
    """The painting's colour at the albedo's brightness (both RGB 0..255, one size), per pixel:
    painting * Y(albedo) / Y(painting); where the painting is nearly black its colour says nothing, and the
    albedo's own is used. A painting's colour holds its lighting too (a highlight is paler than what it lies on):
    only a result that went onto its model this way is composed again so."""
    a, p = _linear(albedo), _linear(painting)
    ya, yp = a @ LUMA, p @ LUMA
    mixed = p * (ya / np.maximum(yp, 1e-6))[..., None]
    trust = np.clip((yp - DARK[0]) / (DARK[1] - DARK[0]), 0.0, 1.0)[..., None]
    out = trust * mixed + (1.0 - trust) * a
    return _levels(out)


# ---- the model's own texture in the tone of the paintings near it --------------------------------------------------

def _cell_keys(cells: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """One number per cell of a grid (n, 3: from -1 to dims - 2 along each axis), rising with the cells' order."""
    return ((cells[:, 0] + 1) * dims[1] + cells[:, 1] + 1) * dims[2] + cells[:, 2] + 1


def _cells(keys: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """The cells of _cell_keys' numbers."""
    return np.stack([keys // (dims[1] * dims[2]) - 1, keys // dims[2] % dims[1] - 1, keys % dims[2] - 1], axis=1)


def _between(keys: np.ndarray, dims: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """`values` (a row per cell there is of a grid, the cells named by their sorted `keys`) at the places `at`
    (n, 3, in cells, a cell's middle at its whole number): between the middles of the up to 8 cells around each
    place, those there are (one at the least: the cell the place lies in). BETWEEN_AT_ONCE places at a time: eight
    cells' worth of numbers for every texel of a 4096 px texture at once is hundreds of MB."""
    # A grid of few cells has a table from a cell's key to its row (-1: no such cell); a fine one is searched.
    row = np.full(int(np.prod(dims)), -1, np.int32) if np.prod(dims) <= BETWEEN_TABLE else None
    if row is not None:
        row[keys] = np.arange(len(keys), dtype=np.int32)
    out = np.empty((len(at), values.shape[1]))
    for start in range(0, len(at), BETWEEN_AT_ONCE):
        places = at[start:start + BETWEEN_AT_ONCE]
        base = np.floor(places).astype(np.int64)
        t = places - base
        total = np.zeros(len(places))
        mixed = np.zeros((len(places), values.shape[1]))
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    want = _cell_keys(base + (a, b, c), dims)
                    if row is not None:
                        found = row[want]
                        there = found >= 0
                    else:
                        found = np.minimum(np.searchsorted(keys, want), len(keys) - 1)
                        there = keys[found] == want
                    weight = ((t[:, 0] if a else 1.0 - t[:, 0]) * (t[:, 1] if b else 1.0 - t[:, 1])
                              * (t[:, 2] if c else 1.0 - t[:, 2]) * there)
                    total += weight
                    mixed += weight[:, None] * values[found]
        out[start:start + BETWEEN_AT_ONCE] = mixed / total[:, None]
    return out


def _paintings_alone(own: np.ndarray, paint: np.ndarray, share: np.ndarray) -> np.ndarray:
    """The paintings' own colours (linear): the paint without the own texture's share of it, where they mix."""
    now = _linear(paint)
    mixed = np.flatnonzero((share > 0.0) & (share < 1.0))
    if mixed.size:
        s = share[mixed, None].astype(np.float64)
        now[mixed] = _linear(np.clip((paint[mixed] - s * own[mixed]) / (1.0 - s), 0.0, 255.0))
    return now


def _grid(points: np.ndarray, lo: np.ndarray, grain: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The surface in patches: the texels in cubes `grain` across, then in cubes twice as large, and so on up to
    one patch, the whole model -> per size (the patches' keys, their grid's dims, and the patch each texel - for
    the larger sizes: each patch of the size below - lies in)."""
    cells = np.floor((points - lo) / grain).astype(np.int64)
    grid = []
    while True:
        dims = cells.max(axis=0) + 3
        keys, into = np.unique(_cell_keys(cells, dims), return_inverse=True)
        grid.append((keys, dims, into))
        cells = _cells(keys, dims)
        if cells.max() <= 0:
            return grid
        cells = cells >> 1


def _added_up(grid: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
              sums: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The smallest patches' `sums` (a row each: the light to match, the light that is to match it (3 + 3), the
    texels those were read from, the texels there are) added up for every size -> per size (the patches' keys,
    their grid's dims, their sums)."""
    keys, dims, _ = grid[0]
    levels = [(keys, dims, sums)]
    for keys, dims, into in grid[1:]:
        sums = np.stack([np.bincount(into, sums[:, f], minlength=len(keys)) for f in range(sums.shape[1])], axis=1)
        levels.append((keys, dims, sums))
    return levels


def _gains(levels: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
           limit: tuple[float, float] = TONE_LIMIT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each smallest patch's change (_added_up's sums: the first three over the next three, per channel), worked
    down from the whole model: a patch read from enough of its texels has its own, one read from fewer mixes in the
    larger patch's around it, between that one's neighbours -> (the smallest patches' keys, their grid's dims, their
    gains, within `limit`)."""
    gain = above = None
    for keys, dims, sums in reversed(levels):
        mine = sums[:, :3] / np.maximum(sums[:, 3:6], 1e-12)
        if above is not None:
            sure = np.clip(sums[:, 6] / np.maximum(TONE_FULL * sums[:, 7], TONE_TEXELS), 0.0, 1.0)[:, None]
            mine = sure * mine + (1.0 - sure) * _between(*above, gain, (_cells(keys, dims) + 0.5) / 2.0 - 0.5)
        gain, above = np.clip(mine, *limit), (keys, dims)
    return (*above, gain)


def match_tone(points: np.ndarray, own: np.ndarray, paint: np.ndarray, share: np.ndarray, grain: float) -> np.ndarray:
    """The paint with the model's own texture's share of it retinted to the tone of the paintings near it on the
    model. points (n, 3); own, paint: (n, 3) uint8, the model's own colours and what the texture holds now; share
    (n,): how much of `paint` is still `own` (0: a painting whole, 1: nothing painted there).
    The change the paintings made is read from patches of the surface (_grid, _added_up, _gains): the own texture next to
    a painting takes the change that painting made right there - the two meet in one tone -, deeper into an
    unpainted part the change of ever more of the surroundings, and its own detail stays. Not read per colour of
    the own texture over the whole model: a shadow baked into it would take what the paintings made of that
    colour elsewhere."""
    shows = np.flatnonzero(share > 0.0)
    painted = np.clip(1.0 - share, 0.0, 1.0).astype(np.float64)
    if not shows.size or not painted.any():
        return paint
    lo = points.min(axis=0)
    grid = _grid(points, lo, grain)
    keys, _dims, patch = grid[0]
    shows = shows[np.argsort(patch[shows], kind="stable")]       # (patch by patch: the look-ups below in order)
    sums = np.stack([np.bincount(patch, painted * values[:, c], minlength=len(keys))
                     for values in (_paintings_alone(own, paint, share), _linear(own)) for c in range(3)]
                    + [np.bincount(patch, painted, minlength=len(keys)),
                       np.bincount(patch, minlength=len(keys)).astype(np.float64)], axis=1)
    mine = _between(*_gains(_added_up(grid, sums)), (points[shows] - lo) / grain - 0.5)
    retinted = _levels(_linear(own[shows]) * mine)
    out = paint.copy()
    out[shows] = np.clip(np.round(paint[shows] + share[shows, None] * (retinted - own[shows])), 0, 255)
    return out


# ---- a picture in the tone of another ------------------------------------------------------------------------------

def _colour_cells(colours: np.ndarray, bins: int) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Where each colour (n, 3; bytes) lies among `bins` cells a channel -> the cell below it per channel (n, 3) and
    per channel its weights for that cell and the next (a cell's middle is its colour)."""
    at = colours.astype(np.float32) * (bins / 256.0) - 0.5
    base = np.clip(np.floor(at).astype(np.int64), 0, bins - 2)
    t = np.clip(at - base, 0.0, 1.0)
    return base, [(1.0 - t[:, i], t[:, i]) for i in range(3)]


def _around(base: np.ndarray, along: list[tuple[np.ndarray, np.ndarray]], bins: int):
    """The 8 cells around each colour (_colour_cells): each cell's number and the colour's weight for it."""
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                yield (((base[:, 0] + i) * bins + base[:, 1] + j) * bins + base[:, 2] + k,
                       along[0][i] * along[1][j] * along[2][k])


def _comparable(a: np.ndarray, b: np.ndarray, lit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two pictures' light at the same texels (linear; n, 3) as the pictures are compared and matched. A channel
    nearly dark in both over the surface compared (its middle level among the `lit` pairs under AGREE_WEAK of the
    brightest channel's: the blue of a green model) holds no ratio between them: the few levels they differ by
    there are a large ratio, which says nothing of whether the two show one thing, nor of how that channel is to
    change. In its place stands the light of the other channels, in both pictures, so it is told apart and changed
    as that light is. Pictures with light in every channel are given back as they are."""
    level = np.maximum(np.median(a[lit], axis=0), np.median(b[lit], axis=0))
    weak = level < AGREE_WEAK * level.max()
    if not weak.any():
        return a, b
    light = np.where(weak, 0.0, LUMA)
    light /= light.sum()
    a, b = a.copy(), b.copy()
    a[:, weak], b[:, weak] = (a @ light)[:, None], (b @ light)[:, None]
    return a, b


def _same_things(ours: np.ndarray, theirs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The pairs that show one thing in both pictures -> (ours, theirs: linear, as compared (_comparable), and
    which of the pairs given they are), or None: too few (AGREE_PAIRS, or under half of those lit), or the
    pictures differ by more than a tone (AGREE_LIMIT). Left out: pairs too dark to compare, and those whose two
    colours are not one thing (AGREE_ALIKE)."""
    a, b = _linear(ours).astype(np.float64), _linear(theirs).astype(np.float64)
    lit = ((a @ LUMA) > DARK[1]) & ((b @ LUMA) > DARK[1])
    if np.count_nonzero(lit) < AGREE_PAIRS:
        return None
    a, b = _comparable(a, b, lit)
    apart = np.log((a + AGREE_FLOOR) / (b + AGREE_FLOOR))
    overall = np.median(apart[lit], axis=0)
    if (np.abs(overall) > np.log(AGREE_LIMIT[1])).any():
        return None
    alike = lit & (np.abs(apart - overall) < np.log(AGREE_ALIKE)).all(axis=1)
    if np.count_nonzero(alike) < max(AGREE_PAIRS, 0.5 * np.count_nonzero(lit)):
        return None
    return a[alike], b[alike], alike


def tone_table(theirs: np.ndarray, ours: np.ndarray) -> np.ndarray | None:
    """What brings a picture's colours to the tone of another's: (AGREE_BINS, ^, ^, 3) gains, per colour of the
    picture, read from pairs of colours of the same texels - theirs (n, 3; bytes): the picture's, ours: the
    other's. Per cell of their colour the sum of ours over the sum of theirs, each pair counted in the cells
    around its colour and the cells smoothed with their neighbours, so the gain changes evenly from colour to
    colour; a colour met in few pairs takes the change of all of them. A channel nearly dark on that surface
    changes as the light of the others does (_comparable). None when the pictures cannot be matched
    (_same_things)."""
    pairs = _same_things(ours, theirs)
    if pairs is None:
        return None
    a, b, alike = pairs
    bins = AGREE_BINS
    sums = np.zeros((bins ** 3, 7))                                 # ours (3), theirs (3), the pairs
    for cell, weight in _around(*_colour_cells(theirs[alike], bins), bins):
        for f, values in enumerate((*a.T, *b.T)):
            sums[:, f] += np.bincount(cell, weight * values, minlength=bins ** 3)
        sums[:, 6] += np.bincount(cell, weight, minlength=bins ** 3)
    sums = sums.reshape(bins, bins, bins, 7)
    for axis in range(3):                                           # neighbouring colours share what they met
        padded = np.pad(sums, [(1, 1) if i == axis else (0, 0) for i in range(4)])
        sums = sum(part * np.take(padded, np.arange(i, i + bins), axis=axis) for i, part in enumerate((0.25, 0.5, 0.25)))
    ours, theirs = a.sum(axis=0), b.sum(axis=0)
    everywhere = np.divide(ours, theirs, out=np.ones(3), where=theirs > 0)   # (no light to divide by: no change)
    sure = sums[..., 6:] / (sums[..., 6:] + AGREE_SUPPORT)
    gain = sure * sums[..., :3] / np.maximum(sums[..., 3:6], 1e-12) + (1.0 - sure) * everywhere
    return np.clip(gain, *AGREE_LIMIT).astype(np.float32)


def recolour(colours: np.ndarray, table: np.ndarray) -> np.ndarray:
    """The colours (n, 3; bytes) in the tone tone_table read: each times the gain of its colour, between the
    table's cells around it."""
    bins = table.shape[0]
    flat = table.reshape(-1, 3)
    gain = np.zeros(colours.shape, np.float32)
    for cell, weight in _around(*_colour_cells(colours, bins), bins):
        gain += weight.astype(np.float32)[:, None] * flat[cell]
    return retone(colours, gain)


def retone(colours: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """The colours (bytes), each times its gain (per channel) in linear light."""
    return to_bytes(_levels(_linear(colours) * gain))


def _medians(values: np.ndarray, group: np.ndarray, groups: int) -> np.ndarray:
    """Per group (0 .. groups - 1) the median of its `values` ((n, columns), each of the group `group` names), per
    column; 0 for a group without any."""
    ends = np.cumsum(np.bincount(group, minlength=groups))
    starts = ends - np.bincount(group, minlength=groups)
    some = ends > starts
    out = np.zeros((groups, values.shape[1]))
    for c in range(values.shape[1]):
        order = np.lexsort((values[:, c], group))
        out[some, c] = values[order[((starts + ends) // 2)[some]], c]
    return out


def tone_by_place(points: np.ndarray, theirs: np.ndarray, ours: np.ndarray, both: np.ndarray) -> np.ndarray | None:
    """Per texel of a picture (points: n, 3) the gains (n, 3) that bring its colour there (theirs; bytes) to the
    tone the pictures before it have at that place of the model (ours, where `both` show the texel). Read as
    match_tone reads the paintings' change, from patches of the surface (AGREE_PATCH): per patch the sum of ours
    over the sum of theirs, of the texels that differ as most of the patch's do; a patch with too few of those -
    the pictures share little of it, or show other things there - takes the larger one's around it, so a part this
    picture alone shows takes the change of the shared surface nearest to it, and the pictures meet in one tone.
    The pairs are compared as tone_table's are (_comparable). None with too little lit surface in common
    (AGREE_PAIRS), or no patch the two show alike."""
    a, b = _linear(ours[both]), _linear(theirs[both])
    lit = ((a @ LUMA) > DARK[1]) & ((b @ LUMA) > DARK[1])
    if np.count_nonzero(lit) < AGREE_PAIRS:
        return None
    a, b = (light[lit] for light in _comparable(a, b, lit))
    lo = points.min(axis=0)
    grain = float(np.ptp(points, axis=0).max()) * AGREE_PATCH
    grid = _grid(points, lo, grain)
    keys, dims, patch = grid[0]
    where = patch[both][lit]
    apart = np.log((a + AGREE_FLOOR) / (b + AGREE_FLOOR))
    alike = (np.abs(apart - _medians(apart, where, len(keys))[where]) < np.log(AGREE_ALIKE)).all(axis=1)
    # (a patch where under half of the lit texels differ alike shows other things in the two: not read, as
    # _same_things has it for the whole pictures)
    alike &= (np.bincount(where[alike], minlength=len(keys)) >= 0.5 * np.bincount(where, minlength=len(keys)))[where]
    if not alike.any():
        return None
    where = where[alike]
    sums = np.stack([np.bincount(where, values[alike, c], minlength=len(keys)) for values in (a, b) for c in range(3)]
                    + [np.bincount(where, minlength=len(keys)).astype(np.float64),
                       np.bincount(patch, minlength=len(keys)).astype(np.float64)], axis=1)
    gain = _gains(_added_up(grid, sums), AGREE_LIMIT)[2]
    return _between(keys, dims, gain, (points - lo) / grain - 0.5).astype(np.float32)
