"""launchers/detailfile.py (a model's detail surface on disk) and projects.detail_of (its name beside the GLB).

The codec needs numpy: its tests run in the pixal3d venv (or the imesh venv) and are skipped in the hub venv, which
checks that the module imports without numpy and the name helper.
    code\\venvs\\pixal3d\\Scripts\\python.exe -m pytest -p no:cacheprovider code\\tests\\test_detailfile.py -q
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

from spellcast import paths, projects

if str(paths.LAUNCHERS) not in sys.path:
    sys.path.insert(0, str(paths.LAUNCHERS))


def test_detail_of_names_the_file_beside_the_glb() -> None:
    assert projects.detail_of("mesh/mesh.glb") == "mesh/mesh.detail.npz"
    assert projects.detail_of("mesh/refined-2.glb") == "mesh/refined-2.detail.npz"
    assert projects.detail_of(projects.UNREFINED) == "unrefined.detail.npz"
    assert projects.detail_of(PurePosixPath("mesh/mesh.glb")) == PurePosixPath("mesh/mesh.detail.npz")
    assert projects.detail_of(Path("a") / "mesh" / "mesh.glb") == Path("a") / "mesh" / "mesh.detail.npz"


def test_model_detail_is_the_records_file_unless_sculpted() -> None:
    detail = {"file": "mesh/mesh.detail.npz", "faces": 4_000_000}
    assert projects.model_detail({"glb": "mesh/mesh.glb", "detail": detail}) == "mesh/mesh.detail.npz"
    assert projects.model_detail({"glb": "mesh/mesh.glb"}) is None                          # an older model
    assert projects.model_detail({"glb": "mesh/mesh.glb", "detail": None}) is None          # not written
    assert projects.model_detail({"glb": "mesh/mesh.glb", "detail": detail, "sculpted": 17}) is None


def test_the_module_imports_without_numpy() -> None:
    code = ("import sys; sys.modules['numpy'] = None; sys.path.insert(0, sys.argv[1]); import detailfile; "
            "print(detailfile.FORMAT)")
    out = subprocess.run([sys.executable, "-c", code, str(paths.LAUNCHERS)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "1"


try:
    import numpy as np
except ImportError:             # the hub venv: the codec's own tests are the other venvs'
    np = None

needs_numpy = pytest.mark.skipif(np is None, reason="numpy is in the pixal3d and imesh venvs, not the hub's")


def _surface(seed: int = 0, points: int = 3000, faces: int = 6000, scale: float = 0.5) -> tuple:
    rng = np.random.default_rng(seed)
    positions = (rng.random((points, 3)) - 0.5) * 2 * scale
    triangles = np.stack([rng.permutation(points)[:3] for _ in range(faces)])
    return positions, triangles


def _triangles_by_place(positions, faces) -> set:
    """Each triangle as its corners' places (rounded), its lowest-placed corner first and the winding kept."""
    out = set()
    for tri in faces:
        corners = [tuple(np.round(positions[i], 4)) for i in tri]
        k = corners.index(min(corners))
        out.add(tuple(corners[k:] + corners[:k]))
    return out


@needs_numpy
def test_round_trip_keeps_every_triangle_and_its_winding(tmp_path: Path) -> None:
    import detailfile

    positions, faces = _surface()
    path = tmp_path / "mesh.detail.npz"
    detailfile.write(path, positions, faces)
    got_positions, got_faces = detailfile.read(path)
    assert got_positions.dtype == np.float32 and got_faces.dtype == np.int32
    assert got_positions.shape == positions.shape and got_faces.shape == faces.shape
    assert detailfile.face_count(path) == len(faces)
    span = float((positions.max(0) - positions.min(0)).max())
    # each point read back is the original nearest it, within half a step (and float32's rounding)
    gap = np.linalg.norm(got_positions.astype(np.float64)[:, None, :] - positions[None], axis=2)
    nearest = gap.argmin(1)
    assert len(np.unique(nearest)) == len(positions)
    assert gap[np.arange(len(gap)), nearest].max() <= span / detailfile.STEPS
    # the same triangles, each wound as it was (a turn of its corners is the same triangle)
    def turned(t):
        k = int(np.argmin(t))
        return tuple(int(x) for x in (t[k], t[(k + 1) % 3], t[(k + 2) % 3]))

    assert sorted(turned(nearest[t]) for t in got_faces) == sorted(turned(t) for t in faces)


@needs_numpy
def test_winding_survives(tmp_path: Path) -> None:
    import detailfile

    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])          # a closed tetrahedron, outward
    detailfile.write(tmp_path / "t.detail.npz", positions, faces)
    p, f = detailfile.read(tmp_path / "t.detail.npz")

    def volume(v, t):
        v = v.astype(np.float64)
        return float(np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])).sum() / 6)

    assert volume(p, f) == pytest.approx(volume(positions, faces), rel=1e-4)
    assert _triangles_by_place(p.astype(np.float64), f) == _triangles_by_place(positions, faces)


@needs_numpy
def test_a_model_anywhere_and_any_size_keeps_its_precision(tmp_path: Path) -> None:
    import detailfile

    positions, faces = _surface(1, scale=40.0)
    positions += np.array([120.0, -3.0, 7.5])
    detailfile.write(tmp_path / "far.detail.npz", positions, faces)
    p, _ = detailfile.read(tmp_path / "far.detail.npz")
    span = float((positions.max(0) - positions.min(0)).max())
    assert np.abs(np.sort(p.astype(np.float64), axis=0) - np.sort(positions, axis=0)).max() <= span / 65535 + 1e-4


@needs_numpy
def test_a_failed_write_leaves_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import detailfile

    path = tmp_path / "mesh.detail.npz"
    detailfile.write(path, *_surface(2))
    before = path.read_bytes()

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "savez_compressed", full)
    with pytest.raises(OSError):
        detailfile.write(path, *_surface(3))
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.part"))


@needs_numpy
def test_a_damaged_file_is_refused_as_one_not_a_crash(tmp_path: Path) -> None:
    """A detail file cut short (a disk that filled before the rename could not make one, but a copy can), or with
    garbled bytes inside a member, raises DetailError from read (and from face_count where its info member is hit);
    a file that is not there stays an OSError."""
    import detailfile

    path = tmp_path / "mesh.detail.npz"
    detailfile.write(path, *_surface(4))
    whole = path.read_bytes()
    damaged = {"cut": whole[:len(whole) // 2], "garbled": whole[:200] + bytes(b ^ 0x5A for b in whole[200:2000])
               + whole[2000:], "empty": b"", "not a zip": b"PK\x03\x04" + b"\x00" * 64}
    for name, data in damaged.items():
        path.write_bytes(data)
        with pytest.raises(detailfile.DetailError):
            detailfile.read(path)
        if name != "garbled":           # (face_count reads the info member alone, which garbling elsewhere spares)
            with pytest.raises(detailfile.DetailError):
                detailfile.face_count(path)
    with pytest.raises(OSError):
        detailfile.read(tmp_path / "gone.detail.npz")


@needs_numpy
def test_other_files_are_refused(tmp_path: Path) -> None:
    import detailfile

    np.savez(tmp_path / "other.npz", vertices=np.zeros((3, 3)), faces=np.array([[0, 1, 2]]))
    with pytest.raises(detailfile.DetailError):
        detailfile.read(tmp_path / "other.npz")
    with pytest.raises(detailfile.DetailError):
        detailfile.write(tmp_path / "bad.detail.npz", np.zeros((3, 3)), np.array([[0, 1, 5]]))


@needs_numpy
def test_empty_surface(tmp_path: Path) -> None:
    import detailfile

    detailfile.write(tmp_path / "e.detail.npz", np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    p, f = detailfile.read(tmp_path / "e.detail.npz")
    assert p.shape == (0, 3) and f.shape == (0, 3)
