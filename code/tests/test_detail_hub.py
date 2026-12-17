"""A model's detail surface, the hub's side: Pixal3D writes it beside the model's GLB (detail_path), the adapter puts it
in place and the record names it (mesh.detail), it is what the model's next refinement starts from (refine_detail),
it goes wherever its model goes (parked, picked again, made anew), and a model without one - made before them, the
artist's own import, one whose detail could not be written, one the brushes changed - works from its GLB as before.
The files' contents are the launchers' (detailfile.py, test_detailfile.py); here they are bytes that say whose they
are."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from typing import Any

from spellcast import projects
from spellcast.adapters import pixal3d
from spellcast.adapters.pixal3d import Pixal3DAdapter
from spellcast.projects import REFINED_KEPT, UNREFINED, ProjectStore, detail_of, model_detail
from test_refine_hub import IMPORTED, REFINED, Batch, a_prop, own_prop
from test_sculpt_hub import MODEL

DETAIL = detail_of(MODEL)                       # mesh/mesh.detail.npz


def made(store: ProjectStore, pid: str, folder: Path, *, refine: bool, detail: bytes | None, faces: int = 4_000_000,
         params: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pixal3D made the prop's model (a refinement where `refine`), and wrote `detail` beside it (None: none) - the
    adapter's own _request and _complete -> (the request's body, the prop)."""
    adapter, batch = Pixal3DAdapter(), Batch(store)
    prop = store.get_prop("P", pid)
    asked = {"refine": True, "refiner": "direct3d"} if refine else {"seed": 3}
    request = adapter._request(prop, {**asked, **(params or {})}, folder)
    request.partial.write_bytes(REFINED if refine else b"MADE-AGAIN")
    if detail is not None:
        Path(request.body["detail_path"]).write_bytes(detail)
    item = types.SimpleNamespace(prop=prop, prop_id=pid, prop_dir=folder)
    result = {"seconds": 500.0, "seed": request.body["seed"], "views": 1, "mode": "single",
              "resolution": request.body["resolution"], **({"detail_faces": faces} if detail is not None else {})}
    asyncio.run(adapter._complete(batch, item, request, result))
    assert not batch.failed, batch.failed
    return request.body, store.get_prop("P", pid)


def test_every_request_asks_for_the_detail_beside_the_partial_glb(tmp_path: Path) -> None:
    store, pid, folder = a_prop(tmp_path)
    request = Pixal3DAdapter()._request(store.get_prop("P", pid), {"seed": 3}, folder)
    assert request.body["detail_path"] == str(detail_of(request.partial).resolve())
    assert request.body["detail_path"].endswith(".partial.detail.npz") and "refine_detail" not in request.body


def test_a_model_made_with_its_detail_names_it_and_one_made_without_drops_the_one_before(tmp_path: Path) -> None:
    store, pid, folder = a_prop(tmp_path)
    assert model_detail(store.get_prop("P", pid)["mesh"]) is None, "a model from before details were kept"
    _, prop = made(store, pid, folder, refine=False, detail=b"D1")
    assert prop["mesh"]["detail"] == {"file": DETAIL, "faces": 4_000_000}
    assert (folder / DETAIL).read_bytes() == b"D1" and model_detail(prop["mesh"]) == DETAIL
    assert not list((folder / "mesh").glob("*.partial*")), "nothing half-written is left"
    # made again, and its detail could not be written (a full disk): none, and the one before is gone
    _, prop = made(store, pid, folder, refine=False, detail=None)
    assert prop["mesh"]["detail"] is None and not (folder / DETAIL).exists()
    assert (folder / MODEL).read_bytes() == b"MADE-AGAIN", "the model itself is made all the same"


def test_a_refinement_starts_from_the_detail_and_parks_it_with_the_model_it_refined(tmp_path: Path) -> None:
    store, pid, folder = a_prop(tmp_path)
    _, prop = made(store, pid, folder, refine=False, detail=b"ORIGINAL")
    body, prop = made(store, pid, folder, refine=True, detail=b"PASS-1")
    assert body["refine_detail"] == str((folder / DETAIL).resolve())          # (the original's, then)
    assert (folder / DETAIL).read_bytes() == b"PASS-1" and prop["mesh"]["detail"]["file"] == DETAIL
    assert (folder / "mesh" / detail_of(UNREFINED)).read_bytes() == b"ORIGINAL"
    assert prop["mesh"]["refined"]["before"]["detail"] == {"file": f"mesh/{detail_of(UNREFINED)}", "faces": 4_000_000}
    # the next refinement is asked from the detail of the prop's own model
    request = Pixal3DAdapter()._request(prop, {"refine": True, "refiner": "direct3d"}, folder)
    assert request.body["refine_detail"] == str((folder / DETAIL).resolve())
    body, prop = made(store, pid, folder, refine=True, detail=b"PASS-2")
    assert (folder / "mesh" / detail_of(REFINED_KEPT(1))).read_bytes() == b"PASS-1"
    assert prop["mesh"]["refined"]["kept"][0]["detail"]["file"] == f"mesh/{detail_of(REFINED_KEPT(1))}"
    # picked again: the detail comes back with its model, and the prop's own is parked with its own
    prop = store.use_refinement("P", pid, MODEL, 0)
    assert (folder / DETAIL).read_bytes() == b"ORIGINAL" and prop["mesh"]["detail"]["file"] == DETAIL
    assert (folder / "mesh" / detail_of(REFINED_KEPT(2))).read_bytes() == b"PASS-2"
    prop = store.use_refinement("P", pid, MODEL, 2)
    assert (folder / DETAIL).read_bytes() == b"PASS-2" and model_detail(prop["mesh"]) == DETAIL
    assert (folder / "mesh" / detail_of(UNREFINED)).read_bytes() == b"ORIGINAL"
    # a model made anew: every detail of the refinements goes with them
    _, prop = made(store, pid, folder, refine=False, detail=b"NEW")
    assert sorted(f.name for f in (folder / "mesh").iterdir()) == sorted([Path(MODEL).name, Path(DETAIL).name])


def test_a_refined_model_whose_detail_could_not_be_written_has_none_and_its_given_keeps_its_own(tmp_path: Path) -> None:
    store, pid, folder = a_prop(tmp_path)
    made(store, pid, folder, refine=False, detail=b"ORIGINAL")
    _, prop = made(store, pid, folder, refine=True, detail=None)
    assert prop["mesh"]["detail"] is None and not (folder / DETAIL).exists()
    assert (folder / "mesh" / detail_of(UNREFINED)).read_bytes() == b"ORIGINAL"
    request = Pixal3DAdapter()._request(prop, {"refine": True, "refiner": "direct3d"}, folder)
    assert "refine_detail" not in request.body, "the next refinement reads the GLB"
    prop = store.use_refinement("P", pid, MODEL, 0)
    assert model_detail(prop["mesh"]) == DETAIL and (folder / DETAIL).read_bytes() == b"ORIGINAL"


def test_a_model_from_before_details_were_kept_is_refined_from_its_glb_and_picked_without_one(tmp_path: Path) -> None:
    store, pid, folder = a_prop(tmp_path)                   # (its record names no detail)
    body, prop = made(store, pid, folder, refine=True, detail=b"PASS-1")
    assert "refine_detail" not in body and prop["mesh"]["refined"]["before"]["detail"] is None
    prop = store.use_refinement("P", pid, MODEL, 0)
    assert prop["mesh"]["detail"] is None and not (folder / DETAIL).exists()
    assert (folder / "mesh" / detail_of(REFINED_KEPT(1))).read_bytes() == b"PASS-1"
    # an entry parked before the records named details: picked, it has none
    entries = prop["mesh"]["refined"]["kept"]
    entries[0].pop("detail")
    with store._editing("P") as proj:
        projects._find_prop(proj, pid, copy_=False)["mesh"]["refined"]["kept"] = entries
    prop = store.use_refinement("P", pid, MODEL, 1)
    assert prop["mesh"]["detail"] is None


def test_a_sculpted_model_is_refined_from_its_glb_and_its_detail_comes_back_with_reset_shape(tmp_path: Path) -> None:
    import struct

    from test_sculpt_hub import TRIANGLE, UP, glb_bytes

    store, pid, folder = a_prop(tmp_path)
    made(store, pid, folder, refine=False, detail=b"D1")
    (folder / MODEL).write_bytes(glb_bytes(TRIANGLE, UP))
    moved = [value + 0.1 for value in TRIANGLE]
    prop = store.sculpt("P", pid, MODEL, struct.pack("<9f", *moved), struct.pack("<9f", *UP))
    assert model_detail(prop["mesh"]) is None and prop["mesh"]["detail"]["file"] == DETAIL
    request = Pixal3DAdapter()._request(prop, {"refine": True, "refiner": "direct3d"}, folder)
    assert "refine_detail" not in request.body
    prop = store.unsculpt("P", pid, MODEL)
    assert model_detail(prop["mesh"]) == DETAIL and (folder / DETAIL).read_bytes() == b"D1"


def test_an_import_has_no_detail_and_takes_away_the_one_of_the_model_before(tmp_path: Path) -> None:
    store, pid, folder = a_prop(tmp_path)
    made(store, pid, folder, refine=False, detail=b"D1")
    (folder / IMPORTED).write_bytes(b"OWN")
    prop = store.apply_stage_patch("P", pid, "mesh", {"glb": IMPORTED, "source": "mesh/import_001/a.obj",
                                                      "imported": {"materials": [], "warnings": []}})
    assert prop["mesh"]["detail"] is None and not (folder / DETAIL).exists()


def test_the_artists_own_model_is_refined_from_its_own_file_never_a_detail(tmp_path: Path) -> None:
    store, pid, folder = own_prop(tmp_path)
    store.apply_stage_patch("P", pid, "mesh", {"detail": {"file": "mesh/imported_001.detail.npz", "faces": 9}})
    (folder / "mesh" / "imported_001.detail.npz").write_bytes(b"X")
    request = Pixal3DAdapter()._request(store.get_prop("P", pid), {"refine": True, "refiner": "direct3d"}, folder)
    assert request.body.get("refine_imported") is True and "refine_detail" not in request.body


def test_a_detail_named_but_gone_is_not_asked_for(tmp_path: Path) -> None:
    store, pid, folder = a_prop(tmp_path)
    made(store, pid, folder, refine=False, detail=b"D1")
    (folder / DETAIL).unlink()
    request = Pixal3DAdapter()._request(store.get_prop("P", pid), {"refine": True, "refiner": "direct3d"}, folder)
    assert "refine_detail" not in request.body


def test_a_half_written_detail_of_an_earlier_run_is_cleared(tmp_path: Path) -> None:
    store, pid, folder = a_prop(tmp_path)
    stale = folder / "mesh" / "mesh.abcd1234.partial.detail.npz"
    stale.write_bytes(b"half")
    Pixal3DAdapter()._request(store.get_prop("P", pid), {"seed": 3}, folder)
    assert not stale.exists()
    assert pixal3d.detail_of is projects.detail_of
