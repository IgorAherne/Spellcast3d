"""3D-Refine, the hub's side: a 3D job with the parameter "refine" asks Hi3D for its last passes over the prop's model
(adapters/pixal3d.py), every model is kept and the artist picks which is the prop's own (ProjectStore.use_refinement),
and "refine" is a stage of the page, not of the hub."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import struct
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from spellcast import paths, projects
from spellcast.adapters import omnitexture, pixal3d
from spellcast.adapters.base import StageError
from spellcast.adapters.pixal3d import REFINE_NO_FRONT, REFINE_NO_MODEL, REFINE_OLDER_PICTURE, Pixal3DAdapter
from spellcast.projects import (DEFAULT_DETAIL, DEFAULT_REFINE, DEFAULT_REFINE_FACES, DEFAULT_REFINE_UNSEEN, DEFAULT_REFINER,
                                DIRECT3D_STAGES, DIRECT3D_WAYS, MADE_AGAIN, REFINE_FACES_MAX, REFINE_FACES_MIN,
                                REFINE_PASSES,REFINE_UNSEEN, REFINED_KEPT, UNREFINED, UNREFINED_UNSCULPTED,
                                UNSCULPTED,
                                ProjectError, ProjectStore, direct3d_stages, mesh_grid, mesh_source, parked,
                                refine_choices, refine_passes, refined_by, refined_models, refined_unseen, refinements)
from spellcast.server import MODEL_STAGES
from test_core import PNG
from test_sculpt_hub import MODEL, TRIANGLE, UP, glb_bytes, hub  # noqa: F401  (the fixture)

MADE = glb_bytes(TRIANGLE, UP, extra=b"AS-IT-WAS-MADE")
REFINED = glb_bytes(TRIANGLE, UP, extra=b"REFINED-BY-HI3D")


def a_prop(tmp_path: Path, **mesh: Any) -> tuple[ProjectStore, str, Path]:
    """A prop with a picture and a 3D model made here from it."""
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    pid = store.add_prop("P", "Castle")["id"]
    store.add_images("P", pid, [(PNG, "front.png")])
    folder = store.prop_dir("P", pid)
    (folder / "mesh").mkdir(parents=True, exist_ok=True)
    (folder / MODEL).write_bytes(MADE)
    store.apply_stage_patch("P", pid, "mesh", {"glb": MODEL, "geometry": "pixal3d", "textured": True,
                                               "source": mesh_source(store.get_prop("P", pid)["images"]),
                                               "stats": {"seconds": 200.0, "seed": 77, "views": 1, "mode": "single"},
                                               **mesh})
    return store, pid, folder


IMPORTED = "mesh/imported_001.glb"
OWN = glb_bytes(TRIANGLE, UP, extra=b"THE-ARTISTS-OWN")


def own_prop(tmp_path: Path, maps: list[dict[str, Any]] | None = None, front: bool = True) -> tuple[ProjectStore, str, Path]:
    """A prop whose 3D model is the artist's own, imported (with a picture of its own sliced into views as well, which
    a refinement never goes by), and - `front` - a Front picture given in the slot 3D-Refine and Omni-Texture share."""
    store, pid, folder = a_prop(tmp_path)
    picture = store.get_prop("P", pid)["images"]["chosen"]
    store.set_views("P", pid, [{"view": "front", "src": picture, "rect": None},
                               {"view": "back", "src": picture, "rect": None}])
    (folder / IMPORTED).write_bytes(OWN)
    (folder / MODEL).unlink()
    store.apply_stage_patch("P", pid, "mesh", {
        "glb": IMPORTED, "source": "mesh/import_001/dragon.obj", "stats": {"seconds": 0.5, "vertices": 3, "faces": 1},
        "imported": {"materials": [{"name": "default", "maps": maps or []}], "warnings": []}})
    if front:
        store.give_omnitexture_example("P", pid, "front", PNG)
    return store, pid, folder


def test_refine_is_a_stage_of_the_page_whose_work_is_the_3d_stages(tmp_path: Path) -> None:
    assert "refine" in paths.PAGE_STAGES and "refine" not in paths.STAGE_TOOLS and "refine" not in dict(paths.STAGES)
    assert paths.PAGE_STAGES.index("refine") == paths.PAGE_STAGES.index("mesh") + 1
    assert paths.SKIPPABLE_STAGES[0] == "refine"
    store, _pid, _folder = a_prop(tmp_path)
    # the page may stand in it: a project saved there opens there
    store.patch_project("P", {"ui": {"stage": "refine"}})
    assert ProjectStore(tmp_path / "projects").get_project("P")["ui"]["stage"] == "refine"
    adapter = Pixal3DAdapter()
    adapter.check_settings("mesh", {"refine": True})
    for wrong in (False, 1, 2, "yes", [1536]):
        with pytest.raises(StageError, match="either refines"):
            adapter.check_settings("mesh", {"refine": wrong})


def test_the_passes_are_the_props_own_and_begin_at_the_grid_its_model_was_made_at(tmp_path: Path) -> None:
    """mesh.settings.refine_passes, each pass named by the grid it ends at; the artist picks one pass, at 1024 or 1536
    (refining again goes through it once more). Unset: one pass at the model's own grid, so a model made at 1024 stays
    at 1024. A model made at 1536 is never taken back to 1024, whatever was picked; two passes picked before count as
    none."""
    store, pid, folder = a_prop(tmp_path)

    def made_at(resolution: int | None, quality: int = 1536, picked: list[int] | None = None) -> dict[str, Any]:
        stats = {"seed": 77} if resolution is None else {"seed": 77, "resolution": resolution}
        return {"glb": MODEL, "stats": stats, "settings": {"resolution": quality, "refine_passes": picked}}

    assert [mesh_grid(made_at(r)) for r in (1024, 1536, 1280, None)] == [1024, 1536, 1536, 1536]
    assert mesh_grid(made_at(None, quality=1024)) == 1024, "a model from before its grid was noted: its prop's Quality"
    assert refine_passes(made_at(1024)) == (1024,) and refine_passes(made_at(1536)) == (1536,)
    for picked in ((1024,), (1536,)):
        assert refine_passes(made_at(1024, picked=list(picked))) == picked
        assert refine_passes(made_at(1536, picked=list(picked))) == (1536,)
    for picked in ([512], [1024, 1536], [1536, 1536]):
        assert refine_passes(made_at(1024, picked=picked)) == (1024,), picked
    # saved by the page, checked, the prop's alone
    picked = store.patch_prop("P", pid, {"mesh": {"settings": {"refine_passes": [1536]}}})
    assert picked["mesh"]["settings"]["refine_passes"] == [1536]
    assert store.add_prop("P", "Next")["mesh"]["settings"]["refine_passes"] is None
    for wrong in ([1536, 1024], [2048], 1536, [1024, 1536, 1536]):
        with pytest.raises(ProjectError, match="no passes 3D-Refine knows"):
            store.patch_prop("P", pid, {"mesh": {"settings": {"refine_passes": wrong}}})
    # the request: the prop's pass, its grid as its quality
    adapter = Pixal3DAdapter()
    body = adapter._request(store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body
    assert (body["refine_passes"], body["resolution"]) == ([1536], 1536)
    small = store.apply_stage_patch("P", pid, "mesh", {"glb": MODEL, "source": store.get_prop("P", pid)["mesh"]["source"],
                                                       "stats": {"seed": 77, "resolution": 1024}})
    store.patch_prop("P", pid, {"mesh": {"settings": {"refine_passes": None}}})
    body = adapter._request(store.get_prop("P", pid), {"refine": True, "refiner": "hi3d", "resolution": 1536}, folder).body
    assert (body["refine_passes"], body["resolution"]) == ([1024], 1024), small["mesh"]["stats"]


def test_a_refining_request_names_the_model_and_keeps_what_it_was_made_with(tmp_path: Path) -> None:
    store, pid, folder = a_prop(tmp_path)
    adapter = Pixal3DAdapter()
    prop = store.get_prop("P", pid)
    plain = adapter._request(prop, {"seed": 5, "resolution": 1024}, folder).body
    assert "refine_from" not in plain and plain["geometry"] == "pixal3d" and plain["resolution"] == 1024
    asked = adapter._request(prop, {"seed": 5, "resolution": 1024, "refine": True, "refiner": "hi3d", "textured": True}, folder)
    body = asked.body
    assert body["refine_from"] == str((folder / MODEL).resolve()) and body["refine_passes"] == [1536]
    assert (body["geometry"], body["resolution"], body["textured"]) == ("hi3d", 1536, True)
    assert body["seed"] == 77, "the model's own seed: its texture is drawn as before"
    assert Path(body["out_path"]) != folder / MODEL, "the model stays until the refined one is complete"
    # a model that has no texture gets one when its refinement is asked for with it ("Textures now: YES"): the
    # prop's pictures paint it, whatever the model refined has; a model that knows no seed takes the job's
    bare = store.apply_stage_patch("P", pid, "mesh", {"glb": MODEL, "textured": False, "stats": {"seed": None}})
    body = adapter._request(bare, {"seed": 5, "refine": True, "refiner": "hi3d"}, folder).body
    assert (body["textured"], body["seed"], body["refine_passes"]) == (True, 5, [1536])
    assert adapter._request(bare, {"refine": True, "refiner": "hi3d", "textured": False}, folder).body["textured"] is False
    # the job asks for the shape alone ("Skip Textures"): a textured model is refined without its texture
    body = adapter._request(prop, {"refine": True, "refiner": "hi3d", "textured": False}, folder).body
    assert body["textured"] is False and body["refine_passes"] == [1536]
    # nothing to refine
    (folder / MODEL).unlink()
    with pytest.raises(StageError) as said:
        adapter._request(store.apply_stage_patch("P", pid, "mesh", {"glb": MODEL}), {"refine": True, "refiner": "hi3d"}, folder)
    assert str(said.value) == REFINE_NO_MODEL


class Batch:
    """What the adapter's _complete asks of a batch: the prop's patch into the store, or why it failed."""

    def __init__(self, store: ProjectStore) -> None:
        self.store, self.failed = store, []

    async def finish(self, prop_id: str, patch: dict[str, Any]) -> None:
        self.store.apply_stage_patch("P", prop_id, "mesh", patch)

    def fail(self, prop_id: str, words: str) -> None:
        self.failed.append(words)

    def update(self, *said: Any) -> None:
        pass


def refined_once(store: ProjectStore, pid: str, folder: Path, passes: list[int] | None = None, textured: bool = True,
                 saved: bool = True, monkeypatch: pytest.MonkeyPatch | None = None,
                 said: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pixal3D has saved a refined model: the adapter's own _complete puts it in the model's place -> the prop.
    passes: the prop's pick (None: its model's own grid). saved False: the model's file cannot be replaced just then
    (another program holds it). said: what Pixal3D's result says beside its usual keys."""
    adapter, batch = Pixal3DAdapter(), Batch(store)
    prop = store.patch_prop("P", pid, {"mesh": {"settings": {"refine_passes": passes}}})
    request = adapter._request(prop, {"refine": True, "refiner": "hi3d", "textured": textured}, folder)
    request.partial.write_bytes(REFINED + bytes([len(request.body["refine_passes"])]))
    if not saved:
        assert monkeypatch is not None

        def held(*args: Any, **kwargs: Any) -> None:
            raise PermissionError(13, "used by another process")

        monkeypatch.setattr(pixal3d.os, "replace", held)
    item = types.SimpleNamespace(prop=prop, prop_id=pid, prop_dir=folder)
    result = {"seconds": 500.0, "seed": request.body["seed"], "views": 1, "mode": "single", "textured": textured,
              "resolution": request.body["resolution"], **(said or {})}
    asyncio.run(adapter._complete(batch, item, request, result))
    if not saved:
        monkeypatch.undo()
        request.partial.unlink()
        assert batch.failed and "open in another program" in batch.failed[0]
    else:
        assert not batch.failed, batch.failed
    return store.get_prop("P", pid)



def test_the_refined_model_takes_the_models_place_and_the_models_before_it_are_kept(tmp_path: Path) -> None:
    store, pid, folder = a_prop(tmp_path)
    store.apply_stage_patch("P", pid, "retopo", {"obj": "retopo/mesh.obj", "stats": {"vertices": 2000}})
    as_made = {"stats": {"seconds": 200.0, "seed": 77, "views": 1, "mode": "single"}, "geometry": "pixal3d",
               "textured": True, "source": store.get_prop("P", pid)["images"]["chosen"], "unsculpted": None,
               "detail": None}
    mesh = refined_once(store, pid, folder)["mesh"]
    assert mesh["glb"] == MODEL and (folder / MODEL).read_bytes() == REFINED + b"\x01"
    assert (folder / "mesh" / UNREFINED).read_bytes() == MADE and mesh["unrefined"] == f"mesh/{UNREFINED}"
    assert mesh["geometry"] == "pixal3d", "the model stays the one its geometry made"
    assert mesh["refined"] == {"passes": [1536], "sides": ["front"], "refiners": ["hi3d"], "unseen": ["keep"],
                               "kept": [None], "current": 1, "before": as_made}
    assert (mesh["stats"]["seconds"], mesh["stats"]["resolution"]) == (500.0, 1536)
    assert store.get_prop("P", pid)["retopo"]["stale"] is True, "what was made from the model is of an older one"
    assert (refined_models(mesh), refinements(mesh)[1]) == ([MODEL], 1)
    # refined once more: its pass follows the first one, the original stays the model before the first time, and
    # the model the first refinement made is kept as that refinement's, with what the record said of it
    first, said = (folder / MODEL).read_bytes(), {key: mesh.get(key) for key in as_made}
    mesh = refined_once(store, pid, folder, passes=[1536])["mesh"]
    assert mesh["refined"]["passes"] == [1536, 1536] and mesh["refined"]["before"] == as_made
    assert (folder / "mesh" / UNREFINED).read_bytes() == MADE
    assert mesh["refined"]["kept"] == [{"glb": f"mesh/{REFINED_KEPT(1)}", **said}, None]
    assert (folder / "mesh" / REFINED_KEPT(1)).read_bytes() == first
    (folder / MODEL).write_bytes(REFINED + b"the second")
    mesh = refined_once(store, pid, folder, passes=[1536])["mesh"]
    assert refined_models(mesh) == [f"mesh/{REFINED_KEPT(1)}", f"mesh/{REFINED_KEPT(2)}", MODEL]
    assert (folder / "mesh" / REFINED_KEPT(2)).read_bytes() == REFINED + b"the second" and refinements(mesh)[1] == 3
    # a model made anew: nothing of the refinements is its
    (folder / MODEL).write_bytes(MADE)
    fresh = store.apply_stage_patch("P", pid, "mesh", {"glb": MODEL, "geometry": "pixal3d", "stats": {"seed": 1}})["mesh"]
    assert fresh.get("refined") is None and fresh.get("unrefined") is None and refined_models(fresh) == []
    assert sorted(f.name for f in (folder / "mesh").iterdir()) == [Path(MODEL).name]



def test_the_models_of_the_refinements_are_those_kept_and_the_props_own(tmp_path: Path) -> None:
    """projects.refinements / refined_models: one model a pass; the prop's own is mesh.glb, the others their parked
    files where kept. A record from before the artist could pick one has its last pass's model as the prop's own; one
    from before the models were kept has none of the others; an entry that names another file names none."""
    mesh = lambda **refined: {"glb": MODEL, "refined": refined}     # noqa: E731
    both = lambda m: (refined_models(m), refinements(m)[1])         # noqa: E731
    assert both({"glb": MODEL}) == ([], 0) and both({"glb": None, "refined": {"passes": [1536]}}) == ([], 0)
    assert both(mesh(passes=[1536])) == ([MODEL], 1)
    assert both(mesh(passes=[1536, 1536, 1024])) == ([None, None, MODEL], 3), "before they were kept"
    assert both(mesh(passes=[1536] * 3, kept=[None, "mesh/refined-2.glb"])) == ([None, "mesh/refined-2.glb", MODEL], 3)
    for wrong in ("mesh/mesh.glb", "../refined-1.glb", "mesh/refined-1.glb/x", "images/refined-1.glb", 7,
                  {"glb": "mesh/unrefined.glb"}, {"stats": {}}):
        assert both(mesh(passes=[1536] * 2, kept=[wrong])) == ([None, MODEL], 2), wrong
    # the artist picked one: the others are the files parked, each with its record
    kept = [{"glb": "mesh/refined-1.glb", "textured": True}, {"glb": "mesh/refined-2.glb"}, {"glb": "mesh/refined-3.glb"}]
    assert both(mesh(passes=[1536] * 3, kept=kept, current=2)) == (["mesh/refined-1.glb", MODEL, "mesh/refined-3.glb"], 2)
    assert both(mesh(passes=[1536] * 3, kept=kept, current=0)) == ([k["glb"] for k in kept], 0), "the original"
    assert both(mesh(passes=[1536] * 3, kept=kept, current=9))[1] == 3 and both(mesh(passes=[1536] * 3, kept=kept, current=-1))[1] == 0
    assert (parked(0), parked(2)) == (UNREFINED, REFINED_KEPT(2))



def test_the_artist_picks_which_of_the_kept_models_is_the_props_own(tmp_path: Path) -> None:
    """ProjectStore.use_refinement: the model picked takes mesh.glb, the one that was the prop's own is parked under its
    own name, each with what the record says of it - nothing is lost, any of them can be picked again -, and what was
    made from the prop's model is of an older one. A refinement then refines the model picked, and makes one more."""
    store, pid, folder = a_prop(tmp_path)
    mesh_dir = folder / "mesh"
    assert store.use_refinement("P", pid, MODEL, 0)["mesh"].get("refined") is None, "never refined: the original it is"
    with pytest.raises(ProjectError, match="not kept any more") as gone:
        store.use_refinement("P", pid, MODEL, 1)
    assert gone.value.status_code == 404
    # refined twice, the first time without its texture
    refined_once(store, pid, folder, textured=False)
    first = (folder / MODEL).read_bytes()
    (folder / MODEL).write_bytes(first + b"-1")
    first = (folder / MODEL).read_bytes()
    second = refined_once(store, pid, folder)["mesh"]
    assert (second["textured"], second["refined"]["kept"][0]["textured"], second["refined"]["before"]["textured"]) == (True, False, True)
    latest = (folder / MODEL).read_bytes()
    with pytest.raises(ProjectError) as said:
        store.use_refinement("P", pid, "mesh/another.glb", 0)
    assert str(said.value) == MADE_AGAIN and said.value.status_code == 409
    for wrong in (3, -1, "1", True, None):
        with pytest.raises(ProjectError, match="not kept any more"):
            store.use_refinement("P", pid, MODEL, wrong)
    store.apply_stage_patch("P", pid, "retopo", {"obj": "retopo/mesh.obj", "stats": {"vertices": 2000}})
    # the first refinement's model: it is the prop's, the second waits in its place
    used = store.use_refinement("P", pid, MODEL, 1)
    mesh = used["mesh"]
    assert (folder / MODEL).read_bytes() == first and (mesh_dir / REFINED_KEPT(2)).read_bytes() == latest
    assert not (mesh_dir / REFINED_KEPT(1)).exists() and (mesh_dir / UNREFINED).read_bytes() == MADE
    assert (mesh["textured"], refinements(mesh)[1], mesh["unrefined"]) == (False, 1, f"mesh/{UNREFINED}")
    assert refined_models(mesh) == [MODEL, f"mesh/{REFINED_KEPT(2)}"] and mesh["refined"]["kept"][1]["textured"] is True
    assert used["retopo"]["stale"] is True and "mesh" not in used["thumbs"], "made from the model that was the prop's"
    assert store.use_refinement("P", pid, MODEL, 1)["mesh"] == mesh, "picked already: nothing changes"
    # the original: the prop's again, both refinements kept
    mesh = store.use_refinement("P", pid, MODEL, 0)["mesh"]
    assert (folder / MODEL).read_bytes() == MADE and not (mesh_dir / UNREFINED).exists() and mesh["unrefined"] is None
    assert (mesh_dir / REFINED_KEPT(1)).read_bytes() == first and (mesh_dir / REFINED_KEPT(2)).read_bytes() == latest
    assert (mesh["stats"]["seconds"], mesh["geometry"], mesh["textured"], mesh["source"]) == (
        200.0, "pixal3d", True, store.get_prop("P", pid)["images"]["chosen"])
    assert (refined_models(mesh), refinements(mesh)[1]) == ([f"mesh/{REFINED_KEPT(1)}", f"mesh/{REFINED_KEPT(2)}"], 0)
    # refined from there: a third model, made from the original (read by its front, as a first refinement is)
    adapter = Pixal3DAdapter()
    assert adapter._request(store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body["refine_from"] == str((folder / MODEL).resolve())
    third = refined_once(store, pid, folder)["mesh"]
    assert (refined_models(third), refinements(third)[1]) == (
        [f"mesh/{REFINED_KEPT(1)}", f"mesh/{REFINED_KEPT(2)}", MODEL], 3)
    assert (mesh_dir / UNREFINED).read_bytes() == MADE and third["unrefined"] == f"mesh/{UNREFINED}"
    assert third["refined"]["sides"] == ["front", "front", "front"] and third["refined"]["before"]["stats"]["seconds"] == 200.0
    # ... and back to the latest one of before
    mesh = store.use_refinement("P", pid, MODEL, 2)["mesh"]
    assert (folder / MODEL).read_bytes() == latest and (mesh_dir / REFINED_KEPT(3)).is_file() and mesh["textured"] is True
    # a file another program holds: nothing moves, and the artist is told
    def held(source: Any, to: Any) -> None:
        raise PermissionError(13, "used by another process")

    before = {f.name: f.read_bytes() for f in mesh_dir.iterdir()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("spellcast.projects.os.replace", held)
        patch.setattr("spellcast.projects.time.sleep", lambda seconds: None)
        with pytest.raises(ProjectError, match="held by another program") as busy:
            store.use_refinement("P", pid, MODEL, 0)
    assert busy.value.status_code == 423 and {f.name: f.read_bytes() for f in mesh_dir.iterdir()} == before
    assert refinements(store.get_prop("P", pid)["mesh"])[1] == 2


def test_a_model_kept_before_its_record_was_is_picked_as_one_without_a_texture_of_its_own(tmp_path: Path) -> None:
    """A record from before the artist could pick a kept model: its last pass's model is the prop's own, a file kept of
    an earlier one comes without what the record said of it - picked, it counts as untextured (what Omni-Texture can
    always work from), and the model left is parked with its own record, as any."""
    store, pid, folder = a_prop(tmp_path)
    (folder / "mesh" / UNREFINED).write_bytes(MADE)
    (folder / "mesh" / REFINED_KEPT(2)).write_bytes(REFINED + b"-2")
    was = store.get_prop("P", pid)["mesh"]
    before = {"stats": was["stats"], "geometry": "pixal3d", "textured": True, "source": was["source"], "unsculpted": None,
              "detail": None}
    store.apply_stage_patch("P", pid, "mesh", {
        "glb": MODEL, "source": was["source"], "stats": {"seconds": 360.0, "seed": 77}, "unrefined": f"mesh/{UNREFINED}",
        "refined": {"passes": [1536] * 3, "sides": ["front", "back", "front"], "kept": [None, f"mesh/{REFINED_KEPT(2)}"],
                    "before": before}})
    mesh = store.get_prop("P", pid)["mesh"]
    assert (refined_models(mesh), refinements(mesh)[1]) == ([None, f"mesh/{REFINED_KEPT(2)}", MODEL], 3)
    with pytest.raises(ProjectError, match="not kept any more"):
        store.use_refinement("P", pid, MODEL, 1)
    second = store.use_refinement("P", pid, MODEL, 2)["mesh"]
    assert (folder / MODEL).read_bytes() == REFINED + b"-2" and second["textured"] is False
    assert second["refined"]["kept"] == [None, None, {"glb": f"mesh/{REFINED_KEPT(3)}", **{key: mesh.get(key) for key in before}}]
    assert (folder / "mesh" / REFINED_KEPT(3)).read_bytes() == MADE and second["refined"]["current"] == 2
    original = store.use_refinement("P", pid, MODEL, 0)["mesh"]
    assert (original["textured"], original["stats"]) == (True, was["stats"])
    assert store.use_refinement("P", pid, MODEL, 3)["mesh"]["stats"]["seconds"] == 360.0


def test_a_swap_that_fails_half_way_puts_the_props_model_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, pid, folder = a_prop(tmp_path)
    refined_once(store, pid, folder)
    real, calls = os.replace, []

    def second_fails(source: Any, to: Any) -> None:
        calls.append(Path(source).name)
        if len(calls) == 2:
            raise OSError(5, "the drive went")
        real(source, to)

    monkeypatch.setattr("spellcast.projects.os.replace", second_fails)
    with pytest.raises(ProjectError) as said:
        store.use_refinement("P", pid, MODEL, 0)
    monkeypatch.undo()
    assert said.value.status_code == 423 and calls == [Path(MODEL).name, UNREFINED, REFINED_KEPT(1)], "aside, then back"
    assert (folder / MODEL).read_bytes().startswith(REFINED) and (folder / "mesh" / UNREFINED).read_bytes() == MADE
    assert refinements(store.get_prop("P", pid)["mesh"])[1] == 1


def test_the_artists_own_model_is_refined_by_its_front_picture_and_a_drawing_of_it(tmp_path: Path) -> None:
    """An imported model has no picture it was made from: Hi3D reads its shape by the Front picture the artist gave
    (shape_picture; none given: no refinement), and Pixal3D draws the model for the texture (refine_imported, the
    model's file as that picture's source) - never the prop's own pictures. Its passes may be any, 1536 at first; a
    texture is made again where its import found a base colour map. Refined, it stays the artist's model - the import's
    record and source kept, the file refined kept as the original - and goes back to it."""
    adapter = Pixal3DAdapter()
    bare, bpid, bfolder = own_prop(tmp_path / "bare", front=False)
    with pytest.raises(StageError) as said:
        adapter._request(bare.get_prop("P", bpid), {"refine": True, "refiner": "hi3d"}, bfolder)
    assert str(said.value) == REFINE_NO_FRONT
    store, pid, folder = own_prop(tmp_path)
    body = adapter._request(store.get_prop("P", pid), {"seed": 5, "refine": True, "refiner": "hi3d"}, folder).body
    model = str((folder / IMPORTED).resolve())
    assert (body["image_path"], body["refine_from"], body["refine_imported"]) == (model, model, True)
    given = folder / store.get_prop("P", pid)["omnitexture"]["settings"]["examples"]["front"]
    assert body["shape_picture"] == str(given.resolve()) and given.read_bytes() == PNG
    assert (body["views"], body["views_dir"], body["refine_passes"], body["resolution"]) == (None, None, [1536], 1536)
    assert (body["textured"], body["seed"]) == (False, 5), "no map of its own: its shape alone, the job's seed"
    asked = launcher().BatchItem.model_validate({"id": pid, **body})       # what the 3D generator's route parses
    assert launcher().validate(asked) is None and asked.refine_imported is True
    store.patch_prop("P", pid, {"mesh": {"settings": {"refine_passes": [1024]}}})
    assert adapter._request(store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body["refine_passes"] == [1024]
    assert "refine_imported" not in adapter._request(store.get_prop("P", pid), {"seed": 5}, folder).body
    textured, tpid, tfolder = own_prop(tmp_path / "t", maps=[{"key": "m0", "role": "basecolor"}])
    assert adapter._request(textured.get_prop("P", tpid), {"refine": True, "refiner": "hi3d"}, tfolder).body["textured"] is True
    # drawn from the front alone, or from the four sides where the artist chose that for the prop (never inherited)
    assert body["refine_all_round"] is False and textured.get_prop("P", tpid)["mesh"]["settings"]["refine_all_round"] is False
    chosen = textured.patch_prop("P", tpid, {"mesh": {"settings": {"refine_all_round": True}}})
    assert adapter._request(chosen, {**chosen["mesh"]["settings"], "refine": True, "refiner": "hi3d"}, tfolder).body["refine_all_round"] is True
    assert textured.add_prop("P", "Next")["mesh"]["settings"]["refine_all_round"] is False
    with pytest.raises(ProjectError, match="front or from all four sides"):
        textured.patch_prop("P", tpid, {"mesh": {"settings": {"refine_all_round": "yes"}}})
    assert adapter._request(textured.get_prop("P", tpid), {"refine": True, "refiner": "hi3d", "textured": False}, tfolder).body["textured"] is False
    # refined: the artist's model still, its original the file that was refined
    store.patch_prop("P", pid, {"mesh": {"settings": {"refine_passes": None}}})
    was = store.get_prop("P", pid)["mesh"]
    mesh = refined_once(store, pid, folder, textured=False)["mesh"]
    assert mesh["glb"] == MODEL and (folder / MODEL).read_bytes().startswith(REFINED)
    assert (folder / "mesh" / UNREFINED).read_bytes() == OWN
    assert (mesh["imported"], mesh["source"], mesh["refined"]["passes"]) == (was["imported"], was["source"], [1536])
    again = adapter._request(store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body
    assert again["refine_imported"] is True and again["refine_from"] == str((folder / MODEL).resolve())
    # the artist's model as imported, picked again: with its record; a refinement of it draws it by its own maps
    back = store.use_refinement("P", pid, MODEL, 0)["mesh"]
    assert (folder / MODEL).read_bytes() == OWN and back["imported"] == was["imported"]
    assert (back["stats"], back["source"]) == (was["stats"], was["source"])


def test_a_front_picture_given_is_what_hi3d_reads_the_shape_of_a_model_made_here_by(tmp_path: Path) -> None:
    """A model made here is refined by its own picture until the artist gives another in the Front slot: then Hi3D
    reads the shape by that one, and the texture still by the prop's own (image_path stays it)."""
    store, pid, folder = a_prop(tmp_path)
    adapter = Pixal3DAdapter()
    body = adapter._request(store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body
    assert "shape_picture" not in body and "refine_imported" not in body
    own_picture = body["image_path"]
    store.give_omnitexture_example("P", pid, "front", PNG + b"another")
    body = adapter._request(store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body
    assert Path(body["shape_picture"]).read_bytes() == PNG + b"another" and body["image_path"] == own_picture
    assert "shape_picture" not in adapter._request(store.get_prop("P", pid), {"seed": 1}, folder).body, "3D alone: no"


def views_prop(tmp_path: Path) -> tuple[ProjectStore, str, Path]:
    """A prop with a 3D model made here from two views: its front, a picture of its own, and its back, a part of
    another (as Images slices a sheet); the framed views the model saw lie in mesh/views."""
    store, pid, folder = a_prop(tmp_path)
    front = store.get_prop("P", pid)["images"]["chosen"]
    sheet = store.add_images("P", pid, [(PNG + b"sheet", "sheet.png")])["images"]["candidates"][-1]
    store.select_image("P", pid, front)
    store.set_views("P", pid, [{"view": "front", "src": front, "rect": None},
                               {"view": "back", "src": sheet, "rect": [32, 0, 32, 32]}])
    (folder / "mesh" / "views").mkdir()
    for name in ("0_front.png", "1_back.png"):
        (folder / "mesh" / "views" / name).write_bytes(PNG)
    store.apply_stage_patch("P", pid, "mesh", {"glb": MODEL, "geometry": "pixal3d", "textured": True,
                                               "source": mesh_source(store.get_prop("P", pid)["images"]),
                                               "stats": {"seconds": 200.0, "seed": 77, "views": 2, "mode": "multi"}})
    return store, pid, folder


def test_a_model_refined_once_more_is_read_by_the_picture_of_its_back_then_by_its_front_again(tmp_path: Path) -> None:
    """Hi3D reads one picture, the model's front. A model that was refined by its front is refined by its back the next
    time, where the prop has a picture of it: the request names that picture - the part of it that shows the back, as
    Images has the view - and says it is the back's (shape_back: the 3D generator turns the model to face it). Then
    the front again. mesh.refined.sides notes each pass's; the texture's views are the prop's own either way."""
    store, pid, folder = views_prop(tmp_path)
    adapter = Pixal3DAdapter()
    sheet = next(v["src"] for v in store.get_prop("P", pid)["images"]["views"] if v["view"] == "back")
    shape = lambda: {key: value for key, value in adapter._request(      # noqa: E731
        store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body.items() if key.startswith("shape_")}
    assert pixal3d.back_picture(store.get_prop("P", pid), folder) == (folder / sheet, [32, 0, 32, 32])
    assert shape() == {}, "the first refinement: by the prop's own front"
    assert refined_once(store, pid, folder)["mesh"]["refined"]["sides"] == ["front"]
    by_back = {"shape_picture": str((folder / sheet).resolve()), "shape_rect": [32, 0, 32, 32], "shape_back": True}
    assert shape() == by_back
    body = adapter._request(store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body
    assert [view["azimuth"] for view in body["views"]] == [0, 180], "the texture is painted by the prop's views, as ever"
    asked = launcher().BatchItem.model_validate({"id": pid, **body})       # what the 3D generator's route parses
    assert launcher().validate(asked) is None
    assert launcher().refining(asked) == {"refine_passes": (1536,), "refine_from_back": True,
                                          "refine_keep_unseen": True}, "the front, unseen now, kept"
    refined = refined_once(store, pid, folder)["mesh"]["refined"]
    assert (refined["passes"], refined["sides"]) == ([1536, 1536], ["front", "back"])
    assert shape() == {}, "the third: its front again"
    assert refined_once(store, pid, folder)["mesh"]["refined"]["sides"] == ["front", "back", "front"]
    # a Back picture the artist gave is read in the place of the prop's own, all of it
    store.give_omnitexture_example("P", pid, "back", PNG + b"given")
    given = folder / store.get_prop("P", pid)["omnitexture"]["settings"]["examples"]["back"]
    assert shape() == {"shape_picture": str(given.resolve()), "shape_rect": None, "shape_back": True}
    # ... and a Front one given is not named at the back's turn (nor the back's at the front's)
    store.give_omnitexture_example("P", pid, "front", PNG + b"front")
    assert shape()["shape_picture"] == str(given.resolve())
    assert refined_once(store, pid, folder)["mesh"]["refined"]["sides"][-1] == "back"
    front = folder / store.get_prop("P", pid)["omnitexture"]["settings"]["examples"]["front"]
    assert shape() == {"shape_picture": str(front.resolve())}
    # the side goes by the model that is refined, the prop's own: the original by its front, the one a front pass made
    # by its back, the one a back pass made by its front
    sides = store.get_prop("P", pid)["mesh"]["refined"]["sides"]
    assert sides == ["front", "back", "front", "back"]
    for index, read in ((0, "front"), (1, "back"), (2, "front"), (3, "back"), (4, "front")):
        store.use_refinement("P", pid, MODEL, index)
        assert shape().get("shape_back", False) is (read == "back"), index


def test_without_a_picture_of_its_back_a_model_is_refined_by_its_front_every_time(tmp_path: Path) -> None:
    """One picture, no Back given: every refinement reads the front. A Back picture given later is read at the next
    refinement; a model refined before the sides were noted counts as refined by its front."""
    store, pid, folder = a_prop(tmp_path)
    adapter = Pixal3DAdapter()
    back = lambda: adapter._request(store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body.get("shape_back")  # noqa: E731
    assert pixal3d.back_picture(store.get_prop("P", pid), folder) is None
    refined_once(store, pid, folder)
    assert back() is None
    assert refined_once(store, pid, folder)["mesh"]["refined"]["sides"] == ["front", "front"]
    store.give_omnitexture_example("P", pid, "back", PNG + b"given")
    assert back() is True
    # a record of before the sides were noted
    old = store.get_prop("P", pid)["mesh"]["refined"]
    store.apply_stage_patch("P", pid, "mesh", {"refined": {"passes": old["passes"], "before": old["before"]}})
    assert "sides" not in store.get_prop("P", pid)["mesh"]["refined"] and back() is True
    assert refined_once(store, pid, folder)["mesh"]["refined"]["sides"] == ["front", "front", "back"]
    # the artist's own model: its Front picture is needed still, and a Back one given is read at its turn
    own, opid, ofolder = own_prop(tmp_path / "own")
    own.give_omnitexture_example("P", opid, "back", PNG + b"its back")
    first = adapter._request(own.get_prop("P", opid), {"refine": True, "refiner": "hi3d"}, ofolder).body
    assert "shape_back" not in first and Path(first["shape_picture"]).read_bytes() == PNG
    refined_once(own, opid, ofolder, textured=False)
    second = adapter._request(own.get_prop("P", opid), {"refine": True, "refiner": "hi3d"}, ofolder).body
    assert second["shape_back"] is True and Path(second["shape_picture"]).read_bytes() == PNG + b"its back"
    assert second["refine_imported"] is True


def front_only_prop(tmp_path: Path, sliced: bool = False) -> tuple[ProjectStore, str, Path]:
    """A prop with a Front and a Back view whose 3D model was made from the front view alone (the multi-view models
    missing): the framed front it saw lies in mesh/views. sliced: both views are parts of one sheet, else each is a
    picture of its own."""
    store, pid, folder = a_prop(tmp_path)
    front = store.get_prop("P", pid)["images"]["chosen"]
    other = store.add_images("P", pid, [(PNG + b"other", "other.png")])["images"]["candidates"][-1]
    if sliced:
        store.select_image("P", pid, other)
        views = [{"view": "front", "src": other, "rect": [0, 0, 32, 32]},
                 {"view": "back", "src": other, "rect": [32, 0, 32, 32]}]
    else:
        store.select_image("P", pid, front)
        views = [{"view": "front", "src": front, "rect": None}, {"view": "back", "src": other, "rect": None}]
    store.set_views("P", pid, views)
    (folder / "mesh" / "views").mkdir()
    (folder / "mesh" / "views" / "0_front.png").write_bytes(PNG)
    store.apply_stage_patch("P", pid, "mesh", {"source": mesh_source(store.get_prop("P", pid)["images"]),
                                               "stats": {"seconds": 200.0, "seed": 77, "views": 1, "mode": "single"}})
    assert projects.front_only(store.get_prop("P", pid))
    return store, pid, folder


def test_a_model_made_from_the_front_view_alone_is_refined_by_the_props_back_view_in_turn(tmp_path: Path) -> None:
    """A model made from the front view alone (projects.front_only) still has the prop's other views as the pictures
    of their sides: the Back slot shows the prop's back view, Hi3D reads the second refinement by it, and Omni-Texture
    is shown it as well."""
    store, pid, folder = front_only_prop(tmp_path)
    adapter = Pixal3DAdapter()
    back = next(v["src"] for v in store.get_prop("P", pid)["images"]["views"] if v["view"] == "back")
    shown = lambda: [(e["side"], e["path"], e["given"], e.get("rect"))     # noqa: E731
                     for e in omnitexture.examples_shown(folder, store.get_prop("P", pid))]
    assert shown() == [("front", "mesh/views/0_front.png", False, None), ("back", back, False, None)]
    assert omnitexture.pictures_of(folder, store.get_prop("P", pid)) == [("front", folder / "mesh" / "views" / "0_front.png"),
                                                                        ("back", folder / back)]
    assert pixal3d.back_picture(store.get_prop("P", pid), folder) == (folder / back, None)
    shape = lambda: {key: value for key, value in adapter._request(      # noqa: E731
        store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body.items() if key.startswith("shape_")}
    assert shape() == {}, "the first refinement: by the prop's own front"
    mesh = refined_once(store, pid, folder)["mesh"]
    assert mesh["refined"]["sides"] == ["front"] and projects.refine_side(mesh, True) == "back"
    assert shape() == {"shape_picture": str((folder / back).resolve()), "shape_rect": None, "shape_back": True}
    assert refined_once(store, pid, folder)["mesh"]["refined"]["sides"] == ["front", "back"]
    # a Back picture the artist gave wins over the prop's own
    store.give_omnitexture_example("P", pid, "back", PNG + b"given")
    given = store.get_prop("P", pid)["omnitexture"]["settings"]["examples"]["back"]
    assert shown()[1] == ("back", given, True, None)
    assert pixal3d.back_picture(store.get_prop("P", pid), folder) == (folder / given, None)


def test_the_back_view_of_a_sheet_reaches_the_refiner_and_omnitexture_as_its_slice(tmp_path: Path) -> None:
    """Views sliced out of one sheet: the Back slot shows the back's part of the sheet (its rect), Hi3D is sent the
    sheet and that part, and Omni-Texture is shown a cut-out copy of it, which its job has the worker make once."""
    store, pid, folder = front_only_prop(tmp_path, sliced=True)
    prop = store.get_prop("P", pid)
    sheet = prop["images"]["chosen"]
    assert omnitexture.examples_shown(folder, prop) == [
        {"side": "front", "path": "mesh/views/0_front.png", "given": False},
        {"side": "back", "path": sheet, "given": False, "rect": [32, 0, 32, 32]}]
    assert pixal3d.back_picture(prop, folder) == (folder / sheet, [32, 0, 32, 32])
    cut_out = folder / omnitexture.SLICES / f"{Path(sheet).stem}-32_0_32_32.png"
    assert omnitexture.pictures_of(folder, prop)[1] == ("back", cut_out)
    refined_once(store, pid, folder)
    body = Pixal3DAdapter()._request(store.get_prop("P", pid), {"refine": True, "refiner": "hi3d"}, folder).body
    assert (body["shape_picture"], body["shape_rect"], body["shape_back"]) == (str((folder / sheet).resolve()),
                                                                               [32, 0, 32, 32], True)

    class Line:
        def __init__(self) -> None:
            self.asked: list[dict[str, Any]] = []

        async def call(self, request: dict[str, Any]) -> dict[str, Any]:
            self.asked.append(request)
            Path(request["out"]).parent.mkdir(parents=True, exist_ok=True)
            Path(request["out"]).write_bytes(PNG)
            return {"picture": request["out"]}

    line = Line()
    asyncio.run(omnitexture.cut_slices(line, folder, prop))     # type: ignore[arg-type]
    assert line.asked == [{"cmd": "cut", "picture": str((folder / sheet).resolve()), "rect": [32, 0, 32, 32],
                           "out": str(cut_out)}]
    asyncio.run(omnitexture.cut_slices(line, folder, prop))     # type: ignore[arg-type]
    assert len(line.asked) == 1, "made once: kept while the sheet is not written again"
    os.utime(folder / sheet, ns=(cut_out.stat().st_mtime_ns + 10 ** 9,) * 2)
    asyncio.run(omnitexture.cut_slices(line, folder, prop))     # type: ignore[arg-type]
    assert len(line.asked) == 2, "the sheet written since: cut again"


def test_views_that_are_not_the_models_are_never_shown_for_it(tmp_path: Path) -> None:
    """Only the views a model made from the front alone was made from count: views changed since, a picture chosen
    that is none of theirs, the views an earlier model left in mesh/views, and the views of the artist's own model
    are never the pictures of its sides."""
    sides = lambda store, pid, folder: [(e["side"], e["path"])       # noqa: E731
                                        for e in omnitexture.examples_shown(folder, store.get_prop("P", pid))]
    front = ("front", "mesh/views/0_front.png")
    # an earlier model's back in mesh/views: the prop's own back view is shown, never that one
    store, pid, folder = front_only_prop(tmp_path / "earlier")
    (folder / "mesh" / "views" / "1_back.png").write_bytes(PNG + b"earlier")
    back = next(v["src"] for v in store.get_prop("P", pid)["images"]["views"] if v["view"] == "back")
    assert sides(store, pid, folder) == [front, ("back", back)]
    # views changed since the model was made: none of them
    store, pid, folder = front_only_prop(tmp_path / "changed")
    views = store.get_prop("P", pid)["images"]["views"]
    newer = store.add_images("P", pid, [(PNG + b"newer", "newer.png")])["images"]["candidates"][-1]
    store.select_image("P", pid, views[0]["src"])
    store.set_views("P", pid, [views[0], {"view": "back", "src": newer, "rect": None}])
    assert not projects.front_only(store.get_prop("P", pid)) and sides(store, pid, folder) == [front]
    # a picture chosen that is none of the views
    store, pid, folder = front_only_prop(tmp_path / "chosen")
    store.select_image("P", pid, store.add_images("P", pid, [(PNG + b"else", "else.png")])["images"]["candidates"][-1])
    assert not projects.front_only(store.get_prop("P", pid)) and sides(store, pid, folder) == [front]
    assert pixal3d.back_picture(store.get_prop("P", pid), folder) is None
    # the artist's own model: its Front picture given alone, the views of its picture never
    own, opid, ofolder = own_prop(tmp_path / "own")
    assert [side for side, _path in sides(own, opid, ofolder)] == ["front"]
    assert pixal3d.back_picture(own.get_prop("P", opid), ofolder) is None


def test_api_the_front_and_back_pictures_stay_while_a_3d_job_of_the_prop_waits_or_runs(
        hub: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    app, client, pid = hub
    url = f"/api/projects/Demo/props/{pid}/omnitexture/examples"
    monkeypatch.setattr(app.state.hub.jobs, "active_props", lambda project, stage: {pid} if stage == "mesh" else set())
    for side in ("front", "back"):      # (a refinement reads its shape by one of them)
        assert client.put(f"{url}/{side}", content=PNG).status_code == 409, side
        assert client.delete(f"{url}/{side}").status_code == 409, side
    assert client.put(f"{url}/left", content=PNG).status_code == 200, "Omni-Texture's other sides: no 3D job reads them"
    monkeypatch.setattr(app.state.hub.jobs, "active_props", lambda project, stage: set())
    assert client.put(f"{url}/front", content=PNG).status_code == 200
    assert client.put(f"{url}/back", content=PNG).status_code == 200


def test_a_model_of_an_older_picture_is_not_refined(tmp_path: Path) -> None:
    """Hi3D carves a model by its picture: with another picture chosen since, the model is made again first (as the
    3D stage says of it), and no refinement calls it up to date."""
    store, pid, folder = a_prop(tmp_path)
    store.add_images("P", pid, [(PNG, "another.png")])
    prop = store.get_prop("P", pid)
    newer = next(c for c in prop["images"]["candidates"] if c != prop["mesh"]["source"])
    prop = store.select_image("P", pid, newer)
    with pytest.raises(StageError) as said:
        Pixal3DAdapter()._request(prop, {"refine": 1}, folder)
    assert str(said.value) == REFINE_OLDER_PICTURE


def test_the_kept_original_is_the_records_never_a_file_left_behind(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """A refinement whose save failed leaves the copy of the model beside it and no word of it in the record. The
    model made again is another one: its refinement keeps THAT model, and a model made anew takes the stray file
    away whatever the record says."""
    store, pid, folder = a_prop(tmp_path)
    kept = folder / "mesh" / UNREFINED
    mesh = refined_once(store, pid, folder, saved=False, monkeypatch=monkeypatch)["mesh"]
    assert kept.read_bytes() == MADE and mesh.get("unrefined") is None and mesh.get("refined") is None
    again = MADE + b"-AGAIN"
    (folder / MODEL).write_bytes(again)
    kept.write_bytes(MADE)      # (as if the model made again had not taken it away)
    with store._editing("P") as project:
        next(p for p in project["props"] if p["id"] == pid)["mesh"]["stats"]["seed"] = 78
    refined_once(store, pid, folder)
    assert kept.read_bytes() == again, "the original of the model that was refined"
    store.apply_stage_patch("P", pid, "mesh", {"glb": MODEL, "geometry": "pixal3d", "stats": {"seed": 1}})
    assert not kept.exists()



def test_a_model_parked_keeps_what_the_brushes_did_and_its_shape_as_made(tmp_path: Path) -> None:
    """The brushes changed the refined model, then the artist picks the original: the refined model is parked as the
    brushes left it, its shape as made beside it under a name of its own - the original has the shape it was made
    with -, and picked again it is sculpted as it was, "Reset shape" and all."""
    store, pid, folder = a_prop(tmp_path)
    names = lambda: sorted(f.name for f in (folder / "mesh").iterdir())  # noqa: E731
    refined_once(store, pid, folder)
    shape = struct.pack("<9f", 0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1)
    store.sculpt("P", pid, MODEL, shape, shape)
    sculpted = (folder / MODEL).read_bytes()
    back = store.use_refinement("P", pid, MODEL, 0)["mesh"]
    assert back.get("sculpted") is None and back.get("unsculpted") is None and (folder / MODEL).read_bytes() == MADE
    assert names() == [Path(MODEL).name, "refined-1-unsculpted.glb", REFINED_KEPT(1)]
    assert (folder / "mesh" / REFINED_KEPT(1)).read_bytes() == sculpted
    again = store.use_refinement("P", pid, MODEL, 1)["mesh"]
    assert (folder / MODEL).read_bytes() == sculpted and isinstance(again["sculpted"], int)
    assert again["unsculpted"] == f"mesh/{UNSCULPTED}" and names() == [Path(MODEL).name, UNREFINED, UNSCULPTED]
    assert store.unsculpt("P", pid, MODEL)["mesh"].get("sculpted") is None
    assert (folder / MODEL).read_bytes() == REFINED + b"\x01", "the refined model's own shape as made"



def test_a_sculpted_model_refined_is_sculpted_again_with_its_shape_as_made_when_it_is_picked(tmp_path: Path) -> None:
    """The brushes changed the model before it was refined: the kept original is the sculpted model, and its shape as
    made stays with it, so that "Reset shape" works on the original once it is the prop's own again. So for a refined
    model that was sculpted and refined once more."""
    store, pid, folder = a_prop(tmp_path)
    shape = struct.pack("<9f", 0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1)
    store.sculpt("P", pid, MODEL, shape, shape)
    sculpted = (folder / MODEL).read_bytes()
    names = lambda: sorted(f.name for f in (folder / "mesh").iterdir())  # noqa: E731
    refined = refined_once(store, pid, folder)["mesh"]
    assert refined.get("sculpted") is None and refined.get("unsculpted") is None
    assert names() == [Path(MODEL).name, UNREFINED_UNSCULPTED, UNREFINED]
    assert (folder / "mesh" / UNREFINED).read_bytes() == sculpted
    assert (folder / "mesh" / UNREFINED_UNSCULPTED).read_bytes() == MADE
    # the refined model sculpted and refined once more: it is kept as the brushes left it, its shape as made with it
    store.sculpt("P", pid, MODEL, shape, shape)
    assert (folder / "mesh" / UNSCULPTED).read_bytes() == REFINED + b"\x01"
    sculpted_refined = (folder / MODEL).read_bytes()
    refined_once(store, pid, folder)
    assert names() == [Path(MODEL).name, "refined-1-unsculpted.glb", REFINED_KEPT(1), UNREFINED_UNSCULPTED, UNREFINED]
    assert (folder / "mesh" / REFINED_KEPT(1)).read_bytes() == sculpted_refined, "the first refinement as the brushes left it"
    assert (folder / "mesh" / "refined-1-unsculpted.glb").read_bytes() == REFINED + b"\x01"
    back = store.use_refinement("P", pid, MODEL, 0)["mesh"]
    assert (folder / MODEL).read_bytes() == sculpted and isinstance(back["sculpted"], int)
    assert back["unsculpted"] == f"mesh/{UNSCULPTED}"
    assert names() == [Path(MODEL).name, "refined-1-unsculpted.glb", REFINED_KEPT(1), REFINED_KEPT(2), UNSCULPTED]
    assert store.unsculpt("P", pid, MODEL)["mesh"].get("sculpted") is None and (folder / MODEL).read_bytes() == MADE
    # a model made anew takes everything that was kept with it
    store.sculpt("P", pid, MODEL, shape, shape)
    refined_once(store, pid, folder)
    store.apply_stage_patch("P", pid, "mesh", {"glb": MODEL, "geometry": "pixal3d", "stats": {"seed": 1}})
    assert names() == [Path(MODEL).name]


def test_a_hi3d_models_grid_is_its_requests_whatever_grid_its_texture_came_out_at(tmp_path: Path) -> None:
    """Hi3D reports its texture's grid, which this PC's memory may lower down to 1024; its mesh is always made at the
    request's. A model refined at 1536 stays a 1536 model: its tile offers no 1024, and it is refined at 1536 again."""
    store, pid, folder = a_prop(tmp_path, stats={"seed": 77, "resolution": 1536, "views": 1, "mode": "single"})
    adapter, batch = Pixal3DAdapter(), Batch(store)
    prop = store.get_prop("P", pid)
    request = adapter._request(prop, {"refine": True, "refiner": "hi3d"}, folder)
    request.partial.write_bytes(REFINED)
    item = types.SimpleNamespace(prop=prop, prop_id=pid, prop_dir=folder)
    asyncio.run(adapter._complete(batch, item, request, {"seconds": 500.0, "seed": 77, "views": 1, "mode": "single",
                                                         "resolution": 1024}))
    mesh = store.get_prop("P", pid)["mesh"]
    assert (mesh["stats"]["resolution"], mesh_grid(mesh), refine_choices(mesh), refine_passes(mesh)) == (
        1536, 1536, ((1536,),), (1536,))
    # Pixal3D's own model says the grid it came out at
    plain = adapter._request(prop, {}, folder)
    assert adapter._result(prop, plain, {"mode": "single", "resolution": 1024})["stats"]["resolution"] == 1024


def test_what_the_artist_is_told_when_a_refinement_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    refining = pixal3d._Request({"geometry": "hi3d", "resolution": 1536, "refine_from": "mesh.glb"}, Path(), Path(), None)
    making = pixal3d._Request({"geometry": "hi3d", "resolution": 1536}, Path(), Path(), None)
    # out of video memory: a refinement has no lower quality to offer
    assert "lower Quality" not in pixal3d._failure({"kind": "oom"}, refining)
    assert "lower Quality" in pixal3d._failure({"kind": "oom"}, making)
    # Hi3D's AI models not here (its code is): the refinement's own words
    monkeypatch.setattr(pixal3d.models, "hi3d_on_disk", lambda: False)
    monkeypatch.setattr(pixal3d.paths, "hi3d_code_here", lambda: True)
    missing = {"kind": "missing_file", "detail": "Hi3D's networks are not installed."}
    assert pixal3d._failure(missing, refining) == pixal3d.REFINE_NEEDS_HI3D != pixal3d._failure(missing, making)


def test_the_tick_beside_a_prop_is_a_setting_of_its_own_that_no_job_takes_for_the_passes(tmp_path: Path) -> None:
    """mesh.settings.refine_chosen: false at first, saved by the page, never inherited by the next prop - and not
    "refine", which a 3D job reads from the prop's settings under its own parameters."""
    store, pid, folder = a_prop(tmp_path)
    assert store.get_prop("P", pid)["mesh"]["settings"]["refine_chosen"] is False
    ticked = store.patch_prop("P", pid, {"mesh": {"settings": {"refine_chosen": True}}})
    assert ticked["mesh"]["settings"]["refine_chosen"] is True
    assert ProjectStore(tmp_path / "projects").get_prop("P", pid)["mesh"]["settings"]["refine_chosen"] is True
    with pytest.raises(ProjectError, match="chosen for 3D-Refine or not"):
        store.patch_prop("P", pid, {"mesh": {"settings": {"refine_chosen": "yes"}}})
    assert store.add_prop("P", "Next")["mesh"]["settings"]["refine_chosen"] is False
    # a job made of the ticked prop's settings alone makes its model; only the job's own "refine" refines it
    settings = store.get_prop("P", pid)["mesh"]["settings"]
    adapter = Pixal3DAdapter()
    adapter.check_settings("mesh", settings)
    assert "refine_from" not in adapter._request(store.get_prop("P", pid), dict(settings), folder).body



def test_api_another_kept_model_is_not_picked_under_a_job(hub: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    app, client, pid = hub
    store = app.state.hub.store
    folder = store.prop_dir("Demo", pid)
    (folder / "mesh").mkdir(parents=True, exist_ok=True)
    (folder / MODEL).write_bytes(REFINED)
    (folder / "mesh" / UNREFINED).write_bytes(MADE)
    store.apply_stage_patch("Demo", pid, "mesh", {"glb": MODEL, "unrefined": f"mesh/{UNREFINED}",
                                                  "refined": {"passes": [1536], "before": {"geometry": "pixal3d"}}})
    url = f"/api/projects/Demo/props/{pid}/mesh/refinement"
    files = [("files", ("chair.obj", b"v 0 0 0\n", "text/plain"))]
    for at_work in MODEL_STAGES:        # (a job that replaces the model or reads it)
        monkeypatch.setattr(app.state.hub.jobs, "active_props",
                            lambda project, stage, at_work=at_work: {pid} if stage == at_work else set())
        refused = client.post(url, params={"glb": MODEL, "use": 0})
        assert refused.status_code == 409 and refused.json()["detail"].endswith("Wait until that is done."), at_work
        assert (folder / MODEL).read_bytes() == REFINED
        # ... nor does another model of the artist's take its place meanwhile: the one before would go with its files
        again = client.post(f"/api/projects/Demo/props/{pid}/mesh/import", files=files)
        assert again.status_code == 409 and "being worked on" in again.json()["detail"], at_work
        converted = client.post(f"/api/projects/Demo/props/{pid}/mesh/reimport", json={"overrides": {}})
        assert converted.status_code == 409 and "being worked on" in converted.json()["detail"], at_work
    monkeypatch.setattr(app.state.hub.jobs, "active_props", lambda project, stage: set())
    done = client.post(url, params={"glb": MODEL, "use": 0})
    assert done.status_code == 200 and done.json()["mesh"]["refined"]["current"] == 0
    assert (folder / MODEL).read_bytes() == MADE and (folder / "mesh" / REFINED_KEPT(1)).read_bytes() == REFINED
    assert client.post(url, params={"glb": MODEL, "use": 1}).status_code == 200 and (folder / MODEL).read_bytes() == REFINED
    assert client.post(url, params={"glb": MODEL, "use": 2}).status_code == 404
    assert client.post(url, params={"glb": MODEL, "use": "the first"}).status_code == 422


# ---- the launcher ----------------------------------------------------------------------------------------

def launcher() -> Any:
    name = "pixal3d_server_for_refine"
    if name not in sys.modules:
        sys.path.insert(0, str(paths.LAUNCHERS))
        spec = importlib.util.spec_from_file_location(name, paths.LAUNCHERS / "pixal3d_server.py")
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_a_first_record_that_holds_only_the_number_of_its_passes_is_read_as_that_many() -> None:
    """The first refinement records said how many passes a model had, not which: read as that many at the model's
    grid, so the passes, their sides and the models kept line up, and the next refinement reads the Back picture."""
    block = {"settings": {}, "geometry": "pixal3d", "glb": "mesh/mesh.glb", "stats": {"resolution": 1536},
             "refined": {"passes": 2}}
    projects._normalize_mesh(block, {}, True)
    assert block["refined"]["passes"] == [1536, 1536]
    assert projects.refined_sides(block) == ["front", "front"] and projects.refine_side(block, True) == "back"
    after = projects.refined_after(block, (1536,), "back", "hi3d", "keep")
    assert (len(after["passes"]), after["sides"], len(after["kept"]), after["current"]) == (3, ["front", "front", "back"], 3, 3)
    assert after["unseen"] == ["redraw", "redraw", "keep"], "the passes from before the choice redrew the unseen side"


def test_the_launcher_and_the_hub_agree_on_a_refining_request() -> None:
    server = launcher()
    assert tuple(server.REFINE_PASSES) == REFINE_PASSES and tuple(server.DIRECT3D_STAGES) == DIRECT3D_STAGES
    model = "C:/projects/P/props/p_1/mesh/mesh.glb"
    asked = types.SimpleNamespace(refine_from=model, refine_passes=[1024, 1536], geometry="hi3d")
    assert server.refining(asked) == {"refine_passes": (1024, 1536)}
    assert server.refining(types.SimpleNamespace(refine_from=None, refine_passes=[], geometry="hi3d")) == {}
    by_stages = types.SimpleNamespace(refine_from=model, refine_passes=[], refine_stages=[1024, 1536],
                                      geometry="direct3d", shape_back=True)
    assert server.refining(by_stages) == {"refine_stages": (1024, 1536), "refine_from_back": True}
    # the model to refine is held to the hub's projects folder, as the pictures are
    root = Path("C:/projects").resolve()
    request = server.GenerateRequest(image_path=str(root / "a.png"), out_path=str(root / "a.glb"))
    assert server.outside_projects(request, root) is False
    assert server.outside_projects(request.model_copy(update={"refine_from": str(root / "P" / "mesh.glb")}), root) is False
    assert server.outside_projects(request.model_copy(update={"refine_from": "C:/elsewhere/mesh.glb"}), root) is True


def test_the_launcher_cuts_the_backs_picture_out_and_has_the_engine_turn_the_model_to_face_it(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """shape_cutout: the picture the request names, or the part of it (as a view's), cut out like any picture - a
    failure names the side. Only a request whose picture shows the back tells the engine so (refine_from_back, a field
    of the engine's own request), and it is another request than the same one read from the front."""
    server = launcher()
    opened: list[tuple[Any, ...]] = []

    class PropFailed(Exception):
        def __init__(self, detail: str, kind: str) -> None:
            super().__init__(detail)
            self.kind = kind

    def cut(px: Any, picture: Any, cutter: Any = None, keep: list[Any] | None = None) -> str:
        if picture == "EMPTY":
            raise server.pixal3d_mv.ViewProblem("no prop was found in it.")
        assert keep is not None
        keep.append(f"SQUARE OF {picture}")
        return "RGB"

    monkeypatch.setattr(server, "staged_module", lambda: types.SimpleNamespace(PropFailed=PropFailed))
    monkeypatch.setattr(server, "preprocess", cut)
    monkeypatch.setattr(server.pixal3d_mv, "open_crop",
                        lambda path, rect, azimuth=0: opened.append((path, rect, azimuth)) or Path(path).stem.upper())
    hooks = server.BatchHooks.__new__(server.BatchHooks)
    hooks.px = None
    asked = lambda picture, **more: types.SimpleNamespace(      # noqa: E731
        id="p_1", payload=types.SimpleNamespace(shape_picture=picture, **more))
    assert hooks.shape_cutout(asked("sheet.png", shape_rect=[32, 0, 32, 32], shape_back=True), None) == "SQUARE OF SHEET"
    assert hooks.shape_cutout(asked("front.png"), None) == "SQUARE OF FRONT", "a request that names the picture alone"
    assert opened == [("sheet.png", [32, 0, 32, 32], 180), ("front.png", None, 0)]
    for back, side in ((True, "Back"), (False, "Front")):
        with pytest.raises(PropFailed, match=f"^The {side} picture: no prop") as said:
            hooks.shape_cutout(asked("empty.png", shape_back=back), None)
        assert said.value.kind == "input"
    # what the engine is told, and takes
    spec = importlib.util.spec_from_file_location("staged_types_for_refine", paths.PIXAL3D_DIR / "pixal3d/staged/types.py")
    if spec is None or spec.loader is None or not Path(str(spec.origin)).is_file():
        pytest.skip("needs the 3D generator's code (code/pixal3d)")
    engine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engine         # (dataclasses looks the module up by its name)
    spec.loader.exec_module(engine)
    request = lambda **shape: types.SimpleNamespace(refine_from="m.glb", **shape)     # noqa: E731
    by_hi3d = {"geometry": "hi3d", "refine_passes": [1536]}
    told = [server.refining(request(shape_back=back, **by_hi3d)) for back in (True, False)]
    assert told == [{"refine_passes": (1536,), "refine_from_back": True}, {"refine_passes": (1536,)}]
    told.append(server.refining(request(shape_back=True, geometry="direct3d", refine_stages=[1024, 1536])))
    assert told[-1] == {"refine_stages": (1024, 1536), "refine_from_back": True}
    made = [engine.PropRequest(id="p_1", seed=1, resolution=1536, multi=False, sampler_params={}, **said) for said in told]
    assert [prop.refine_from_back for prop in made] == [True, False, True]


def test_the_launcher_draws_the_artists_own_model_and_puts_the_refined_one_back_in_its_place(tmp_path: Path) -> None:
    """refine_imported: only with a model to refine and no views; nothing is opened ahead for it (its picture is
    drawn); the camera is the rig's; the GLB's turn ends with the way out of the cube back to the model's own place."""
    server = launcher()
    import own_model

    root = Path("C:/projects").resolve()
    model = tmp_path / "own.glb"
    model.write_bytes(OWN)
    asked = server.GenerateRequest(image_path=str(model), out_path=str(tmp_path / "out.glb"), geometry="hi3d",
                                   resolution=1536, refine_from=str(model), refine_passes=[1536], refine_imported=True)
    assert server.validate(asked) is None
    assert "passes that end at" in server.validate(asked.model_copy(update={"refine_passes": [1024]}))
    for wrong in ({"refine_from": None, "refine_passes": []}, {"views": [server.ViewSpec(image_path=str(model))]}):
        assert "drawn for its picture" in server.validate(asked.model_copy(update=wrong))
    assert server.picture_openers(asked, False) == []
    # the front picture Hi3D reads the shape by: there, inside the projects, and part of what the result is made from
    front = tmp_path / "front-0a1b2c.png"
    front.write_bytes(PNG)
    with_front = asked.model_copy(update={"shape_picture": str(front)})
    assert server.validate(with_front) is None
    for wrong in ({"shape_picture": str(tmp_path / "gone.png")},
                  {"refine_from": None, "refine_passes": [], "refine_imported": False}):
        assert "picture a refined shape is read by" in server.validate(with_front.model_copy(update=wrong)), wrong
    # ... from its back, or by a part of it: only with the picture named
    of_back = with_front.model_copy(update={"shape_back": True, "shape_rect": [32, 0, 32, 32]})
    assert server.validate(of_back) is None
    for wrong in ({"shape_back": True}, {"shape_rect": [0, 0, 32, 32]}):
        assert "only with that picture named" in server.validate(asked.model_copy(update=wrong)), wrong
    assert server.outside_projects(with_front.model_copy(update={"image_path": str(root / "a.glb"),
        "out_path": str(root / "a.glb"), "refine_from": str(root / "a.glb"), "shape_picture": "C:/elsewhere/f.png"}), root)
    hooks = server.BatchHooks.__new__(server.BatchHooks)
    hooks.still_there = lambda req: None
    assert hooks.camera(types.SimpleNamespace(payload=asked), None, None) == own_model.CAMERA
    assert own_model.CAMERA["camera_angle_x"] == pytest.approx(0.3490658503988659)
    # the fingerprint knows a drawn picture from a refinement of a model made here
    plain = asked.model_copy(update={"refine_imported": False})
    # drawn from the front; from the four sides where the artist chose that, it has a texture and the multi-view
    # models are here
    assert server.drawn_all_round(asked, True) is False
    all_round = asked.model_copy(update={"refine_all_round": True})
    assert server.validate(all_round) is None
    assert [server.drawn_all_round(all_round, several) for several in (True, False)] == [True, False]
    assert server.drawn_all_round(all_round.model_copy(update={"textured": False}), True) is False
    assert "four sides" in server.validate(plain.model_copy(update={"refine_all_round": True}))
    samplers = {"ss": {}, "shape": {}, "tex": {}}
    assert server.fingerprint(asked, 1, False, samplers, 1) != server.fingerprint(plain, 1, False, samplers, 1)
    assert server.fingerprint(asked, 1, False, samplers, 1) != server.fingerprint(with_front, 1, False, samplers, 1)
    # ... and a shape read from its back from one read from its front, by one part of the picture from another
    read = [with_front, with_front.model_copy(update={"shape_back": True}), of_back,
            of_back.model_copy(update={"shape_rect": [0, 0, 32, 32]})]
    assert len({server.fingerprint(request, 1, False, samplers, 1) for request in read}) == len(read)
    assert server.outside_projects(asked.model_copy(update={"image_path": "C:/elsewhere/own.glb"}), root) is True
    # fitted into the cube, and from there back to its own place and size
    np = pytest.importorskip("numpy")
    centre, scale = own_model._frame(np.array([[1.0, 2.0, 3.0], [5.0, 2.5, 4.0], [3.0, 4.0, 3.5]]))
    assert list(centre) == [3.0, 3.0, 3.5] and scale == pytest.approx(0.9 / 4.0)
    turn = np.array(own_model.back_in_place(server.GLB_ROTATION, centre, scale))
    cube = (np.array([5.0, 2.5, 4.0]) - centre) * scale         # a point of the model, fitted into the cube
    decoded = np.linalg.inv(np.array(server.GLB_ROTATION, dtype=float)) @ np.append(cube, 1.0)   # as the engine has it
    assert np.allclose((turn @ decoded)[:3], [5.0, 2.5, 4.0]), "back at its own place and size"
    with pytest.raises(ValueError, match="no size"):
        own_model._frame(np.zeros((3, 3)))


def test_the_drawn_picture_shows_the_model_where_the_engine_projects_it_in_its_own_colours(tmp_path: Path) -> None:
    """own_model.read / draw on a square with a map red above and blue below: the map the right way up, the factor
    over it, the square's corners where the engine's front-view projection puts them, and place() agreeing with read()."""
    trimesh = pytest.importorskip("trimesh")        # (the 3D tool's own venv has trimesh and torch; the hub's has not)
    pytest.importorskip("torch")
    import math

    import numpy as np
    from PIL import Image

    import own_model

    picture = Image.new("RGB", (8, 8), (255, 0, 0))
    picture.paste((0, 0, 255), (0, 4, 8, 8))
    square = trimesh.Trimesh(vertices=[[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], faces=[[0, 1, 2], [0, 2, 3]],
                             visual=trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [1, 1], [0, 1]], image=picture),
                             process=False)
    square.apply_translation([10.0, 0.0, -4.0])
    path = tmp_path / "square.glb"
    square.export(path)
    model = own_model.read(str(path))
    assert np.allclose(model.centre, [10.0, 0.0, -4.0]) and model.scale == pytest.approx(0.45)
    assert own_model.place(str(path))[1] == pytest.approx(model.scale)
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    rgb, rgba = own_model.draw(model, device=device, size=256)
    pixels = np.asarray(rgb).astype(int)
    assert pixels[60, 128, 0] > 150 > pixels[60, 128, 2] and pixels[196, 128, 2] > 150 > pixels[196, 128, 0], "red above"
    f = 128 / math.tan(own_model.CAMERA["camera_angle_x"] / 2)
    edge = f * 0.45 / own_model.CAMERA["distance"] + 128
    alpha = np.asarray(rgba)[:, :, 3]
    covered = np.argwhere(alpha[128] > 127)
    assert abs(covered.max() + 1 - edge) <= 1.0 and abs(256 - edge - covered.min()) <= 1.0


def test_the_launcher_prepares_the_artists_own_model_from_the_front_or_all_round(tmp_path: Path,
                                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """BatchHooks.own_picture: for a multi-view prop the four sides drawn as RGBA views, front first, each named by
    its direction; else the front as RGB on black; the shape's picture the front drawing where none was given; the
    model fitted into the cube."""
    trimesh = pytest.importorskip("trimesh")
    torch = pytest.importorskip("torch")
    import dataclasses

    server = launcher()

    @dataclasses.dataclass
    class Prepared:                     # (pixal3d.staged.types.Prepared's fields)
        images: list
        meta: dict
        cutout: Any = None
        mesh: Any = None

    monkeypatch.setattr(server, "staged_module", lambda: types.SimpleNamespace(Prepared=Prepared, PropFailed=RuntimeError))
    model = tmp_path / "own.glb"
    box = trimesh.creation.box(extents=[2.0, 4.0, 1.0])
    box.apply_translation([5.0, 0.0, 0.0])
    box.export(model)
    payload = server.GenerateRequest(image_path=str(model), out_path=str(tmp_path / "out.glb"), geometry="hi3d",
                                     resolution=1536, refine_from=str(model), refine_passes=[1536], refine_imported=True)
    hooks = server.BatchHooks.__new__(server.BatchHooks)
    hooks.ahead = server.OpenAhead()
    hooks.still_there = lambda req: None
    draw, device = server.own_model.draw, "cuda" if torch.cuda.is_available() else "cpu"
    monkeypatch.setattr(server.own_model, "draw", lambda drawn, **kwargs: draw(drawn, device=device, size=64, **kwargs))
    all_round = hooks.own_picture(types.SimpleNamespace(id="p_1", multi=True, payload=payload), matte=None)
    assert all_round.meta == {"azimuths": [0, 90, 180, 270]} and [im.mode for im in all_round.images] == ["RGBA"] * 4
    assert all_round.cutout.mode == "RGBA" and float(abs(all_round.mesh[0]).max()) == pytest.approx(0.45, abs=1e-6)
    front = hooks.own_picture(types.SimpleNamespace(id="p_1", multi=False, payload=payload), matte=None)
    assert front.meta == {} and [im.mode for im in front.images] == ["RGB"]


def test_the_four_sides_are_drawn_through_the_multi_view_cameras(tmp_path: Path) -> None:
    """own_model.draw(azimuth=...) against the rig as the engine projects a view (pixal3d_mv.camera_to_world, the grid's
    world frame (x, -z, y)): an L-shaped model's points land on each side's drawing, and not on it mirrored."""
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("torch")
    import math

    import numpy as np

    import own_model
    import pixal3d_mv

    parts = [trimesh.creation.box(extents=[1.0, 1.0, 1.0]), trimesh.creation.box(extents=[0.2, 0.6, 0.2])]
    parts[1].apply_translation([0.3, 0.75, 0.3])           # a post on top, right and front: no side is its mirror
    path = tmp_path / "l.glb"
    trimesh.util.concatenate(parts).export(path)
    model = own_model.read(str(path))
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    f = 128 / math.tan(pixal3d_mv.MV_CAMERA_ANGLE_X / 2)
    corners = model.points[model.faces].astype(np.float64)        # points inside every face, off the outlines
    p = np.concatenate([corners.mean(axis=1), (corners * [[0.6], [0.2], [0.2]]).sum(axis=1)])
    world = np.stack([p[:, 0], -p[:, 2], p[:, 1], np.ones(len(p))], axis=1)
    for azimuth in pixal3d_mv.VIEW_ORDER:
        alpha = np.asarray(own_model.draw(model, device=device, size=256, azimuth=azimuth)[1])[:, :, 3] > 127
        cam = (np.linalg.inv(np.array(pixal3d_mv.camera_to_world(azimuth))) @ world.T).T
        x = np.clip((f * cam[:, 0] / -cam[:, 2] + 128).astype(int), 0, 255)
        y = np.clip((-f * cam[:, 1] / -cam[:, 2] + 128).astype(int), 0, 255)
        on, mirrored = alpha[y, x].mean(), alpha[:, ::-1][y, x].mean()
        assert on > 0.97 and mirrored < on - 0.05, (azimuth, on, mirrored)


def test_the_launcher_reads_a_model_made_here_and_refuses_another(tmp_path: Path) -> None:
    trimesh = pytest.importorskip("trimesh")        # (the 3D tool's own venv has it; the hub's does not)
    server = launcher()
    made = tmp_path / "made.glb"
    trimesh.Trimesh(vertices=[[0.4, -0.4, 0.0], [-0.4, 0.3, 0.2], [0.0, 0.0, -0.45], [0.2, 0.2, 0.2]],
                    faces=[[0, 1, 2], [0, 2, 3]], process=False).export(made)
    points, faces = server.mesh_to_refine(str(made))
    assert points.shape == (4, 3) and points.dtype.name == "float32" and faces.shape == (2, 3) and faces.dtype.name == "int32"
    assert abs(float(points[0][0]) - 0.4) < 1e-6 and abs(float(points[2][2]) + 0.45) < 1e-6, "the file's points as they are"
    big = tmp_path / "imported.glb"
    trimesh.Trimesh(vertices=[[3.0, 0, 0], [0, 2.0, 0], [0, 0, 1.0]], faces=[[0, 1, 2]], process=False).export(big)
    with pytest.raises(ValueError, match="not a model made here"):
        server.mesh_to_refine(str(big))


def test_the_launcher_refines_the_models_detail_surface_where_it_can_read_it(tmp_path: Path) -> None:
    """mesh_to_refine with the model's detail surface (detailfile.py): its triangles in the place of the GLB's; one
    that cannot be read leaves the GLB's; a detail past the cube is refused as the GLB would be. validate refuses a
    detail for the artist's own model or with nothing to refine, and a detail file of another kind."""
    trimesh = pytest.importorskip("trimesh")
    import numpy as np

    server = launcher()
    import detailfile

    made = tmp_path / "made.glb"
    trimesh.Trimesh(vertices=[[0.4, -0.4, 0.0], [-0.4, 0.3, 0.2], [0.0, 0.0, -0.45]], faces=[[0, 1, 2]],
                    process=False).export(made)
    detail = tmp_path / "made.detail.npz"
    rng = np.random.default_rng(1)
    detailfile.write(detail, rng.uniform(-0.4, 0.4, (50, 3)), np.array([[i, i + 1, i + 2] for i in range(48)]))
    points, faces = server.mesh_to_refine(str(made), str(detail))
    assert faces.shape == (48, 3) and points.shape == (50, 3) and faces.dtype.name == "int32"
    detail.write_bytes(b"not one")
    points, faces = server.mesh_to_refine(str(made), str(detail))
    assert faces.shape == (1, 3), "the GLB's triangles where the detail cannot be read"
    detailfile.write(detail, np.array([[3.0, 0, 0], [0, 2.0, 0], [0, 0, 1.0]]), np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="not a model made here"):
        server.mesh_to_refine(str(made), str(detail))
    asked = dict(image_path=str(made), out_path=str(tmp_path / "o.glb"), refine_from=str(made), geometry="direct3d",
                 refine_stages=[1536], resolution=1536)
    assert server.validate(server.GenerateRequest(**asked, refine_detail=str(detail))) is None
    assert "detail surface" in (server.validate(server.GenerateRequest(**asked, refine_imported=True,
                                                                       refine_detail=str(detail))) or "")
    assert "detail" in (server.validate(server.GenerateRequest(**asked, detail_path=str(tmp_path / "o.glb"))) or "")


def test_the_launcher_reads_the_given_model_with_the_normals_its_file_holds(tmp_path: Path) -> None:
    """given_model, for the side of it a refinement kept: a model made here - its file's points as they are (the
    engine's), its faces, and the normals the FILE holds, which are not the ones its faces give (a sculpted model's,
    or one whose hidden copies were dropped after they were computed); the artist's own - fitted into the cube as
    the engine was given it."""
    trimesh = pytest.importorskip("trimesh")
    import numpy as np
    from types import SimpleNamespace

    server = launcher()
    made = tmp_path / "made.glb"
    held = np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.6, 0.8]])
    trimesh.Trimesh(vertices=[[0.4, -0.4, 0.0], [-0.4, 0.3, 0.2], [0.0, 0.0, -0.45], [0.2, 0.2, 0.2]],
                    faces=[[0, 1, 2], [0, 2, 3]], vertex_normals=held, process=False).export(made)
    points, faces, normals = server.given_model(SimpleNamespace(refine_from=str(made), refine_imported=False))
    assert points.dtype.name == "float32" and np.allclose(points[1], [-0.4, 0.3, 0.2], atol=1e-7)
    assert faces.tolist() == [[0, 1, 2], [0, 2, 3]] and np.allclose(normals, held, atol=1e-6)
    own = tmp_path / "own.glb"
    trimesh.Trimesh(vertices=[[3.0, 0, 0], [0, 2.0, 0], [0, 0, 1.0]], faces=[[0, 1, 2]], process=False).export(own)
    points, faces, normals = server.given_model(SimpleNamespace(refine_from=str(own), refine_imported=True))
    fitted = server.own_model.read(str(own))
    assert np.array_equal(points, fitted.points) and float(np.abs(points).max()) <= 0.5
    assert np.array_equal(faces, fitted.faces) and normals.shape == (3, 3)


def test_the_refined_models_glb_goes_back_to_the_artists_place_and_names_the_sides_drawn(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """glb_steps: the GLB of the artist's own model is turned by own_model.back_in_place (out of the cube again), a
    model made here by GLB_ROTATION alone; an own model drawn from the four sides is a result of four views."""
    server = launcher()
    seen: dict[str, Any] = {}
    monkeypatch.setattr(server.pixal3d_glb, "finish_steps", lambda *args, **more: seen.update(
        multi=args[7], turn=args[10], views=more["views"]) or "STEPS")
    monkeypatch.setattr(server.own_model, "place", lambda path: ("CENTRE of " + path, 0.25))
    monkeypatch.setattr(server.own_model, "back_in_place", lambda rotation, centre, scale: ("BACK", rotation, centre, scale))
    own = types.SimpleNamespace(decimation_target=1000, texture_size=2048, out_path="out.glb", views=None,
                                refine_from="own.glb", refine_imported=True)
    assert server.glb_steps(None, "MESH", {}, 1024, own, True, 0, False, False) == "STEPS"
    assert seen == {"multi": True, "turn": ("BACK", server.GLB_ROTATION, "CENTRE of own.glb", 0.25), "views": 4}
    server.glb_steps(None, "MESH", {}, 1024, own, False, 0, False, False)
    assert (seen["multi"], seen["views"]) == (False, 0), "from the front alone"
    made = types.SimpleNamespace(decimation_target=1000, texture_size=2048, out_path="out.glb", views=["front", "back"],
                                 refine_from="mesh.glb", refine_imported=False)
    server.glb_steps(None, "MESH", {}, 1024, made, True, 0, False, False)
    assert (seen["turn"], seen["views"]) == (server.GLB_ROTATION, 2)


def test_the_front_picture_given_is_what_the_launcher_hands_hi3d_and_a_full_card_is_no_bad_model(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """BatchHooks.prepare / own_picture: the Front picture the artist gave is cut out for Hi3D (shape_cutout) - beside
    the own picture of a model made here, in the place of the front drawing of the artist's own. A card that runs out
    of memory while the model is drawn is the card's affair (the engine tries the prop again), anything else the model's."""
    import dataclasses

    server = launcher()

    @dataclasses.dataclass
    class Prepared:                     # (pixal3d.staged.types.Prepared's fields)
        images: list
        meta: dict
        cutout: Any = None
        mesh: Any = None

    class PropFailed(Exception):
        def __init__(self, detail: str, kind: str) -> None:
            super().__init__(detail)
            self.kind = kind

    class OutOfMemoryError(RuntimeError):       # (torch's, by its name)
        pass

    monkeypatch.setattr(server, "staged_module", lambda: types.SimpleNamespace(Prepared=Prepared, PropFailed=PropFailed))
    monkeypatch.setattr(server, "mesh_to_refine", lambda path, detail=None: "ITS MESH")
    hooks = server.BatchHooks.__new__(server.BatchHooks)
    hooks.ahead = server.OpenAhead()
    hooks.still_there = lambda req: None
    hooks.pictures = lambda req, matte: Prepared(images=["ITS PICTURE"], meta={}, cutout="ITS OWN CUT-OUT")
    hooks.shape_cutout = lambda req, matte: "THE FRONT GIVEN"

    def asked(multi: bool = False, **payload: Any) -> Any:
        return types.SimpleNamespace(id="p_1", multi=multi, payload=types.SimpleNamespace(
            **{"refine_from": "model.glb", "refine_imported": False, "shape_picture": None, **payload}))

    # a model made here
    plain = hooks.prepare(asked(), None)
    assert (plain.images, plain.mesh, plain.cutout) == (["ITS PICTURE"], "ITS MESH", "ITS OWN CUT-OUT")
    assert hooks.prepare(asked(shape_picture="front.png"), None).cutout == "THE FRONT GIVEN"
    # the artist's own
    draws: list[dict[str, Any]] = []
    monkeypatch.setattr(server.own_model, "read", lambda path: types.SimpleNamespace(points="POINTS", faces=[1], scale=0.5))
    monkeypatch.setattr(server.own_model, "draw", lambda model, **how: draws.append(how) or ("RGB", "RGBA"))
    own = hooks.prepare(asked(refine_imported=True), None)
    assert (own.images, own.cutout, own.mesh, len(draws)) == (["RGB"], "RGBA", ("POINTS", [1]), 2)
    del draws[:]
    given = hooks.prepare(asked(multi=True, refine_imported=True, shape_picture="front.png"), None)
    assert (given.images, given.cutout, given.meta) == (["RGBA"] * 4, "THE FRONT GIVEN", {"azimuths": [0, 90, 180, 270]})
    assert [how["azimuth"] for how in draws] == [0, 90, 180, 270], "no drawing for the shape: the picture was given"

    def full(model: Any, **how: Any) -> Any:
        raise OutOfMemoryError("CUDA out of memory. Tried to allocate 384.00 MiB")

    monkeypatch.setattr(server.own_model, "draw", full)
    with pytest.raises(OutOfMemoryError):
        hooks.prepare(asked(refine_imported=True), None)

    def empty(path: str) -> Any:
        raise ValueError("it has no faces")

    monkeypatch.setattr(server.own_model, "read", empty)
    with pytest.raises(PropFailed, match="could not be read") as said:
        hooks.prepare(asked(refine_imported=True), None)
    assert said.value.kind == "input"


def test_a_map_that_repeats_is_drawn_without_a_line_where_it_wraps(tmp_path: Path) -> None:
    """own_model.draw samples a base colour map as glTF's repeat has it: a plain white map laid three times across a
    square is one tone all over - no darker line at a wrap or at the map's edge."""
    trimesh = pytest.importorskip("trimesh")
    torch = pytest.importorskip("torch")
    import numpy as np
    from PIL import Image

    import own_model

    square = trimesh.Trimesh(
        vertices=[[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], faces=[[0, 1, 2], [0, 2, 3]], process=False,
        visual=trimesh.visual.TextureVisuals(uv=np.array([[0, 0], [3, 0], [3, 3], [0, 3]], dtype=np.float64),
                                             image=Image.new("RGB", (64, 64), (255, 255, 255))))
    path = tmp_path / "tiled.glb"
    square.export(path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rgba = np.asarray(own_model.draw(own_model.read(str(path)), device=device, size=256, ambient=1.0)[1]).astype(int)
    tone = rgba[rgba[:, :, 3] == 255][:, 0]
    assert len(tone) > 10_000 and tone.max() - tone.min() <= 2, (tone.min(), tone.max())


def test_a_refinement_asked_of_direct3d_names_it_and_the_stages_of_its_way_and_records_who_made_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The job's "refiner": "direct3d" sends Direct3D-V3 with the stages of its way for the prop's grid
    (projects.direct3d_stages: Faithful the grid's stage alone, the default; Bold from 512 up to it) and no Hi3D
    passes; it is the refiner of a job that names none, and "hi3d" sends Hi3D. The refinement is recorded as one pass,
    at the grid of the last stage that ran (the launcher's result says which), with its refiner, while a pass recorded
    before there was a choice stays Hi3D's; a missing model or code has its own words, Bold's stage its own check."""
    store, pid, folder = a_prop(tmp_path)
    adapter = Pixal3DAdapter()
    prop = store.get_prop("P", pid)
    body = adapter._request(prop, {"refine": True, "refiner": "direct3d"}, folder).body
    assert (body["geometry"], body["refine_stages"], body["refine_passes"], body["resolution"]) == \
        ("direct3d", [1536], [], 1536)
    body = adapter._request(prop, {"refine": True, "refiner": "direct3d", "refine_way": "bold"}, folder).body
    assert body["refine_stages"] == [512, 1024, 1536]
    assert adapter._request(prop, {"refine": True}, folder).body["geometry"] == "direct3d" == DEFAULT_REFINER
    assert adapter._request(prop, {"refine": True, "refiner": "hi3d"}, folder).body["geometry"] == "hi3d"
    adapter.check_settings("mesh", {"refine": True, "refiner": "direct3d", "refine_way": "faithful"})
    adapter.check_settings("mesh", {"refine": True, "refine_way": "bold"})          # (Direct3D-V3's, named or not)
    for wrong in ({"refiner": "vecshape"}, {"refiner": "direct3d", "refine_way": "wild"},
                  {"refiner": "hi3d", "refine_way": "bold"}):
        with pytest.raises(StageError):
            adapter.check_settings("mesh", {"refine": True, **wrong})
    request = adapter._request(prop, {"refine": True, "refiner": "direct3d"}, folder)
    request.partial.write_bytes(REFINED + b"\x01")
    item = types.SimpleNamespace(prop=prop, prop_id=pid, prop_dir=folder)
    result = {"seconds": 400.0, "seed": request.body["seed"], "views": 1, "mode": "single", "textured": True,
              "resolution": 1536, "refine_stages": [1024]}
    asyncio.run(adapter._complete(Batch(store), item, request, result))
    mesh = store.get_prop("P", pid)["mesh"]
    refined = mesh["refined"]
    assert (refined["passes"], refined["sides"], refined["refiners"]) == ([1024], ["front"], ["direct3d"]), refined
    assert refined_by(mesh) == ["direct3d"] and refined_by({**mesh, "refined": {"passes": [1536]}}) == ["hi3d"]
    missing = {"kind": "missing_file", "detail": "Direct3D-V3's networks are not installed."}
    asked = []
    monkeypatch.setattr(pixal3d.models, "direct3d_on_disk", lambda bold=False: asked.append(bold) or False)
    assert pixal3d._failure(missing, request) in (pixal3d.DIRECT3D_NOT_HERE, pixal3d.REFINE_NEEDS_DIRECT3D)
    bold = adapter._request(prop, {"refine": True, "refiner": "direct3d", "refine_way": "bold"}, folder)
    pixal3d._failure(missing, bold)
    assert asked == [False, True], "Bold's stage is checked for a Bold job"
    monkeypatch.setattr(pixal3d.paths, "direct3d_code", lambda: tmp_path / "nowhere")
    assert pixal3d._failure(missing, request) == pixal3d.DIRECT3D_NOT_HERE


def test_the_refine_settings_are_the_projects_direct3d_at_first(tmp_path: Path) -> None:
    """project.json "refine" (projects.refine_settings): Direct3D-V3 and Faithful for a new project and for one saved
    before there was a choice; PATCH /api/projects/{project} changes either key, refuses what is none, and the
    project keeps it when read again - Hi3D too, once picked."""
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    assert store.get_project("P")["refine"] == DEFAULT_REFINE == \
        {"refiner": "direct3d", "way": "faithful", "unseen": "keep", "faces": 1_000_000}
    assert store.patch_project("P", {"refine": {"refiner": "hi3d"}})["refine"] == \
        {"refiner": "hi3d", "way": "faithful", "unseen": "keep", "faces": 1_000_000}
    assert ProjectStore(tmp_path / "projects").get_project("P")["refine"]["refiner"] == "hi3d", "Hi3D picked stays"
    assert store.patch_project("P", {"refine": {"refiner": "direct3d", "way": "bold"}})["refine"] == \
        {"refiner": "direct3d", "way": "bold", "unseen": "keep", "faces": 1_000_000}
    for wrong in ({"refiner": "vecshape"}, {"way": "wild"}, {"seed": 1}):
        with pytest.raises(ProjectError):
            store.patch_project("P", {"refine": wrong})
    assert ProjectStore(tmp_path / "projects").get_project("P")["refine"] == \
        {"refiner": "direct3d", "way": "bold", "unseen": "keep", "faces": 1_000_000}
    file = tmp_path / "projects" / "P" / "project.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    del data["refine"]
    file.write_text(json.dumps(data), encoding="utf-8")
    assert store.get_project("P")["refine"] == DEFAULT_REFINE
    store.create_project("Q")
    assert store.get_project("Q")["refine"] == DEFAULT_REFINE, "another project starts with Direct3D-V3"
    assert [direct3d_stages(way, grid) for way in DIRECT3D_WAYS for grid in (1024, 1536)] == \
        [(1024,), (1536,), (512, 1024), (512, 1024, 1536)]
    assert all(stages in DIRECT3D_STAGES for way in DIRECT3D_WAYS for stages in
               (direct3d_stages(way, 1024), direct3d_stages(way, 1536)))


def test_the_unseen_side_is_the_projects_kept_at_first(tmp_path: Path) -> None:
    """project.json "refine"."unseen" (projects.REFINE_UNSEEN): Keep for a new project and for one saved before there
    was a choice; PATCH changes it alone, refuses what is none, and the project keeps it when read again."""
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    assert (REFINE_UNSEEN, DEFAULT_REFINE_UNSEEN, store.get_project("P")["refine"]["unseen"]) == \
        (("keep", "redraw"), "keep", "keep")
    assert store.patch_project("P", {"refine": {"unseen": "redraw"}})["refine"] == \
        {"refiner": "direct3d", "way": "faithful", "unseen": "redraw", "faces": 1_000_000}
    for wrong in ("guess", True, None):
        with pytest.raises(ProjectError, match="unseen side"):
            store.patch_project("P", {"refine": {"unseen": wrong}})
    assert ProjectStore(tmp_path / "projects").get_project("P")["refine"]["unseen"] == "redraw"
    file = tmp_path / "projects" / "P" / "project.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    data["refine"] = {"refiner": "direct3d", "way": "bold"}
    file.write_text(json.dumps(data), encoding="utf-8")
    assert store.get_project("P")["refine"] == \
        {"refiner": "direct3d", "way": "bold", "unseen": "keep", "faces": 1_000_000}


def test_a_refined_models_triangles_are_the_projects_and_not_the_3d_stages(tmp_path: Path) -> None:
    """project.json "refine"."faces" (projects.refine_faces): a million for a new project and for one saved before
    there was the figure, up to four million; PATCH changes it alone and refuses what is none. A refinement asks the
    launcher for the job's "refine_faces" (a million where it names none: a job of a page from before), while a model the
    3D stage makes keeps the prop's High-poly detail; check_settings refuses a figure out of range or without refine."""
    store, pid, folder = a_prop(tmp_path)
    assert (REFINE_FACES_MIN, DEFAULT_REFINE_FACES, REFINE_FACES_MAX) == (50_000, 1_000_000, 4_000_000)
    assert store.get_project("P")["refine"]["faces"] == 1_000_000
    assert store.patch_project("P", {"refine": {"faces": 4_000_000}})["refine"]["faces"] == 4_000_000
    for wrong in (4_000_001, 49_999, 2.5e6, "1000000", True, None):
        with pytest.raises(ProjectError, match="50,000 to 4,000,000 triangles"):
            store.patch_project("P", {"refine": {"faces": wrong}})
    assert ProjectStore(tmp_path / "projects").get_project("P")["refine"]["faces"] == 4_000_000
    file = tmp_path / "projects" / "P" / "project.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    for saved, read in ((None, 1_000_000), (12, 1_000_000), (500_000, 500_000)):
        data["refine"] = {"refiner": "direct3d", "way": "faithful", "unseen": "keep",
                          **({} if saved is None else {"faces": saved})}
        file.write_text(json.dumps(data), encoding="utf-8")
        assert store.get_project("P")["refine"]["faces"] == read, saved

    adapter = Pixal3DAdapter()
    prop = store.get_prop("P", pid)
    assert prop["mesh"]["settings"]["decimation_target"] == DEFAULT_DETAIL

    def asked(params: dict[str, Any]) -> int:
        return adapter._request(prop, params, folder).body["decimation_target"]

    assert asked({"refine": True, "refine_faces": 2_500_000}) == 2_500_000
    assert asked({"refine": True}) == 1_000_000
    assert asked({"decimation_target": 300_000}) == 300_000, "the 3D stage's own model: its High-poly detail"
    adapter.check_settings("mesh", {"refine": True, "refine_faces": 4_000_000})
    for wrong in ({"refine": True, "refine_faces": 5_000_000}, {"refine": True, "refine_faces": "lots"},
                  {"refine_faces": 1_000_000}):
        with pytest.raises(StageError, match="triangles"):
            adapter.check_settings("mesh", wrong)


def test_a_refinement_keeps_what_its_picture_does_not_show_unless_the_job_says_redraw(tmp_path: Path) -> None:
    """The job's "refine_unseen" (Keep where it names none) goes to the launcher as refine_keep_unseen, whoever refines
    and in either way; a job that makes a model - the 3D stage's Hi3D Shape too - has no model to keep and says none of
    it. The record says of each pass whether it kept or redrew the unseen side (refined_unseen): a pass from before the
    choice redrew it."""
    store, pid, folder = a_prop(tmp_path)
    adapter = Pixal3DAdapter()
    prop = store.get_prop("P", pid)

    def keeps(params: dict[str, Any]) -> bool:
        return adapter._request(prop, {"refine": True, **params}, folder).body["refine_keep_unseen"]

    for how in ({}, {"refiner": "hi3d"}, {"refiner": "direct3d", "refine_way": "bold"}):
        asked = [keeps({**how, **unseen}) for unseen in ({}, {"refine_unseen": "keep"}, {"refine_unseen": "redraw"})]
        assert asked == [True, True, False], how
    assert "refine_keep_unseen" not in adapter._request(prop, {"geometry": "hi3d"}, folder).body
    adapter.check_settings("mesh", {"refine": True, "refine_unseen": "redraw"})
    for wrong in ({"refine": True, "refine_unseen": "guess"}, {"refine": True, "refine_unseen": True},
                  {"refine_unseen": "keep"}):
        with pytest.raises(StageError, match="keeps or redraws"):
            adapter.check_settings("mesh", wrong)

    def refined(unseen: str) -> dict[str, Any]:
        now = store.get_prop("P", pid)
        request = adapter._request(now, {"refine": True, "refine_unseen": unseen}, folder)
        request.partial.write_bytes(REFINED + unseen.encode())
        item = types.SimpleNamespace(prop=now, prop_id=pid, prop_dir=folder)
        result = {"seconds": 500.0, "seed": request.body["seed"], "views": 1, "mode": "single", "textured": True,
                  "resolution": request.body["resolution"]}
        asyncio.run(adapter._complete(Batch(store), item, request, result))
        return store.get_prop("P", pid)["mesh"]

    refined("redraw")
    mesh = refined("keep")
    assert mesh["refined"]["unseen"] == refined_unseen(mesh) == ["redraw", "keep"]
    assert refined_unseen({**mesh, "refined": {"passes": [1536, 1536]}}) == ["redraw", "redraw"]
    assert refined_unseen({**mesh, "refined": {"passes": [1536, 1536], "unseen": ["keep", "guess"]}}) == \
        ["redraw", "keep"]


def test_a_pass_that_could_not_keep_its_unseen_side_is_recorded_as_redrawn(tmp_path: Path) -> None:
    """A Keep refinement whose engine could not keep the unseen side (Pixal3D's result says "unseen": "redraw", with
    a warning) is recorded as having redrawn it: the record says what the model is, not what was asked."""
    store, pid, folder = a_prop(tmp_path)
    assert refined_once(store, pid, folder)["mesh"]["refined"]["unseen"] == ["keep"]
    mesh = refined_once(store, pid, folder, passes=[1536], said={"unseen": "redraw"})["mesh"]
    assert mesh["refined"]["unseen"] == refined_unseen(mesh) == ["keep", "redraw"]


def test_the_launcher_tells_the_engine_to_keep_the_unseen_side_only_when_asked(tmp_path: Path) -> None:
    """refine_keep_unseen goes to the engine only where the request keeps the unseen side - beside refine_from_back,
    for Hi3D's passes and Direct3D-V3's stages alike -, so an engine without the field refuses the request rather than
    redraw what the artist asked to keep; never for a request that refines no model. A Keep refinement is another
    request than the same one redrawing: nothing sampled for one is resumed for the other."""
    server = launcher()
    request = lambda **more: types.SimpleNamespace(refine_from="m.glb", **more)      # noqa: E731
    hi3d = {"geometry": "hi3d", "refine_passes": [1536]}
    assert server.refining(request(refine_keep_unseen=True, **hi3d)) == \
        {"refine_passes": (1536,), "refine_keep_unseen": True}
    assert server.refining(request(refine_keep_unseen=False, **hi3d)) == {"refine_passes": (1536,)}
    by_back = request(refine_keep_unseen=True, shape_back=True, geometry="direct3d", refine_stages=[512, 1024])
    assert server.refining(by_back) == {"refine_stages": (512, 1024), "refine_from_back": True,
                                        "refine_keep_unseen": True}
    assert server.refining(types.SimpleNamespace(refine_from=None, refine_keep_unseen=True, geometry="hi3d",
                                                 refine_passes=[])) == {}
    model, picture = tmp_path / "m.glb", tmp_path / "a.png"
    model.write_bytes(MADE)
    picture.write_bytes(PNG)
    redraw = server.GenerateRequest(image_path=str(picture), out_path=str(tmp_path / "out.glb"), geometry="hi3d",
                                    resolution=1536, refine_from=str(model), refine_passes=[1536])
    assert redraw.refine_keep_unseen is False, "a request that names none redraws, as before there was a choice"
    keep = redraw.model_copy(update={"refine_keep_unseen": True})
    assert server.validate(keep) is None
    shape = keep.model_copy(update={"refine_from": None, "refine_passes": []})      # (the 3D stage's Hi3D Shape)
    assert server.validate(shape) == "Only a model that is refined keeps what its picture does not show."
    samplers = {"ss": {}, "shape": {}, "tex": {}}
    assert server.fingerprint(keep, 1, False, samplers, 1) != server.fingerprint(redraw, 1, False, samplers, 1)
    # what the engine takes (code/pixal3d at a commit with the field)
    spec = importlib.util.spec_from_file_location("staged_types_for_unseen", paths.PIXAL3D_DIR / "pixal3d/staged/types.py")
    if spec is None or spec.loader is None or not Path(str(spec.origin)).is_file():
        pytest.skip("needs the 3D generator's code (code/pixal3d)")
    engine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engine         # (dataclasses looks the module up by its name)
    spec.loader.exec_module(engine)
    told = [server.refining(request(refine_keep_unseen=kept, **hi3d)) for kept in (True, False)]
    made_by = [engine.PropRequest(id="p_1", seed=1, resolution=1536, multi=False, sampler_params={}, **said)
               for said in told]
    assert [prop.refine_keep_unseen for prop in made_by] == [True, False]
