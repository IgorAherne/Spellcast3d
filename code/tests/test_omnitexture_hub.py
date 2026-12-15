"""The Omni-Texture stage, hub side: its place among the stages (and the projects saved before it), the prop's
"omnitexture" block and what makes it stale, the job routed to the Qwen adapter, the Projection stage baking the
Omni-Texture's colours, and Export all saving it. The painting itself (adapters/omnitexture.py and its worker) has
tests of its own; here a stand-in replaces omnitexture.run.

Runs in the hub venv. Qwen-Image's launcher is played by fake_tool.py (test_qwen_hub.FakeQwen), Instant Meshes' by
test_projection_hub.FakeImesh.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient

from spellcast import paths, projects
from spellcast.adapters import projection, omnitexture
from spellcast.adapters.base import StageContext, StageError, ToolNeedsRestart
from spellcast.exports import Exporter
from spellcast.jobs import JobQueue
from spellcast.projects import (KEEP_OMNITEXTURES, ProjectError, ProjectStore, high_poly, repaint_record,
                                omnitexture_fresh,
                                omnitexture_used)
from spellcast.server import NO_OMNITEXTURE, create_app
from test_core import PNG, FakeAdapter, _poll, make_settings, manager
from test_projection_hub import FakeConverter, FakeImesh, _follow_job, ready_to_bake
from test_qwen_hub import FakeQwen, _static, api, root_config  # noqa: F401  (fixtures)

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Spellcast3D is Windows-only")

ST = "omnitexture/ot_001/omnitexture.glb"
FINISHED = {"done", "error", "cancelled"}


@pytest.fixture(autouse=True)
def _ram_to_spare(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The tests' PC has the RAM to start a worker early, whatever the real one has free (a test of the budgets
    says otherwise itself); and no test leaves a worker kept for the next (a repaint keeps its own)."""
    monkeypatch.setattr(omnitexture, "free_ram_mb", lambda: 64_000)
    yield
    omnitexture.close_fades()


def _give_omnitexture(store: ProjectStore, project: str, prop_id: str, number: int = 1, **patch: Any) -> str:
    """Give a prop the file of an Omni-Texture (ot_NNN) and its block, made from its mesh.glb, one view painted
    (a result without views is the prop's own texture) -> the glb's path."""
    rel = f"omnitexture/ot_{number:03d}/omnitexture.glb"
    file = store.prop_dir(project, prop_id) / rel
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(f"glTF-omnitexture {number}".encode())
    store.apply_stage_patch(project, prop_id, "omnitexture", {
        "glb": rel, "source_mesh": "mesh/mesh.glb", "views": [f"omnitexture/ot_{number:03d}/views/0-front/answer.png"],
        "stats": {"seconds": 2.0}, **patch})
    return rel


# ---- the stages -----------------------------------------------------------------------------------------------

def test_omnitexture_is_the_third_stage_and_runs_on_qwen() -> None:
    assert [stage for stage, _tool in paths.STAGES] == ["images", "mesh", "omnitexture", "retopo", "projection", "rig"]
    assert dict(paths.STAGES)["omnitexture"] == paths.QWEN and paths.STAGE_TOOLS["omnitexture"] == (paths.QWEN,)
    assert FakeQwen(Path(".")).stages == ("images", "omnitexture")


def test_projects_saved_before_omnitexture_open_on_the_stage_they_had(tmp_path: Path) -> None:
    """The rows-of-cards version stored the row's number: read with the stages of its time, never today's list."""
    root = tmp_path / "projects"
    for name, ui in (("Row2", {"active_row": 2}), ("Row4", {"active_row": 4, "positions": {}}),
                     ("Bool", {"active_row": True}), ("Far", {"active_row": 9}), ("Named", {"stage": "omnitexture"}),
                     ("Retopo", {"stage": "retopo"}), ("Placing", {"stage": "rig"}), ("Saving", {"stage": "export"})):
        (root / name).mkdir(parents=True)
        (root / name / "project.json").write_text(json.dumps({"name": name, "ui": ui, "props": [
            {"id": "p_025d38", "name": "Barrel", "images": {"settings": {}}, "mesh": {"glb": "mesh/mesh.glb"},
             "omnitexture": {"settings": {"chosen": "yes"}, "views": "nope"}}]}), encoding="utf-8")
    store = ProjectStore(root)
    names = ("Row2", "Row4", "Bool", "Far", "Named", "Retopo", "Placing", "Saving")
    stages = {name: store.get_project(name)["ui"]["stage"] for name in names}
    # (the page that placed the models was "rig": a project saved on it opens on All Pivots)
    assert stages == {"Row2": "retopo", "Row4": "pivots", "Bool": "images", "Far": "images", "Named": "omnitexture",
                      "Retopo": "retopo", "Placing": "pivots", "Saving": "export"}
    # A block that is not right is repaired: chosen is True or False, views a list of paths.
    block = store.get_prop("Row2", "p_025d38")["omnitexture"]
    assert block == {"settings": {"chosen": False, "detail": "detailed", "detail_boldness": 0.25}, "views": [], "projected": [],
                     "layers": [], "sheets": [],
                     "steps": [], "repaints": [], "bases": [], "glb": None, "source_mesh": None,
                     "stale": False, "stats": None, "painted": False}


# ---- the prop's block ------------------------------------------------------------------------------------------

def test_the_choice_is_a_setting_a_new_prop_never_inherits(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    prop = store.add_prop("P", "Barrel")
    assert prop["omnitexture"] == {"settings": {"chosen": False, "detail": "detailed", "detail_boldness": 0.25},
                                    "glb": None, "source_mesh": None, "views": [],
                                    "projected": [], "layers": [], "sheets": [], "steps": [], "repaints": [],
                                    "bases": [], "stale": False, "stats": None, "painted": False}
    pid = prop["id"]
    assert store.patch_prop("P", pid, {"omnitexture": {"settings": {"chosen": True}}})["omnitexture"]["settings"] == {
        "chosen": True, "detail": "detailed", "detail_boldness": 0.25}
    with pytest.raises(ProjectError, match="either chosen for Omni-Texture or not"):
        store.patch_prop("P", pid, {"omnitexture": {"settings": {"chosen": "yes"}}})
    with pytest.raises(ProjectError):
        store.patch_prop("P", pid, {"omnitexture": {"glb": "x.glb"}})          # results are not settings
    assert store.add_prop("P", "Crate")["omnitexture"]["settings"]["chosen"] is False
    assert store.get_prop("P", pid)["omnitexture"]["settings"]["chosen"] is True        # saved, read again


def test_the_artist_gives_omnitexture_a_picture_of_a_side_in_the_place_of_the_props_own(tmp_path: Path) -> None:
    """Four slots on the page, one a side: a picture given for a side is what the painter is shown of it - in the
    place of the prop's own, or as the only one a model of the artist's own has. It is the prop's alone: kept in its
    folder, never inherited, never named by a PATCH; taken out, the prop's own is back."""
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    pid = store.add_prop("P", "Barrel")["id"]
    prop_dir = store.prop_dir("P", pid)
    (prop_dir / "mesh" / "views").mkdir(parents=True)
    for name in ("0_front.png", "1_back.png"):
        (prop_dir / "mesh" / "views" / name).write_bytes(PNG)
    ctx = StageContext(project="P", prop_id=pid, prop_dir=prop_dir, base_url="http://qwen", client=None,  # type: ignore[arg-type]
                       settings={}, report=lambda f, m: None, cancelled=lambda: False, stage="omnitexture")
    shown = lambda: [(e["side"], e["path"], e["given"]) for e in omnitexture.examples_shown(prop_dir, store.get_prop("P", pid))]
    assert shown() == [("front", "mesh/views/0_front.png", False), ("back", "mesh/views/1_back.png", False)]

    # A side the prop has no picture of: beside its own.
    jpg = b"\xff\xd8\xff\xe0 a photograph"
    prop = store.give_omnitexture_example("P", pid, "left", jpg)
    left = prop["omnitexture"]["settings"]["examples"]["left"]
    assert re.fullmatch(r"omnitexture/given/left-[0-9a-f]{12}\.jpg", left) and (prop_dir / left).read_bytes() == jpg
    assert shown() == [("front", "mesh/views/0_front.png", False), ("back", "mesh/views/1_back.png", False), ("left", left, True)]
    assert [(side, path.name) for side, path in omnitexture.examples_of(ctx, prop)] == \
        [("front", "0_front.png"), ("back", "1_back.png"), ("left", Path(left).name)]

    # The front swapped: the given one in the place of the prop's own, for the stage's paintings and a repaint's.
    front = store.give_omnitexture_example("P", pid, "front", PNG + b"another")["omnitexture"]["settings"]["examples"]["front"]
    prop = store.get_prop("P", pid)
    assert shown()[0] == ("front", front, True)
    assert omnitexture.example_of(ctx, prop) == ("front", prop_dir / front)
    assert omnitexture.example_from(ctx, prop, [0.0, 0.0, -1.0]) == ("front", prop_dir / front)
    assert prop_dir / front in omnitexture.references(ctx, prop) and prop_dir / "mesh/views/0_front.png" not in omnitexture.references(ctx, prop)
    # ... and swapped again: the one before leaves the folder.
    newer = store.give_omnitexture_example("P", pid, "front", PNG + b"a third")["omnitexture"]["settings"]["examples"]["front"]
    assert newer != front and not (prop_dir / front).exists() and (prop_dir / newer).is_file()
    assert store.give_omnitexture_example("P", pid, "front", PNG + b"a third")["omnitexture"]["settings"]["examples"]["front"] == newer
    assert (prop_dir / newer).is_file(), "the same picture given again stays"

    # What a page may not do.
    with pytest.raises(ProjectError, match="not a side"):
        store.give_omnitexture_example("P", pid, "top", PNG)
    with pytest.raises(ProjectError, match="not a PNG, JPG or WEBP"):
        store.give_omnitexture_example("P", pid, "back", b"GIF89a")
    with pytest.raises(ProjectError, match="given by itself"):
        store.patch_prop("P", pid, {"omnitexture": {"settings": {"examples": {"front": "images/0001.png"}}}})
    assert store.patch_prop("P", pid, {"omnitexture": {"settings": {"chosen": True}}})["omnitexture"]["settings"]["examples"] \
        == {"front": newer, "left": left}, "another setting changed: the pictures stay"

    # The prop's alone, saved with it; a path that is none of the folder's is not believed.
    assert "examples" not in store.add_prop("P", "Crate")["omnitexture"]["settings"]
    again = ProjectStore(tmp_path / "projects")
    assert again.get_prop("P", pid)["omnitexture"]["settings"]["examples"] == {"front": newer, "left": left}
    file = tmp_path / "projects" / "P" / "project.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    edited = next(p for p in data["props"] if p["id"] == pid)["omnitexture"]["settings"]["examples"]
    edited.update({"front": "../../secrets.png", "back": "images/0001.png", "up": left})
    file.write_text(json.dumps(data), encoding="utf-8")
    assert ProjectStore(tmp_path / "projects").get_prop("P", pid)["omnitexture"]["settings"]["examples"] == {"left": left}

    # Taken out: the prop's own again, the file gone; one never given changes nothing.
    store = ProjectStore(tmp_path / "projects")
    assert "examples" not in store.take_omnitexture_example("P", pid, "left")["omnitexture"]["settings"]
    assert not (prop_dir / left).exists()
    assert shown() == [("front", "mesh/views/0_front.png", False), ("back", "mesh/views/1_back.png", False)]
    assert "examples" not in store.take_omnitexture_example("P", pid, "right")["omnitexture"]["settings"]

    # A model of the artist's own has no pictures - the file it came from is none: the one given is all the
    # painter goes by.
    own = store.add_prop("P", "Mine")["id"]
    own_ctx = dataclasses.replace(ctx, prop_id=own, prop_dir=store.prop_dir("P", own))
    (own_ctx.prop_dir / "mesh" / "import_001").mkdir(parents=True)
    (own_ctx.prop_dir / "mesh" / "import_001" / "dragon.obj").write_text("v 0 0 0", encoding="utf-8")
    store.apply_stage_patch("P", own, "mesh", {"glb": "mesh/imported_001.glb", "source": "mesh/import_001/dragon.obj",
                                               "imported": {"materials": [], "warnings": [], "skipped": [], "overrides": {}}})
    assert projects.made_from_one_picture(store.get_prop("P", own)) is None
    assert omnitexture.examples_of(own_ctx, store.get_prop("P", own)) == []
    assert omnitexture.examples_shown(own_ctx.prop_dir, store.get_prop("P", own)) == []
    given = store.give_omnitexture_example("P", own, "front", PNG)
    rel = given["omnitexture"]["settings"]["examples"]["front"]
    assert omnitexture.examples_of(own_ctx, given) == [("front", store.prop_dir("P", own) / rel)]
    assert omnitexture.examples_shown(store.prop_dir("P", own), given) == [{"side": "front", "path": rel, "given": True}]


def test_the_page_gives_and_takes_an_example_picture_but_not_while_the_prop_is_painted(api: Any) -> None:
    """GET / PUT / DELETE .../omnitexture/examples: what the four slots show and change. A job of the prop is
    reading them: 409 until it is done."""
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    pid = _meshed(client, app, "Guy", chosen=False)
    url = f"/api/projects/Demo/props/{pid}/omnitexture/examples"
    assert client.get(url).json() == {"examples": []}
    put = client.put(f"{url}/front", content=PNG)
    assert put.status_code == 200, put.text
    rel = put.json()["prop"]["omnitexture"]["settings"]["examples"]["front"]
    assert put.json()["examples"] == [{"side": "front", "path": rel, "given": True}] == client.get(url).json()["examples"]
    assert client.get(f"/files/Demo/props/{pid}/{rel}").content == PNG, "the page shows it from the prop's folder"
    assert client.put(f"{url}/above", content=PNG).status_code == 400
    assert client.put(f"{url}/back", content=b"not a picture").status_code == 415
    assert client.put(f"/api/projects/Demo/props/p_none/omnitexture/examples/front", content=PNG).status_code == 404
    hub = app.state.hub
    active = hub.jobs.active_props
    hub.jobs.active_props = lambda project, stage=None: {pid} if stage == "omnitexture" else active(project, stage)
    try:
        assert client.put(f"{url}/back", content=PNG).status_code == 409
        assert client.delete(f"{url}/front").status_code == 409
    finally:
        hub.jobs.active_props = active
    gone = client.delete(f"{url}/front")
    assert gone.status_code == 200 and gone.json()["examples"] == []
    assert "examples" not in gone.json()["prop"]["omnitexture"]["settings"]


def test_a_new_model_makes_the_omnitexture_stale_and_a_new_omnitexture_the_bake(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    pid = store.add_prop("P", "Barrel")["id"]
    ready_to_bake(store, "P", pid)
    store.apply_stage_patch("P", pid, "projection", {"glb": "projection/bake_001/projection.glb",
                                                     "source_mesh": "mesh/mesh.glb"})
    store.set_thumb("P", pid, "omnitexture", PNG)
    assert store.get_prop("P", pid)["thumbs"]["omnitexture"]["path"] == "thumbs/omnitexture.png"

    # An Omni-Texture the prop does not use (not chosen) changes nothing of its bake.
    _give_omnitexture(store, "P", pid)
    prop = store.get_prop("P", pid)
    assert prop["omnitexture"]["glb"] == ST and prop["omnitexture"]["stale"] is False
    assert omnitexture_fresh(prop) and not omnitexture_used(prop) and high_poly(prop) == "mesh/mesh.glb"
    assert prop["projection"]["stale"] is False
    assert "omnitexture" not in prop["thumbs"], "its snapshot is drawn again"

    store.patch_prop("P", pid, {"omnitexture": {"settings": {"chosen": True}}})
    assert high_poly(store.get_prop("P", pid)) == ST
    second = _give_omnitexture(store, "P", pid, number=2)
    prop = store.get_prop("P", pid)
    assert prop["projection"]["stale"] is True, "the bake reads the Omni-Texture's colours: bake again"
    assert prop["retopo"]["stale"] is False, "Retopo reads the 3D model, which did not change"
    assert high_poly(prop) == second

    # Pixal3D always writes mesh/mesh.glb: the flag says what the path cannot.
    prop = store.apply_stage_patch("P", pid, "mesh", {"glb": "mesh/mesh.glb"})
    assert prop["omnitexture"]["stale"] is True and not omnitexture_fresh(prop)
    assert high_poly(prop) == "mesh/mesh.glb", "a stale Omni-Texture is not baked"
    # A result says itself whether its 3D model changed while it was painted (like a bake).
    stale = store.apply_stage_patch("P", pid, "omnitexture", {"glb": ST, "stale": True})
    assert stale["omnitexture"]["stale"] is True
    assert store.apply_stage_patch("P", pid, "omnitexture", {"glb": ST})["omnitexture"]["stale"] is False
    # A model of another path (an import) shows by source_mesh too.
    prop = store.apply_stage_patch("P", pid, "mesh", {"glb": "mesh/imported_001.glb"})
    prop["omnitexture"]["stale"] = False
    assert not omnitexture_fresh(prop)


def test_a_repaint_or_a_fade_never_makes_a_stale_omnitexture_fresh(tmp_path: Path) -> None:
    """The 3D model is made again while a repaint is faded (or put on): the fade's patch was written from the prop
    as it was before, "stale": false. The Omni-Texture stays stale; one made anew is fresh."""
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    pid = store.add_prop("P", "Barrel")["id"]
    ready_to_bake(store, "P", pid)
    first = _give_omnitexture(store, "P", pid)
    store.apply_stage_patch("P", pid, "mesh", {"glb": "mesh/mesh.glb"})
    assert store.get_prop("P", pid)["omnitexture"]["stale"] is True
    second = "omnitexture/ot_002/omnitexture.glb"
    store.apply_stage_patch("P", pid, "omnitexture", {"glb": second, "steps": [first, second], "stale": False,
                                                       "repaints": [repaint_record(second)]})
    assert store.get_prop("P", pid)["omnitexture"]["stale"] is True
    _give_omnitexture(store, "P", pid, number=3, steps=[], repaints=[], stale=False)
    assert store.get_prop("P", pid)["omnitexture"]["stale"] is False


def test_older_omnitexture_folders_are_tidied_away(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    pid = store.add_prop("P", "Barrel")["id"]
    folder = store.prop_dir("P", pid) / "omnitexture"
    for name in ("ot_001", "ot_002", "ot_003", "ot_010.tmp", "other"):
        (folder / name).mkdir(parents=True)
    _give_omnitexture(store, "P", pid, number=4)
    assert sorted(p.name for p in folder.iterdir()) == ["ot_003", "ot_004", "ot_010.tmp", "other"]
    assert KEEP_OMNITEXTURES == 2
    # A result in an older folder than the newest one there keeps its own folder.
    (folder / "ot_009").mkdir()
    _give_omnitexture(store, "P", pid, number=5)
    assert sorted(p.name for p in folder.iterdir()) == ["ot_005", "ot_009", "ot_010.tmp", "other"]


# ---- the job: the Qwen adapter ------------------------------------------------------------------------------------

class FakePaint:
    """Stands in for omnitexture.run: writes omnitexture/ot_NNN/omnitexture.glb (a copy of mesh.glb) and a view,
    remembers each call; `fail` makes it say a problem instead; `during(ctx)` runs while it works."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail = ""
        self.during: Callable[[StageContext], None] | None = None

    async def __call__(self, ctx: StageContext, prop: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"prop": ctx.prop_id, "stage": ctx.stage, "params": dict(params), "base_url": ctx.base_url})
        if self.during is not None:
            self.during(ctx)
        if self.fail:
            raise StageError(self.fail)
        ctx.report(0.5, "Painting view 4 of 8…")
        await asyncio.sleep(0.05)
        out = ctx.prop_dir / "omnitexture" / f"ot_{len(self.calls):03d}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "omnitexture.glb").write_bytes((ctx.prop_dir / prop["mesh"]["glb"]).read_bytes())
        (out / "view_1.png").write_bytes(PNG)
        return {"glb": ctx.rel(out / "omnitexture.glb"), "source_mesh": prop["mesh"]["glb"],
                "views": [ctx.rel(out / "view_1.png")], "stats": {"seconds": 3.5}}


@pytest.fixture
def paint(monkeypatch: pytest.MonkeyPatch) -> FakePaint:
    fake = FakePaint()
    monkeypatch.setattr(omnitexture, "run", fake)
    return fake


def _meshed(client: TestClient, app: Any, name: str, chosen: bool = True) -> str:
    pid = client.post("/api/projects/Demo/props", json={"name": name}).json()["id"]
    store = app.state.hub.store
    glb = store.prop_dir("Demo", pid) / "mesh" / "mesh.glb"
    glb.parent.mkdir(parents=True, exist_ok=True)
    glb.write_bytes(f"glTF of {name}".encode())
    store.apply_stage_patch("Demo", pid, "mesh", {"glb": "mesh/mesh.glb"})
    assert client.patch(f"/api/projects/Demo/props/{pid}",
                        json={"omnitexture": {"settings": {"chosen": chosen}}}).status_code == 200
    return pid


def _job(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    job = client.post("/api/jobs", json=body)
    assert job.status_code == 200, job.text
    return _poll(client, f"/api/jobs/{job.json()['id']}", lambda j: j["status"], FINISHED)


def test_a_omnitexture_job_runs_on_qwen_for_the_chosen_props(api: Any, paint: FakePaint,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from spellcast.adapters import qwen

    monkeypatch.setattr(qwen, "_holding", "turbo")      # (the test's Qwen-Image never tells it: launch_spec)
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    barrel, crate = _meshed(client, app, "Barrel"), _meshed(client, app, "Crate")
    # Images settings the Images stage would refuse (the full model is not downloaded): not this stage's business.
    client.patch(f"/api/projects/Demo/props/{barrel}", json={"images": {"settings": {"qwen_model": "full"}}})
    refused = client.post("/api/jobs", json={"stage": "images", "project": "Demo", "prop_ids": [barrel]})
    assert refused.status_code == 400

    job = _job(client, {"stage": "omnitexture", "project": "Demo", "prop_ids": [barrel, crate]})
    assert job["status"] == "done" and job["tool"] == paths.QWEN, job
    # The props of the model Qwen-Image holds first (QwenAdapter.prop_order): a fresh one holds the Turbo.
    assert job["prop_ids"] == [crate, barrel]
    assert [(c["prop"], c["stage"]) for c in paint.calls] == [(crate, "omnitexture"), (barrel, "omnitexture")]
    port = client.get("/api/status").json()["tools"][paths.QWEN]["port"]
    assert all(c["base_url"] == f"http://127.0.0.1:{port}" for c in paint.calls), "Qwen-Image's own server"
    assert paint.calls[0]["params"] == {"chosen": True, "detail": "detailed", "detail_boldness": 0.25}
    prop = next(p for p in client.get("/api/projects/Demo").json()["props"] if p["id"] == barrel)
    assert prop["omnitexture"]["glb"] == "omnitexture/ot_002/omnitexture.glb"
    assert prop["omnitexture"]["views"] == ["omnitexture/ot_002/view_1.png"]
    assert (prop["omnitexture"]["stale"], prop["omnitexture"]["source_mesh"]) == (False, "mesh/mesh.glb")
    assert prop["omnitexture"]["settings"] == {"chosen": True, "detail": "detailed", "detail_boldness": 0.25}
    assert omnitexture_used(prop)
    assert client.get("/api/status").json()["stage_tools"]["omnitexture"] == [paths.QWEN]

    paint.fail = "Qwen-Image 2.1 could not paint this model."
    failed = _job(client, {"stage": "omnitexture", "project": "Demo", "prop_ids": [barrel]})
    assert failed["status"] == "error" and failed["errors"] == {barrel: paint.fail}
    kept = next(p for p in client.get("/api/projects/Demo").json()["props"] if p["id"] == barrel)["omnitexture"]
    assert kept["glb"] == "omnitexture/ot_002/omnitexture.glb", "a failed painting keeps the one before"


def test_omnitexture_and_images_jobs_take_turns_on_the_one_qwen(api: Any, paint: FakePaint) -> None:
    """Both stages run on Qwen-Image's one process: one job after the other, in the order they were queued, and the
    second one finds the tool loaded (not started again)."""
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    pid = _meshed(client, app, "Barrel")
    seen: list[tuple[str, int]] = []
    qwen = app.state.hub.procman.get(paths.QWEN)
    client.patch(f"/api/projects/Demo/props/{pid}", json={"images": {"settings": {"prompt": "a red barrel"}}})
    images = client.post("/api/jobs", json={"stage": "images", "project": "Demo", "prop_ids": [pid]}).json()
    paint.during = lambda ctx: seen.append((app.state.hub.jobs.get(images["id"])["status"], qwen.proc.pid))
    job = client.post("/api/jobs", json={"stage": "omnitexture", "project": "Demo", "prop_ids": [pid]}).json()
    assert job["status"] == "queued"
    images = _poll(client, f"/api/jobs/{images['id']}", lambda j: j["status"], FINISHED)
    first = qwen.proc.pid
    job = _poll(client, f"/api/jobs/{job['id']}", lambda j: j["status"], FINISHED)
    assert images["status"] == "done" and job["status"] == "done", (images, job)
    assert seen == [("done", first)], "it waited for the Images job, and found Qwen-Image loaded"
    assert client.get("/api/status").json()["tools"][paths.QWEN]["state"] == "ready"


def test_without_qwen_the_stage_is_refused_in_plain_words(tmp_path: Path) -> None:
    adapters = {"forge": FakeAdapter("forge", "images", True, tmp_path),
                "pixal3d": FakeAdapter("pixal3d", "mesh", True, tmp_path)}
    app = create_app(adapters, settings=make_settings(tmp_path), store=ProjectStore(tmp_path / "projects"),
                     static_dir=_static(tmp_path), logs_dir=tmp_path / "logs", gpu_probe=lambda: None)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.post("/api/projects", json={"name": "Demo"})
        pid = client.post("/api/projects/Demo/props", json={"name": "Barrel"}).json()["id"]
        assert client.get("/api/status").json()["stage_tools"]["omnitexture"] == []
        answer = client.post("/api/jobs", json={"stage": "omnitexture", "project": "Demo", "prop_ids": [pid]})
        assert answer.status_code == 409 and answer.json()["detail"] == NO_OMNITEXTURE
        assert "backend = qwen" in NO_OMNITEXTURE


# ---- Projection bakes the Omni-Texture's colours -------------------------------------------------------------------

def test_the_bake_reads_the_omnitexture_while_the_prop_is_chosen(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    pid = store.add_prop("P", "Barrel")["id"]
    prop_dir = ready_to_bake(store, "P", pid)
    ctx = types.SimpleNamespace(prop_dir=prop_dir)
    assert projection._inputs(ctx, store.get_prop("P", pid)) == ("mesh/mesh.glb", "retopo/retopo.obj")
    _give_omnitexture(store, "P", pid)
    assert projection._inputs(ctx, store.get_prop("P", pid))[0] == "mesh/mesh.glb", "made, but not chosen"
    store.patch_prop("P", pid, {"omnitexture": {"settings": {"chosen": True}}})
    assert projection._inputs(ctx, store.get_prop("P", pid)) == (ST, "retopo/retopo.obj")
    (prop_dir / ST).unlink()
    with pytest.raises(StageError, match="Omni-Texture of this prop .* is missing"):
        projection._inputs(ctx, store.get_prop("P", pid))
    store.apply_stage_patch("P", pid, "mesh", {"glb": "mesh/mesh.glb"})      # stale now: the 3D model again
    assert projection._inputs(ctx, store.get_prop("P", pid))[0] == "mesh/mesh.glb"


def test_a_projection_job_bakes_the_omnitexture_and_records_it(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    store.create_project("Demo")
    pid = store.add_prop("Demo", "Barrel")["id"]
    prop_dir = ready_to_bake(store, "Demo", pid)
    _give_omnitexture(store, "Demo", pid)
    store.patch_prop("Demo", pid, {"omnitexture": {"settings": {"chosen": True}}})

    async def main() -> None:
        adapters = {paths.IMESH: FakeImesh(tmp_path, "--bake-seconds", "0.5")}
        async with manager(tmp_path, adapters) as pm:
            queue = JobQueue(pm, store, pm.settings, adapters, pm.client)
            queue.start()
            final, _, _ = await _follow_job(queue, (await queue.submit("projection", "Demo", [pid]))["id"], pm)
            assert final["status"] == "done", final
            asked = (await pm.client.get(f"{pm.get(paths.IMESH).base_url}/fake/bakes")).json()
            assert asked[-1]["request"]["high"] == str((prop_dir / ST).resolve())
            await queue.close()

    asyncio.run(main())
    baked = store.get_prop("Demo", pid)["projection"]
    assert (baked["source_mesh"], baked["stale"]) == (ST, False)


# ---- the painting loop with the albedo add-on ----------------------------------------------------------------------

def _maps_named(request: dict[str, Any]) -> None:
    """A worker's command that writes a model names the model whose other maps it holds, and that one is there."""
    if request["cmd"] in ("finish", "with_maps") or request["cmd"] == "fades" and any(request.get("outs") or ()):
        assert Path(request["maps"]).is_file(), request


class FakeWorker:
    """Stands in for omnitexture.Worker: two views, every command answered and remembered in `calls`. `paints`: how
    much of the model a view paints, where not half."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.work = Path()
        self.paints: dict[int, float] = {}

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(request)
        cmd = request["cmd"]
        _maps_named(request)
        if cmd == "load":
            self.work = Path(request["work"])
            return {"views": ["front", "back"]}
        if cmd == "view":
            assert request["mask"] is False, "what Qwen-Image is given never waits for the plan"
            k = request["index"]
            name = ("front", "back")[k]
            files = {key: self.work / f"{k}_{name}_{key}.png" for key in ("render", "model")}
            for path in files.values():
                path.write_bytes(PNG)
            return {**{key: str(path) for key, path in files.items()}, "name": name, "side": name, "object": 0.5}
        if cmd == "mask":
            k = request["index"]
            path = self.work / f"{k}_{('front', 'back')[k]}_mask.png"
            path.write_bytes(PNG)
            return {"mask": str(path), "views": [{"index": k, "paint": self.paints.get(k, 0.5)}]}
        if cmd == "project":
            for kept in ("keep", "layer"):
                if request.get(kept):
                    Path(request[kept]).write_bytes(PNG)
            return {"painted": 10, "done": 0.5}
        if cmd == "mirror":
            Path(request["out"]).write_bytes(b"mirrored " + Path(request["picture"]).read_bytes())
            return {"picture": request["out"]}
        if cmd == "texture":
            return {"texture": [4, 4]}
        if cmd == "with_maps":                      # (the base colour is what tells the models apart here)
            Path(request["out"]).write_bytes(Path(request["model"]).read_bytes())
            return {}
        if cmd == "together":
            Path(request["out"]).write_bytes(PNG)
            return {"picture": request["out"]}
        if cmd == "blur":
            made = [Path(request["out"]) / f"{n}-{Path(p).stem}.png" for n, p in enumerate(request["pictures"], 3)]
            for path in made:
                path.write_bytes(PNG)
            return {"pictures": [str(path) for path in made]}
        Path(request["out"]).write_bytes(b"glTF")
        return {"glb": request["out"], "stats": {"painted": 0.9}}

    def alive(self) -> bool:
        return not getattr(self, "stopped", False)

    def stop(self) -> None:
        pass


class FakeAlbedo:
    """Stands in for qwen.albedo (and albedo_ready: `ready`): copies the picture to `out`, remembers each call;
    `fail[k]` makes the k-th call raise that error instead."""

    def __init__(self, ready: bool = True) -> None:
        self.ready = ready
        self.calls: list[tuple[str, str, str]] = []
        self.fail: dict[int, Exception] = {}

    async def __call__(self, ctx: StageContext, picture: Path, out: Path, model: str) -> Path:
        self.calls.append((picture.name, out.name, model))
        if (error := self.fail.get(len(self.calls) - 1)) is not None:
            raise error
        out.write_bytes(picture.read_bytes())
        return out


class FakeSheetWorker(FakeWorker):
    """A worker that lays its views out together: `sheets` (lists of view indices), each a picture of `side`."""

    NAMES = ("front", "back", "front_right", "front_left")

    def __init__(self, sheets: list[list[int]], side: int = 1536) -> None:
        super().__init__()
        self.sheets, self.side = sheets, side

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        cmd = request["cmd"]
        if cmd == "load":
            self.calls.append(request)
            self.work = Path(request["work"])
            count = max(max(views) for views in self.sheets) + 1
            return {"views": list(self.NAMES[:count]),
                    "sheets": [{"size": self.side if len(views) > 1 else 1024, "views": views, "scale": 1.0}
                               for views in self.sheets]}
        if cmd == "sheet":
            assert request["mask"] is False, "what Qwen-Image is given never waits for the plan"
            self.calls.append(request)
            j = request["index"]
            files = {key: self.work / f"sheet{j}_{key}.png" for key in ("render", "model")}
            for path in files.values():
                path.write_bytes(PNG)
            return {**{key: str(path) for key, path in files.items()}, "size": self.side, "scale": 1.0,
                    "views": [{"index": k, "name": self.NAMES[k], "side": self.NAMES[k].replace("_", " "),
                               "object": 0.1, "window": [10 + 100 * n, 20, 90, 200]}
                              for n, k in enumerate(self.sheets[j])]}
        if cmd == "mask":                           # by the picture's number, a view alone too
            self.calls.append(request)
            path = self.work / f"sheet{request['index']}_mask.png"
            path.write_bytes(PNG)
            return {"mask": str(path), "views": [{"index": k, "paint": self.paints.get(k, 0.5)}
                                                 for k in self.sheets[request["index"]]]}
        if cmd == "paint":
            self.calls.append(request)
            for path in [request.get("keep")] + [part.get(key) for part in request["views"]
                                                 for key in ("layer", "answer", "keep")]:
                if path:
                    Path(path).write_bytes(PNG)
            return {"painted": 10, "done": 0.5, "views": []}
        return super().call(request)


def _paint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, albedo: FakeAlbedo,
           params: dict[str, Any] | None = None,
           asked: list[dict[str, Any]] | None = None,
           own: tuple[str, ...] = (), worker: FakeWorker | None = None,
           card_side: int | None = None, had: Callable[[Path], dict[str, Any]] | None = None,
           workers: Callable[[], FakeWorker] | None = None,
           prop_dir: Path | None = None, textured: bool = True) -> tuple[dict[str, Any], FakeWorker, list[str]]:
    """omnitexture.run on a prop with a 3D model, Qwen-Image's painting and the worker played by fakes -> (the
    patch it returned, the worker, the warnings it gave the artist). params: the job's; asked: takes what
    Qwen-Image was asked, view by view; own: the prop's own pictures (mesh/views/); worker: another than the
    two-view FakeWorker; card_side: Qwen-Image's word for the largest sheet it draws (None: it does not say);
    had: makes the result the prop has before the job in its folder -> its "omnitexture" block; workers: makes
    each worker asked for (the job's, then the one that puts repaints on again); prop_dir: the prop's folder in a
    store (its 3D model there already), else one made here; textured: false for a 3D model made without its texture."""
    from spellcast.adapters import qwen

    async def generate(ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        if asked is not None:
            asked.append(body)
        drawn = Path(body["out_dir"]) / "0001.png"
        drawn.write_bytes(PNG)
        return {"images": [str(drawn)]}

    async def albedo_ready(ctx: StageContext) -> bool:
        return albedo.ready

    async def sheet_side(ctx: StageContext) -> int | None:
        return card_side

    worker = worker or FakeWorker()
    monkeypatch.setattr(omnitexture, "Worker", workers or (lambda: worker))
    monkeypatch.setattr(qwen, "generate", generate)
    monkeypatch.setattr(qwen, "albedo", albedo)
    monkeypatch.setattr(qwen, "albedo_ready", albedo_ready)
    monkeypatch.setattr(qwen, "sheet_side", sheet_side)
    prop_dir = prop_dir or tmp_path / "prop"
    (prop_dir / "mesh" / "views").mkdir(parents=True, exist_ok=True)
    (prop_dir / "mesh" / "mesh.glb").write_bytes(b"glTF")
    for name in own:
        (prop_dir / "mesh" / "views" / name).write_bytes(PNG)
    warnings: list[str] = []
    ctx = StageContext(project="P", prop_id="p1", prop_dir=prop_dir, base_url="http://qwen", client=None,  # type: ignore[arg-type]
                       settings={}, report=lambda f, m: None, cancelled=lambda: False, stage="omnitexture",
                       warn=warnings.append)
    prop = {"mesh": {"glb": "mesh/mesh.glb", **({} if textured else {"textured": False})},
            **({"omnitexture": had(prop_dir)} if had else {})}
    patch = asyncio.run(omnitexture.run(ctx, prop, {"seed": 5, **(params or {})}))
    return patch, worker, warnings


def _touched_up(prop_dir: Path) -> dict[str, Any]:
    """A prop the artist touched up without an Omni-Texture: its own texture (ot_001, painted by hand), a part
    masked and painted again twice (ot_002; ot_003, painted by hand too, faded 3 times as far) -> its block."""
    steps = _repainted(prop_dir, 2)
    _hand_painted(prop_dir, steps[0])
    _hand_painted(prop_dir, steps[2])
    return {"glb": steps[2], "source_mesh": "mesh/mesh.glb", "stale": False, "views": [], "steps": steps,
            "repaints": [repaint_record(steps[1], under=steps[0]), repaint_record(steps[2], fade=3.0, under=steps[1])]}


def test_what_the_artist_painted_and_had_painted_again_stays_on_top_of_a_new_omnitexture(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A job paints a prop that was touched up before (its own texture, or an earlier Omni-Texture): the hand
    paint on the result goes over the job's views as the model is written, and the repaints are put on again
    over that, oldest first, each with its fade and its step's hand paint - the prop shows the last one, and
    Ctrl+Z steps back through them to the Omni-Texture as the job made it."""
    made: list[FakeFades] = []
    prop_dir = tmp_path / "prop"
    try:
        patch, _worker, warnings = _paint(tmp_path, monkeypatch, FakeAlbedo(), had=_touched_up,
                                          workers=lambda: made.append(FakeFades()) or made[-1])
    finally:
        omnitexture.close_fades()
    st = "omnitexture/ot_{:03d}/omnitexture.glb".format
    assert patch["views"] == ["omnitexture/ot_004/views/0-front/answer.png", "omnitexture/ot_004/views/1-back/answer.png"]
    job, again = made
    finish = job.calls[-1]
    assert (finish["cmd"], Path(finish["out"]).name) == ("finish", "omnitexture.glb")
    assert Path(finish["hand_paint"]) == prop_dir / "omnitexture/ot_001/hand-paint.png"
    # Every model the job makes holds the other maps of the model the prop showed (painted by hand there or not).
    assert Path(finish["maps"]) == prop_dir / st(3)
    assert Path(finish["unpainted"]).name == "unpainted.glb" and Path(finish["unpainted"]).parent.name == "ot_004.tmp"
    assert (prop_dir / "omnitexture/ot_004/hand-paint.png").read_bytes() == b"paint of " + st(1).encode(), \
        "kept with the new result: a view taken off lays it on again"
    # The repaints: a worker of their own loads the job's result and puts both on, the second with its hand paint.
    assert [call["cmd"] for call in again.calls] == ["load", "fades"]
    assert Path(again.calls[0]["glb"]) == prop_dir / st(4)
    asked = again.calls[1]["repaints"]
    assert [Path(ask["picture"]) for ask in asked] == [prop_dir / f"omnitexture/ot_00{n}/retouch/projected.png" for n in (2, 3)]
    assert [ask["fade"] for ask in asked] == [1.0, 3.0]
    assert ["hand_paint" in ask for ask in asked] == [False, True]
    assert Path(again.calls[1]["maps"]) == prop_dir / st(3)
    assert again.stopped is True, "let go at once: the job's next prop needs the memory"
    assert (patch["glb"], patch["steps"]) == (st(6), [st(4), st(5), st(6)])
    assert patch["repaints"] == [repaint_record(st(5), under=st(4)), repaint_record(st(6), fade=3.0, under=st(5))]
    assert (patch["bases"], warnings, patch["stats"]["warning"]) == ([], [], None)
    assert all((prop_dir / step).is_file() for step in patch["steps"])


def test_a_new_omnitexture_starts_clean_when_the_work_before_was_on_another_3d_model(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What was painted on a 3D model made again since has another shape under it: nothing of it goes onto the
    new Omni-Texture. A repaint whose kept pictures are gone is left out with the ones after it, and the artist is
    told how many. When the repaints cannot be put on (the worker fails), the prop's job fails and the prop keeps
    all it had: saved without them, the new result would have the old one's folders - the repaints - tidied away."""
    def stale(prop_dir: Path) -> dict[str, Any]:
        return {**_touched_up(prop_dir), "stale": True}

    made: list[FakeFades] = []
    workers = lambda: made.append(FakeFades()) or made[-1]     # noqa: E731
    patch, _worker, warnings = _paint(tmp_path / "a", monkeypatch, FakeAlbedo(), had=stale, workers=workers)
    assert (patch["glb"], patch["steps"], patch["repaints"]) == ("omnitexture/ot_004/omnitexture.glb", [], [])
    assert len(made) == 1 and "hand_paint" not in made[0].calls[-1] and warnings == []
    assert Path(made[0].calls[-1]["maps"]) == tmp_path / "a" / "prop" / "mesh" / "mesh.glb", "the 3D model's own maps"

    def first_gone(prop_dir: Path) -> dict[str, Any]:
        block = _touched_up(prop_dir)
        (prop_dir / "omnitexture/ot_002/retouch/request.json").unlink()
        return block

    made.clear()
    patch, _worker, warnings = _paint(tmp_path / "b", monkeypatch, FakeAlbedo(), had=first_gone, workers=workers)
    assert (patch["glb"], patch["steps"], patch["repaints"]) == ("omnitexture/ot_004/omnitexture.glb", [], [])
    assert len(made) == 1 and "hand_paint" in made[0].calls[-1], "the hand paint on the result still goes on"
    assert Path(made[0].calls[-1]["maps"]) == tmp_path / "b" / "prop" / "omnitexture/ot_003/omnitexture.glb"
    assert warnings == [omnitexture.LEFT_BEHIND.format(count=2)] and patch["stats"]["warning"] == warnings[0]

    class Refusing(FakeFades):
        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if request["cmd"] == "fades":
                raise StageError("The worker stopped.")
            return super().call(request)

    made.clear()
    try:
        with pytest.raises(StageError) as refused:
            _paint(tmp_path / "c", monkeypatch, FakeAlbedo(), had=_touched_up,
                   workers=lambda: made.append(Refusing()) or made[-1])
    finally:
        omnitexture.close_fades()
    assert str(refused.value) == omnitexture.NOT_KEPT.format(why="The worker stopped")
    folder = tmp_path / "c" / "prop" / "omnitexture"
    assert sorted(entry.name for entry in folder.iterdir()) == ["ot_001", "ot_002", "ot_003"], \
        "the new result is gone again, what the prop had is all there"
    assert all((folder / f"ot_00{n}" / "retouch" / "projected.png").is_file() for n in (2, 3))


def test_a_carried_omnitexture_keeps_every_folder_its_steps_need_when_the_old_ones_are_tidied(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The job's patch as the store takes it (apply_stage_patch tidies the prop's older folders away): the new
    result and the repaints put on again stay, each with the pictures a later fade or Ctrl+Z needs; what the
    prop had before - the folders the repaints were carried from - goes."""
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    pid = store.add_prop("P", "Guy")["id"]
    prop_dir = store.prop_dir("P", pid)
    (prop_dir / "mesh").mkdir(parents=True)
    (prop_dir / "mesh" / "mesh.glb").write_bytes(b"glTF")
    store.apply_stage_patch("P", pid, "mesh", {"glb": "mesh/mesh.glb"})
    store.apply_stage_patch("P", pid, "omnitexture", _touched_up(prop_dir))
    made: list[FakeFades] = []
    try:
        patch, _worker, _warnings = _paint(tmp_path, monkeypatch, FakeAlbedo(), prop_dir=prop_dir,
                                           had=lambda _dir: store.get_prop("P", pid)["omnitexture"],
                                           workers=lambda: made.append(FakeFades()) or made[-1])
    finally:
        omnitexture.close_fades()
    prop = store.apply_stage_patch("P", pid, "omnitexture", patch)
    block = prop["omnitexture"]
    st = "omnitexture/ot_{:03d}/omnitexture.glb".format
    assert (block["glb"], block["steps"]) == (st(6), [st(4), st(5), st(6)]) and len(block["views"]) == 2
    assert sorted(entry.name for entry in (prop_dir / "omnitexture").iterdir()) == ["ot_004", "ot_005", "ot_006"]
    for step in block["steps"]:
        assert (prop_dir / step).is_file()
    for record in block["repaints"]:
        assert omnitexture._kept_pictures(prop_dir, record["glb"]) and (prop_dir / record["under"]).is_file()
    assert store.omnitexture_step("P", pid, st(4))["omnitexture"]["glb"] == st(4), "Ctrl+Z to the job's own result"


def test_a_prop_gets_a_result_of_its_own_texture_to_paint_and_mask_without_a_omnitexture(api: Any) -> None:
    """The page's tools on a prop that was never OmniTextured (POST .../omnitexture/own): its 3D model, copied,
    becomes the first step of a result without views. Nothing uses it until something is painted or painted
    again on it - then Projection bakes it, chosen or not. Asked again it stays; made on a 3D model that was
    made again since, it is begun anew; an Omni-Texture a job painted is never replaced by it."""
    from spellcast.projects import high_poly, omnitexture_own, omnitexture_used

    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    store = app.state.hub.store
    pid = _meshed(client, app, "Guy", chosen=False)
    url = f"/api/projects/Demo/props/{pid}/omnitexture"
    store.apply_stage_patch("Demo", pid, "projection", {"glb": "projection/bake.glb", "stale": False})
    begun = client.post(f"{url}/own")
    assert begun.status_code == 200, begun.text
    prop = begun.json()["prop"]
    block = prop["omnitexture"]
    first = "omnitexture/ot_001/omnitexture.glb"
    assert (block["glb"], block["source_mesh"], block["views"], block["steps"], block["stale"], block["painted"]) == \
        (first, "mesh/mesh.glb", [], [], False, False)
    prop_dir = store.prop_dir("Demo", pid)
    assert (prop_dir / first).read_bytes() == b"glTF of Guy"
    assert os.stat(prop_dir / first).st_nlink == 1, "a copy: the 3D stage writes mesh.glb anew in place"
    assert omnitexture_own(prop) and not omnitexture_used(prop) and high_poly(prop) == "mesh/mesh.glb"
    assert prop["projection"]["stale"] is False, "a tool taken up and nothing painted: the bake stays as it is"
    assert client.post(f"{url}/own").json()["prop"]["omnitexture"]["glb"] == first, "asked again: the one it has"
    # The mask is taken for it like for any result, and a hand painting saved makes it the model the bake reads.
    assert client.put(f"{url}/mask", params={"glb": first}, content=PNG).status_code == 200
    painted = store.omnitexture_painted("Demo", pid, first)
    assert painted["omnitexture"]["painted"] is True and omnitexture_used(painted) and high_poly(painted) == first
    assert painted["projection"]["stale"] is True
    assert omnitexture_used({**painted, "omnitexture": {**painted["omnitexture"], "settings": {"chosen": True}}})
    # A part painted again counts the same (no hand paint).
    repainted = {**prop, "omnitexture": {**block, "repaints": [repaint_record("omnitexture/ot_002/omnitexture.glb", under=first)]}}
    assert omnitexture_used(repainted)
    # The 3D model made again: what was painted lay on the earlier one - not used, and begun anew when asked.
    store.apply_stage_patch("Demo", pid, "mesh", {"glb": "mesh/mesh.glb"})
    stale = store.get_prop("Demo", pid)
    assert stale["omnitexture"]["stale"] is True and high_poly(stale) == "mesh/mesh.glb"
    anew = client.post(f"{url}/own").json()["prop"]["omnitexture"]
    assert (anew["glb"], anew["stale"], anew["painted"], anew["steps"]) == ("omnitexture/ot_002/omnitexture.glb", False, False, [])
    # A job's Omni-Texture stays, fresh or not: the tools paint that.
    other = _meshed(client, app, "Barrel")
    made = _give_omnitexture(store, "Demo", other)
    assert client.post(f"/api/projects/Demo/props/{other}/omnitexture/own").json()["prop"]["omnitexture"]["glb"] == made
    assert not omnitexture_own(store.get_prop("Demo", other))
    # No 3D model: nothing to begin on.
    bare = client.post("/api/projects/Demo/props", json={"name": "Idea"}).json()["id"]
    assert client.post(f"/api/projects/Demo/props/{bare}/omnitexture/own").status_code == 409
    # Never beside a job, a fade or a hand painting of the same prop: each writes the prop's next result folder.
    hub = app.state.hub
    fresh = _meshed(client, app, "Crate", chosen=False)
    own = f"/api/projects/Demo/props/{fresh}/omnitexture/own"
    hub.fading.add(("Demo", fresh))
    assert client.post(own).status_code == 409
    hub.fading.discard(("Demo", fresh))
    hub.painting[("Demo", fresh)] += 1
    assert client.post(own).status_code == 409
    hub.painting[("Demo", fresh)] -= 1
    active = hub.jobs.active_props
    hub.jobs.active_props = lambda project, stage=None: {fresh}
    assert client.post(own).status_code == 409
    hub.jobs.active_props = active
    assert store.get_prop("Demo", fresh)["omnitexture"]["glb"] is None, "nothing was begun meanwhile"
    seen: list[bool] = []
    begin = omnitexture.begin_own

    def watched(prop_dir: Path, prop: dict[str, Any]) -> dict[str, Any]:
        seen.append(("Demo", fresh) in hub.fading)
        return begin(prop_dir, prop)

    omnitexture.begin_own = watched
    try:
        assert client.post(own).status_code == 200
    finally:
        omnitexture.begin_own = begin
    assert seen == [True] and ("Demo", fresh) not in hub.fading, "marked as being changed while it is made"


def _projections(worker: FakeWorker) -> list[dict[str, Any]]:
    return [{k: Path(v).name if isinstance(v, str) and v.endswith((".png", ".webp")) else v for k, v in call.items()}
            for call in worker.calls if call["cmd"] == "project"]


def test_a_result_is_composed_again_from_what_its_job_put_on(tmp_path: Path) -> None:
    """The add-on's answer as it is; in the painting's colour for a result from when it went on so (its stats
    "albedo" say "painting"); the painting itself for one made without the add-on."""
    (tmp_path / "albedo.png").write_bytes(PNG)
    albedo, painting = str(tmp_path / "albedo.png"), str(tmp_path / "answer.png")
    assert omnitexture._painted_with(tmp_path, "albedo") == {"picture": albedo}
    assert omnitexture._painted_with(tmp_path, "painting") == {"picture": albedo, "colour": painting}
    assert omnitexture._painted_with(tmp_path, None) == {"picture": painting}


def test_each_painted_view_goes_onto_the_model_as_albedo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    albedo = FakeAlbedo()
    patch, worker, warnings = _paint(tmp_path, monkeypatch, albedo)
    assert albedo.calls == [("answer.png", "albedo.png", "turbo")] * 2
    # the add-on's answer as it is - not in the painting's colour, whose highlights are pale -, and what went on is kept
    assert _projections(worker) == [{"cmd": "project", "index": k, "picture": "albedo.png",
                                     "keep": "projected.png", "layer": "layer.webp"} for k in (0, 1)]
    assert patch["views"] == ["omnitexture/ot_001/views/0-front/answer.png", "omnitexture/ot_001/views/1-back/answer.png"]
    assert patch["projected"] == ["omnitexture/ot_001/views/0-front/projected.png",
                                  "omnitexture/ot_001/views/1-back/projected.png"]
    # each view's share alone, for the page to show on the model
    assert patch["layers"] == ["omnitexture/ot_001/views/0-front/layer.webp",
                               "omnitexture/ot_001/views/1-back/layer.webp"]
    assert (patch["stats"]["albedo"], patch["stats"]["warning"], warnings) == ("albedo", None, [])
    assert (tmp_path / "prop" / patch["projected"][1]).is_file() and (tmp_path / "prop" / patch["glb"]).is_file()
    assert (tmp_path / "prop" / patch["layers"][1]).is_file()


def _names(value: Any) -> Any:
    """A request with its paths as file names (two folders up for a view's own files)."""
    if isinstance(value, dict):
        return {key: _names(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_names(v) for v in value]
    if isinstance(value, str) and value.endswith((".png", ".webp")):
        return "/".join(Path(value).parts[-3:])
    return value


def test_views_laid_out_together_are_painted_in_one_picture_and_go_on_view_by_view(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker lays the front and the back out in one sheet (painted together, the views
    agree in colour): Qwen-Image is asked once, for a picture of the sheet's size whose words name both views; its
    lighting is taken off once; the worker gets the sheet's picture with, per view, where to keep that view's own
    cut of the painting, of what went on, and its layer. The page finds the sheet by its views' folders."""
    asked: list[dict[str, Any]] = []
    albedo = FakeAlbedo()
    worker = FakeSheetWorker([[0, 1]], side=1536)
    patch, _, warnings = _paint(tmp_path, monkeypatch, albedo, asked=asked, worker=worker, card_side=2048,
                                params={"sheet_side": 2048})
    assert worker.calls[0]["together"] == list(range(1024, 2049, 128)), "the test's: up to what the card draws"
    assert [call["cmd"] for call in worker.calls] == ["load", "sheet", "mask", "paint", "finish"]
    assert len(asked) == 1 and (asked[0]["width"], asked[0]["height"]) == (1536, 1536)
    assert asked[0]["prompt"].count("(viewed from the front and from the back)") == 1
    sheet = "omnitexture/ot_001/sheets/1"
    assert [Path(p).name for p in asked[0]["ref_images"]] == ["1-render.png", "model.png"]
    assert Path(asked[0]["init_image"]).parent.name == "1" and "mask_image" not in asked[0]
    # a sheet of a textured model starts from it, one step in (a view alone: from its depth map, all of it anew)
    assert (Path(asked[0]["init_image"]).name, asked[0]["strength"]) == ("model.png", omnitexture.SHEET_STRENGTH)
    assert albedo.calls == [("answer.png", "albedo.png", "turbo")]
    assert _names(worker.calls[3]) == {
        "cmd": "paint", "index": 0, "picture": "sheets/1/albedo.png",
        "keep": "sheets/1/projected.png", "painting": "sheets/1/answer.png",
        "views": [{"index": 0, "layer": "views/0-front/layer.webp", "answer": "views/0-front/answer.png",
                   "keep": "views/0-front/projected.png"},
                  {"index": 1, "layer": "views/1-back/layer.webp", "answer": "views/1-back/answer.png",
                   "keep": "views/1-back/projected.png"}]}
    views = ["omnitexture/ot_001/views/0-front", "omnitexture/ot_001/views/1-back"]
    assert patch["views"] == [f"{view}/answer.png" for view in views]
    assert patch["projected"] == [f"{view}/projected.png" for view in views]
    assert patch["layers"] == [f"{view}/layer.webp" for view in views]
    assert patch["sheets"] == [{"folder": sheet, "views": views}] and warnings == []
    prop = tmp_path / "prop"
    for kept in ("1-render.png", "model.png", "2-mask.png", "answer.png", "albedo.png", "projected.png"):
        assert (prop / sheet / kept).is_file(), kept
    record = json.loads((prop / sheet / "request.json").read_text(encoding="utf-8"))
    assert (record["width"], record["pictures"]) == (1536, ["picture 1: 1-render.png", "picture 2: model.png"])
    assert record["views"] == [{"name": "front", "side": "front", "window": [10, 20, 90, 200]},
                               {"name": "back", "side": "back", "window": [110, 20, 90, 200]}]
    assert all((prop / path).is_file() for key in ("views", "projected", "layers") for path in patch[key])


def test_sheets_and_views_alone_mix_and_without_the_add_on_the_painting_goes_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three views in one sheet and a fourth alone: two pictures, the sheet's first; without the albedo add-on a
    sheet's painting goes on as it is, each view keeping its own cut of it."""
    asked: list[dict[str, Any]] = []
    worker = FakeSheetWorker([[0, 2, 3], [1]], side=1280)
    patch, _, _ = _paint(tmp_path, monkeypatch, FakeAlbedo(ready=False), asked=asked, worker=worker,
                         params={"views": 4}, card_side=1280)
    # the second picture's inputs and mask are asked for while the first is drawn, before it goes onto the model
    assert [call["cmd"] for call in worker.calls] == ["load", "sheet", "mask", "view", "mask", "paint", "project",
                                                      "finish"]
    assert [(body["width"], body["seed"]) for body in asked] == [(1280, 5), (1024, 6)], "a seed per first view"
    assert asked[0]["prompt"].count("(viewed from the front and from the sides)") == 1
    assert asked[1]["prompt"].count("(viewed from the back)") == 1
    assert _names(worker.calls[5]) == {
        "cmd": "paint", "index": 0, "picture": "sheets/1/answer.png", "painting": "sheets/1/answer.png",
        "views": [{"index": k, "layer": f"views/{k}-{name}/layer.webp", "answer": f"views/{k}-{name}/answer.png"}
                  for k, name in ((0, "front"), (2, "front_right"), (3, "front_left"))]}
    assert [Path(p).parent.name for p in patch["views"]] == ["0-front", "2-front_right", "3-front_left", "1-back"]
    assert patch["projected"] == [] and len(patch["layers"]) == 4
    assert patch["sheets"] == [{"folder": "omnitexture/ot_001/sheets/1",
                                "views": [f"omnitexture/ot_001/views/{name}"
                                          for name in ("0-front", "2-front_right", "3-front_left")]}]


def test_the_stages_sheets_go_up_to_2048_or_what_the_card_draws() -> None:
    """A sheet is 1024 to 2048 a side in steps of the layout's grid (several views in one 2k picture,
    each at its 1k size, so that they agree with each other), and no larger than Qwen-Image's own word for this card. The settings'
    test may ask for another largest side, or have every view painted alone."""
    sides = omnitexture.sheet_sides
    assert sides(None, 2048) == sides({}, 4096) == list(range(1024, 2049, 128))
    assert sides(None, 1664) == [1024, 1152, 1280, 1408, 1536, 1664], "what the card draws"
    assert sides(None, None) == [1024], "an older launcher says nothing: a single view's size"
    assert sides({"sheet_side": 2048}, 2048) == sides({"sheet_side": 4096}, 4096) == list(range(1024, 2049, 128))
    assert sides({"sheet_side": 2048}, 1664) == [1024, 1152, 1280, 1408, 1536, 1664]
    assert sides({"sheet_side": 1280}, 2048) == [1024, 1152, 1280]
    assert sides({"sheet_side": 2048}, None) == sides({"sheet_side": "x"}, 2048) == sides({"sheet_side": 512}, 2048) \
        == [1024], "an older launcher, or nonsense: no larger"
    assert sides({"together": False}, 2048) is None
    load = omnitexture._load(Path("m.glb"), Path("w"), 6, [1024, 1152])
    assert load["together"] == [1024, 1152] and "together" not in omnitexture._load(Path("m.glb"), Path("w"), 6)


def test_a_jobs_load_says_its_pictures_show_the_depth_maps_and_no_other_load_does(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker makes the views' depth maps - their occlusion is most of the work for a first picture - as it
    looks through its cameras, when the load says they will be shown: a job's does, so the first picture waits for
    none of it; not one whose pictures show something else (the settings' test), nor one after which no picture
    is asked for (a result composed again)."""
    load = lambda **more: omnitexture._load(Path("m.glb"), Path("w"), 6, **more)
    assert load(show="depth")["depth"] is True
    assert all("depth" not in made for made in (load(), load(show="clay"), load(show="texture"), load(show="normal")))
    _patch, worker, _ = _paint(tmp_path / "stage", monkeypatch, FakeAlbedo())
    assert worker.calls[0]["cmd"] == "load" and worker.calls[0]["depth"] is True
    _patch, worker, _ = _paint(tmp_path / "test", monkeypatch, FakeAlbedo(), params={"show": "clay"})
    assert worker.calls[0]["cmd"] == "load" and "depth" not in worker.calls[0]


def test_a_stage_job_asks_the_worker_for_sheets_up_to_2048(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch, worker, _ = _paint(tmp_path, monkeypatch, FakeAlbedo(), card_side=2048)
    assert worker.calls[0]["together"] == list(range(1024, 2049, 128))
    assert patch["stats"]["sheet_side"] == 2048, "kept: a view taken off later is laid out with the same sides"


def test_a_jobs_own_strength_is_every_pictures_else_a_textured_models_sheet_starts_one_step_in(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stage: a sheet of several views of a textured model at SHEET_STRENGTH (one of the Turbo's 8 steps in), a
    view alone at STRENGTH (all of it anew). The settings' test's "strength" is every picture's."""
    assert omnitexture.STRENGTH >= 0.875 > omnitexture.SHEET_STRENGTH >= 0.75
    for params, strengths in ((None, [omnitexture.SHEET_STRENGTH, omnitexture.STRENGTH]), ({"strength": 0.6}, [0.6, 0.6])):
        asked: list[dict[str, Any]] = []
        _paint(tmp_path / ("stage" if params is None else "test"), monkeypatch, FakeAlbedo(), params=params,
               asked=asked, worker=FakeSheetWorker([[0, 2], [1]], side=1536), card_side=2048)
        assert [body["strength"] for body in asked] == strengths, params


def test_the_add_on_failing_on_a_sheet_loses_none_of_its_views(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """Two sheets of two views; the add-on fails on the first: both sheets' paintings go onto the model as they
    are, every view keeps its cut and its layer, the add-on is not asked again, and the warning names the sheet."""
    albedo = FakeAlbedo()
    albedo.fail[0] = StageError("No room on the card.")
    worker = FakeSheetWorker([[0, 2], [1, 3]], side=1024)
    patch, _, warnings = _paint(tmp_path, monkeypatch, albedo, worker=worker, params={"views": 4})
    assert len(albedo.calls) == 1
    paints = [_names(call) for call in worker.calls if call["cmd"] == "paint"]
    assert [(p["picture"], "colour" in p, "keep" in p) for p in paints] == [("sheets/1/answer.png", False, False),
                                                                           ("sheets/2/answer.png", False, False)]
    assert all("keep" not in part for p in paints for part in p["views"])
    assert patch["projected"] == [] and len(patch["views"]) == len(patch["layers"]) == 4
    assert warnings == [patch["stats"]["warning"]]
    assert patch["stats"]["warning"] == ("Taking the lighting off stopped working at the 2 views, so they and the "
                                         "views after them went onto the model with their shading. No room on the "
                                         "card.")


def test_the_words_name_every_view_of_a_sheet_once() -> None:
    def said(*names: str) -> str:
        text = omnitexture.words([{"name": name, "side": name.replace("_", " ")} for name in names])
        return text[text.index("(") + 1:text.index(")")]

    assert said("front") == "viewed from the front"
    assert said("front", "back") == "viewed from the front and from the back"
    assert said("front", "back", "front_right") == "viewed from the front, from the back and from the side"
    assert said("front", "back", "front_right", "front_left", "back_right", "back_left") \
        == "viewed from the front, from the back and from the sides"
    assert said("front", "back", "front_right", "front_left", "top", "bottom") \
        == "viewed from the front, from the back, from the sides, from above and from below"
    own = omnitexture.words([{"name": "front", "side": "front"}, {"name": "back_left", "side": "back left"}],
                             "The {side}: {view}.")
    assert own == "The front, back left: viewed from the front and from the side."


def test_the_views_painted_and_the_words_are_the_stages_unless_the_job_says(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stage paints VIEW_COUNT views with its words, the view named in them; the settings' Omni-Texture test
    sends its own count and words as the job's params, "{view}" and "{side}" in them filled in per view."""
    asked: list[dict[str, Any]] = []
    _patch, worker, _ = _paint(tmp_path / "stage", monkeypatch, FakeAlbedo(), asked=asked)
    assert worker.calls[0]["cmd"] == "load" and worker.calls[0]["views"] == omnitexture.VIEW_COUNT == 8
    # (the mask is not one of the pictures it gets: no "only where masked")
    assert [body["prompt"] for body in asked] == [
        "Make a 4K high-resolution and highly-detailed final render of the object (viewed from the front). "
        "Strictly follow the depthmap for the exact placement reference do not make any shape deviations.",
        "Make a 4K high-resolution and highly-detailed final render of the object (viewed from the back). "
        "Strictly follow the depthmap for the exact placement reference do not make any shape deviations."]
    views = [call for call in worker.calls if call["cmd"] == "view"]
    assert [call["show"] for call in views] == ["depth", "depth"], "the stage shows the depth map"

    asked.clear()
    _patch, worker, _ = _paint(tmp_path / "test", monkeypatch, FakeAlbedo(), asked=asked,
                               params={"views": 5, "prompt": " The {side} of it, {view}. "})
    assert worker.calls[0]["views"] == 5
    assert [body["prompt"] for body in asked] == ["The front of it, viewed from the front.",
                                                  "The back of it, viewed from the back."]

    # The test may show the lit clay, the model's own texture or its normal map where the depth map would be: the
    # worker is asked for it, the words name the picture Qwen-Image really gets (not "depthmap"
    # whatever is shown), and the view's record says what was shown.
    for show, named in (("texture", "textured model"), ("clay", "lit model"), ("normal", "normal map")):
        asked.clear()
        patch, worker, _ = _paint(tmp_path / show, monkeypatch, FakeAlbedo(), asked=asked, params={"show": show})
        assert [call["show"] for call in worker.calls if call["cmd"] == "view"] == [show, show]
        assert asked[0]["prompt"].endswith(
            f"). Strictly follow the {named} for the exact placement reference do not make any shape deviations.")
        kept = tmp_path / show / "prop" / Path(patch["views"][0]).parent / "request.json"
        assert json.loads(kept.read_text(encoding="utf-8"))["shown"] == show
    # the job's own words name it with "{map}"
    asked.clear()
    _paint(tmp_path / "own", monkeypatch, FakeAlbedo(), asked=asked,
           params={"show": "normal", "prompt": "Follow the {map}, {view}."})
    assert asked[0]["prompt"] == "Follow the normal map, viewed from the front."
    assert omnitexture.words({"name": "front", "side": "front"}, "the {map}") == "the depthmap"
    assert set(omnitexture.MAP) == set(omnitexture.SHOWN)
    assert [omnitexture.shown(p) for p in (None, {}, {"show": "nonsense"}, {"show": "texture"}, {"show": "clay"},
                                            {"show": "normal"})] \
        == ["depth", "depth", "depth", "texture", "clay", "normal"]


def test_qwen_image_gets_the_depth_map_and_the_props_own_front_picture_not_the_textured_model(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stage's view: picture 1 the depth map (also the start), picture 2 the example - the prop's own picture
    of its front, for every view alike -, as picture 3 its pictures of its other sides (the back before the left
    and the right; a job's "examples" shows fewer), and no mask. The worker makes both pictures, once for the job:
    each figure cut out and as large as its picture lets it, the other sides together in one. The model with the texture
    the 3D stage gave it is no picture any more (shown that, Qwen-Image copies it); it is still kept, and is picture 2 for a prop without pictures and for a job that asks for it.
    request.json names the pictures in their order and the example's side."""
    asked: list[dict[str, Any]] = []
    own = ("0_front.png", "1_left.png", "2_back.png", "3_top.png")
    patch, worker, _ = _paint(tmp_path / "stage", monkeypatch, FakeAlbedo(), asked=asked, own=own)
    assert [c["show"] for c in worker.calls if c["cmd"] == "view"] == ["depth", "depth"]
    assert not [c for c in worker.calls if c["cmd"] == "blur"]
    together = lambda worker: [[Path(p).name for p in c["pictures"]] for c in worker.calls if c["cmd"] == "together"]
    assert together(worker) == [["0_front.png"], ["2_back.png", "1_left.png"]], \
        "once for the job; never the one from above"
    for body in asked:
        assert [Path(p).name for p in body["ref_images"]] == ["1-render.png", "2-example.png", "3-examples.png"]
        assert {Path(p).parent for p in body["ref_images"]} == {Path(body["ref_images"][0]).parent}, \
            "kept with its inputs"
        assert Path(body["init_image"]).name == "1-render.png"
        assert "mask_image" not in body, "no mask: Qwen-Image paints the whole picture"
    folder = tmp_path / "stage" / "prop" / Path(patch["views"][0]).parent
    record = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    assert record["pictures"] == ["picture 1: 1-render.png", "picture 2: 2-example.png", "picture 3: 3-examples.png"]
    assert (record["shown"], record["example"], record["examples"], record["pictures_size"],
            record["painted_where"]) == ("depth", "front", ["back", "left"], None, "2-mask.png")
    for case, params, given, made in (
            ("one", {"examples": 1}, ["1-render.png", "2-example.png"], [["0_front.png"]]),
            ("two", {"examples": 2}, ["1-render.png", "2-example.png", "3-examples.png"], [["0_front.png"], ["2_back.png"]])):
        asked.clear()
        _patch, worker, _ = _paint(tmp_path / case, monkeypatch, FakeAlbedo(), asked=asked, own=own, params=params)
        assert [Path(p).name for p in asked[0]["ref_images"]] == given
        assert together(worker) == made, "one more: as large as its picture lets it too"
    assert [omnitexture.examples_asked(p) for p in (None, {}, {"examples": 2}, {"examples": "3"}, {"examples": 9},
                                                    {"examples": 0}, {"examples": "x"})] == [4, 4, 2, 3, 4, 4, 4]
    own = own[:1]
    assert "mask_image" not in record
    assert (folder / "model.png").is_file() and (folder / "2-mask.png").is_file()
    for case, params, pictures in (("none", None, ()), ("asked", {"example": "model"}, own)):
        asked.clear()
        patch, _worker, _ = _paint(tmp_path / case, monkeypatch, FakeAlbedo(), asked=asked, params=params, own=pictures)
        assert [Path(p).name for p in asked[0]["ref_images"]] == ["1-render.png", "model.png"], case
        kept = tmp_path / case / "prop" / Path(patch["views"][0]).parent / "request.json"
        assert json.loads(kept.read_text(encoding="utf-8"))["example"] is None


def test_a_painting_job_shows_qwen_image_the_picture_the_artist_gave(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """A model of the artist's own has no pictures: Qwen-Image was shown the model itself. With a front given on
    the page it is shown that picture, as the example; and of a prop with pictures of its own the one given stands
    in the front's place, the prop's others after it."""
    given = "omnitexture/given/front-0123456789ab.png"

    def gave(prop_dir: Path) -> dict[str, Any]:
        (prop_dir / given).parent.mkdir(parents=True, exist_ok=True)
        (prop_dir / given).write_bytes(PNG)
        return {"settings": {"examples": {"front": given}}}

    asked: list[dict[str, Any]] = []
    together = lambda worker: [[Path(p).name for p in c["pictures"]] for c in worker.calls if c["cmd"] == "together"]
    patch, worker, _ = _paint(tmp_path / "own", monkeypatch, FakeAlbedo(), asked=asked, had=gave)
    assert [Path(p).name for p in asked[0]["ref_images"]] == ["1-render.png", "2-example.png"]
    assert together(worker) == [[Path(given).name]], "the picture given, as large as its picture lets it"
    folder = tmp_path / "own" / "prop" / Path(patch["views"][0]).parent
    record = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    assert (record["example"], record["pictures"][1]) == ("front", "picture 2: 2-example.png")
    asked.clear()
    _patch, worker, _ = _paint(tmp_path / "swapped", monkeypatch, FakeAlbedo(), asked=asked, had=gave,
                               own=("0_front.png", "2_back.png"))
    assert [Path(p).name for p in asked[0]["ref_images"]] == ["1-render.png", "2-example.png", "3-examples.png"]
    assert together(worker) == [[Path(given).name], ["2_back.png"]]


def test_a_job_from_the_models_own_texture_asks_qwen_image_nothing(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """A job's "from_model": every picture is the 3D model's own texture as its camera sees it - kept as the
    painting, put onto the model as it comes (in one tone from every side: nothing to agree), no lighting taken off
    - for the detail pass after the job to draw finer. Its result is an Omni-Texture like any other, and says what
    it was made from. With Detail on Original there is nothing for it to do."""
    from spellcast.adapters import omnitexture_detail

    monkeypatch.setattr(omnitexture_detail, "available", lambda kind: True)     # (its network is on this PC)
    asked: list[dict[str, Any]] = []
    for case, worker in (("alone", FakeWorker()), ("sheet", FakeSheetWorker([[0, 2], [1]], side=1536))):
        albedo = FakeAlbedo()
        patch, worker, warnings = _paint(tmp_path / case, monkeypatch, albedo, asked=asked, own=("0_front.png",),
                                         params={"from_model": True, "detail": "detailed"}, worker=worker,
                                         card_side=2048)
        assert asked == [] and albedo.calls == [] and warnings == [], case
        put_on = [c for c in worker.calls if c["cmd"] in ("project", "paint")]
        assert put_on and all(c["agree"] is False for c in put_on), case
        for call in put_on:
            folder = Path(call["picture"].replace(".tmp", "")).parent      # (the work folder, as it is kept)
            assert call["picture"].endswith("answer.png") and (folder / "answer.png").read_bytes()                 == (folder / "model.png").read_bytes(), "the model's own texture from there is the painting"
            assert json.loads((folder / "request.json").read_text(encoding="utf-8"))["from_model"] is True
        stats = patch["stats"]
        assert stats["from_model"] is True and stats["albedo"] is None and "seed" not in stats and "model" not in stats
        assert patch["views"] and patch["projected"] == [] and patch["glb"].endswith("omnitexture.glb")
        assert [c for c in worker.calls if c["cmd"] == "keep_plan"], "its plan is kept for the pass"
    # composed again from them (a view taken off, the pass's larger pictures): as they come, still
    folder = tmp_path / "pictures"
    folder.mkdir()
    (folder / "answer.png").write_bytes(PNG)
    assert omnitexture._painted_with(folder, None, None, True) == {"picture": str(folder / "answer.png"), "agree": False}
    (folder / "detailed.png").write_bytes(PNG)
    assert omnitexture._painted_with(folder, None, "detailed", True)["agree"] is False
    assert omnitexture._painted_with(folder, None, "detailed")["agree"] is True, "a painting with its lighting"
    with pytest.raises(StageError, match="Pick Upscaled or Detailed"):
        _paint(tmp_path / "original", monkeypatch, FakeAlbedo(), params={"from_model": True})


def test_a_sheets_depth_map_reaches_qwen_image_large_and_its_example_small(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A figure in the depth map's copy must be large enough to paint detail from (512 px at least); the example
    picture can be small. A sheet of several views asks for Qwen-Image's own copies by their sides: the depth map's
    DEPTH_COPY of the sheet's - the larger the worker lays the views out, the larger they show in it, in a copy
    that costs the same -, every other picture's EXAMPLE_COPY. A view alone, and a job with the textured model as
    picture 2, leave the copies to the launcher."""
    sides = omnitexture.copy_sides
    four = [{}] * 4
    assert sides({"size": 2048, "views": four}, 2) == [1280, 512]
    assert sides({"size": 1792, "views": four[:3]}, 2) == [1120, 512]
    assert sides({"size": 1664, "views": four[:2]}, 4) == [1056, 512, 512, 512], "in the launcher's steps"
    assert sides({"size": 1024, "views": four[:1]}, 2) is None and sides({"size": 1024}, 2) is None
    assert all(sides({"size": size, "views": four}, 2)[0] % omnitexture.COPY_STEP == 0
               for size in omnitexture.sheet_sides(None, omnitexture.SHEET_MOST))
    own = ("0_front.png", "1_back.png", "2_top.png")
    for case, params, asked_for in (("stage", None, [[960, 512, 512], None]),
                                    ("one", {"examples": 1}, [[960, 512], None]),
                                    ("model", {"example": "model"}, [None, None]),
                                    ("more", {"pictures": "full"}, [[960, 512, 512, 512], None])):      # (+ the top)
        asked: list[dict[str, Any]] = []
        patch, _worker, _ = _paint(tmp_path / case, monkeypatch, FakeAlbedo(), params=params, asked=asked, own=own,
                                   worker=FakeSheetWorker([[0, 2], [1]], side=1536), card_side=2048)
        assert [body["ref_sides"] for body in asked] == asked_for, case
    kept = tmp_path / "more" / "prop" / "omnitexture" / "ot_001" / "sheets" / "1" / "request.json"
    assert json.loads(kept.read_text(encoding="utf-8"))["ref_sides"] == [960, 512, 512, 512], "kept for the page"


def test_a_repaints_example_is_the_props_picture_of_the_side_the_page_looks_from(tmp_path: Path) -> None:
    """The example is the picture of the side the camera looks from most: the largest dot product with the front,
    back, left and right directions; the only picture when there is one. The model faces +z; its own left side is
    seen from +x."""
    prop_dir = tmp_path / "prop"
    (prop_dir / "mesh" / "views").mkdir(parents=True)
    (prop_dir / "images").mkdir()
    (prop_dir / "images" / "0001.png").write_bytes(PNG)
    ctx = StageContext(project="P", prop_id="p1", prop_dir=prop_dir, base_url="http://qwen", client=None,  # type: ignore[arg-type]
                       settings={}, report=lambda f, m: None, cancelled=lambda: False, stage="omnitexture")
    prop = {"images": {"chosen": "images/0001.png"}}

    def chosen(forward: list[float], *names: str) -> str | None:
        for old in (prop_dir / "mesh" / "views").iterdir():
            old.unlink()
        for name in names:
            (prop_dir / "mesh" / "views" / name).write_bytes(PNG)
        found = omnitexture.example_from(ctx, prop, forward)
        return found and found[0]

    four = ("0_front.png", "1_left.png", "2_back.png", "3_right.png")
    for forward, side in (([0.0, -0.1, -1.0], "front"), ([0.0, 0.2, 1.0], "back"), ([-1.0, 0.0, 0.1], "left"),
                          ([1.0, -0.3, 0.0], "right"), ([-0.8, 0.0, -0.6], "left"), ([0.5, 0.0, 0.9], "back")):
        assert chosen(forward, *four) == side, forward
    assert chosen([0.0, 0.0, -1.0], "0_back.png", "1_right.png") == "right", "from the front, no front: a side"
    assert chosen([0.0, 0.0, 1.0], "0_top.png", "1_bottom.png") == "top", "none of the four sides: the stage's choice"
    assert chosen([0.0, 0.0, 1.0], "0_front.png") == "front" and chosen([0.0, 0.0, 1.0]) == "front", "the only one"
    assert omnitexture.example_from(ctx, {}, [0.0, 0.0, -1.0]) is None, "a prop without pictures"


def test_the_example_is_the_props_front_else_another_side_and_one_from_above_or_below_last(tmp_path: Path) -> None:
    """The example is the front view; without one, another side, a picture from above or below last. A prop whose
    3D model came from one picture has that picture, its front."""
    prop_dir = tmp_path / "prop"
    (prop_dir / "mesh" / "views").mkdir(parents=True)
    (prop_dir / "images").mkdir()
    (prop_dir / "images" / "0001.png").write_bytes(PNG)
    ctx = StageContext(project="P", prop_id="p1", prop_dir=prop_dir, base_url="http://qwen", client=None,  # type: ignore[arg-type]
                       settings={}, report=lambda f, m: None, cancelled=lambda: False, stage="omnitexture")

    def chosen(*names: str) -> tuple[str, str] | None:
        for old in (prop_dir / "mesh" / "views").iterdir():
            old.unlink()
        for name in names:
            (prop_dir / "mesh" / "views" / name).write_bytes(PNG)
        found = omnitexture.example_of(ctx, {"images": {"chosen": "images/0001.png"}})
        return found and (found[0], found[1].name)

    assert chosen("0_front.png", "1_left.png", "2_back.png", "3_right.png") == ("front", "0_front.png")
    every = omnitexture.examples_of(ctx, {"images": {"chosen": "images/0001.png"}})
    assert [side for side, _path in every] == ["front", "back", "left", "right"], "the examples, in their order"
    assert [side for side, _ in omnitexture.examples_of(ctx, {"images": {"chosen": "images/0001.png"}}, 2)] \
        == ["front", "back"]
    assert chosen("0_top.png", "1_back.png", "2_right.png", "3_left.png") == ("back", "1_back.png")
    assert chosen("0_bottom.png", "1_right.png", "2_left.png") == ("left", "2_left.png")
    assert chosen("0_bottom.png", "1_back.png") == ("back", "1_back.png")
    assert chosen("0_top.png", "1_bottom.png") == ("top", "0_top.png"), "from above or below only when nothing else"
    assert chosen() == ("front", "0001.png"), "made from one picture: that picture"
    assert omnitexture.example_of(ctx, {}) is None


def test_the_settings_test_may_send_the_props_own_pictures_as_they_are_or_blurred(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings' Omni-Texture test may send the prop's other pictures after picture 2 (a job's "pictures"): as
    they are, or blurred - the worker makes the copies beside each view's other inputs, the depth map and the
    example stay sharp - and request.json says so. With the textured model as picture 2 ("example": "model") all
    of the prop's pictures follow it."""
    asked: list[dict[str, Any]] = []
    own = ("0_front.png", "1_left.png", "2_back.png")
    patch, worker, _ = _paint(tmp_path / "blurred", monkeypatch, FakeAlbedo(), asked=asked,
                              params={"pictures": 256, "examples": 1}, own=own)
    blurs = [(c["side"], c["size"], [Path(p).name for p in c["pictures"]]) for c in worker.calls if c["cmd"] == "blur"]
    assert blurs == [(256, omnitexture.SIZE, list(own[1:]))] * 2
    assert [Path(p).name for p in asked[1]["ref_images"]] == ["1-render.png", "2-example.png", "3-1_left.png",
                                                              "4-2_back.png"]
    folder = tmp_path / "blurred" / "prop" / Path(patch["views"][1]).parent
    record = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    assert record["pictures_size"] == 256 and (folder / "4-2_back.png").is_file()
    assert record["pictures"][2:] == ["picture 3: 3-1_left.png", "picture 4: 4-2_back.png"]   # the page shows these

    asked.clear()
    patch, worker, _ = _paint(tmp_path / "full", monkeypatch, FakeAlbedo(), asked=asked,
                              params={"pictures": "full", "examples": 1}, own=own)
    assert not [c for c in worker.calls if c["cmd"] == "blur"]
    assert [Path(p).name for p in asked[0]["ref_images"]] == ["1-render.png", "2-example.png", *own[1:]], \
        "the example, then the prop's other files as they are, each once"
    asked.clear()
    _paint(tmp_path / "model", monkeypatch, FakeAlbedo(), asked=asked, params={"pictures": "full", "example": "model"},
           own=own)
    assert [Path(p).name for p in asked[0]["ref_images"]] == ["1-render.png", "model.png", *own]
    asks = (None, {}, {"pictures": ""}, {"pictures": 0}, {"pictures": "full"}, {"pictures": "256"}, {"pictures": 300},
            {"pictures": "x"}, {"pictures": 128}, {"pictures": 512})
    assert [omnitexture.own_pictures(p) for p in asks] == [
        (False, None), (False, None), (False, None), (False, None), (True, None), (True, 256), (False, None),
        (False, None), (True, 128), (True, 512)]


def test_the_words_name_the_view_and_speak_of_a_mask_only_while_qwen_image_sees_one() -> None:
    """The user's words, the view named: the front and the back, "the side" for the cameras between them, from
    above and below for the two slanted ones. "... only where masked" and, for the cameras after the front and the
    back, "match the surroundings outside the masked area" only while Qwen-Image sees a mask - never since it is
    given none."""
    said = {name: omnitexture.words({"name": name, "side": name.replace("_", " ")})
            for name in ("front", "back", "front_right", "back_left", "top", "bottom")}
    match = " Seamlessly match the surroundings that are outside the masked area."
    lead = "Make a 4K high-resolution and highly-detailed final render of the object"
    tail = ". Strictly follow the depthmap for the exact placement reference do not make any shape deviations."
    for name, phrase in (("front", "viewed from the front"), ("back", "viewed from the back"),
                         ("front_right", "viewed from the side"), ("back_left", "viewed from the side"),
                         ("top", "viewed from above"), ("bottom", "viewed from below")):
        assert said[name] == f"{lead} ({phrase}){tail}", name
    # With a mask in sight: the words name it, and the later cameras match their surroundings.
    seen = omnitexture.words({"name": "front", "side": "front"}, mask_seen=True)
    assert seen.endswith("Strictly follow the depthmap for the exact placement reference and generate only where "
                         "masked do not make any shape deviations.")
    later = omnitexture.words({"name": "top", "side": "top"}, mask_seen=True)
    assert later.endswith(f"reference and generate only where masked do not make any shape deviations.{match}")
    # "the white mask" made Qwen-Image draw a face mask on a character: the words never say "mask" as a thing.
    assert not any("mask " in text or "mask." in text for text in said.values())
    counts = [omnitexture.view_count(p) for p in (None, {}, {"views": 0}, {"views": "x"}, {"views": 99}, {"views": 1})]
    assert counts == [8, 8, 8, 8, omnitexture.MAX_VIEWS, 1]      # every view unless the job asks for fewer


def test_a_model_of_the_artists_own_is_shown_with_its_props_pictures(tmp_path: Path) -> None:
    """The prop's own pictures, when the settings' test sends them: the views the 3D model was made from; without
    them (an imported model) the pictures of the prop's views while its chosen picture is one of theirs, else the
    chosen picture alone."""
    prop_dir = tmp_path / "prop"
    (prop_dir / "images").mkdir(parents=True)
    for name in ("front.png", "back.png", "other.png"):
        (prop_dir / "images" / name).write_bytes(PNG)
    ctx = StageContext(project="P", prop_id="p1", prop_dir=prop_dir, base_url="http://qwen", client=None,  # type: ignore[arg-type]
                       settings={}, report=lambda f, m: None, cancelled=lambda: False, stage="omnitexture")
    views = [{"view": "front", "src": "images/front.png", "rect": None},
             {"view": "back", "src": "images/back.png", "rect": None}]

    def names(images: dict[str, Any]) -> list[str]:
        return [p.name for p in omnitexture.references(ctx, {"images": images})]

    assert names({"chosen": "images/front.png", "views": views}) == ["front.png", "back.png"]
    assert names({"chosen": "images/other.png", "views": views}) == ["other.png"]
    assert names({"chosen": "images/other.png"}) == ["other.png"] and names({}) == []
    (prop_dir / "mesh" / "views").mkdir(parents=True)
    (prop_dir / "mesh" / "views" / "0_front.png").write_bytes(PNG)
    assert names({"chosen": "images/other.png", "views": views}) == ["0_front.png"]
    # ... while they are this model's. A model made from one picture since - the artist chose another picture and
    # made 3D again - has that picture for its own, whatever views an earlier model left in the folder (a
    # grass texture was once painted from a pinecone's front); one made from views has them.

    def of_model(source: str) -> list[str]:
        prop = {"images": {"chosen": "images/other.png", "views": views}, "mesh": {"source": source}}
        return [p.name for p in omnitexture.references(ctx, prop)]

    assert of_model("images/other.png") == ["other.png"] and of_model("views:front+back") == ["0_front.png"]
    assert of_model("images/front.png") == ["front.png"], "the picture the model was made from, not the one chosen since"
    assert omnitexture.example_of(ctx, {"images": {"chosen": "images/other.png"}, "mesh": {"source": "images/other.png"}}) == (
        "front", ctx.abs("images/other.png"))


def test_a_views_request_lets_the_engine_free_its_prefix(tmp_path: Path) -> None:
    """Every view's pictures are new, so its prefix never comes back: the request says keep_prefix false (the
    launcher's SD_QWEN_PREFIX_DROP), and request.json records it. No inpaint mask is sent (the worker's alone)."""
    view = {"render": str(tmp_path / "r.png"), "model": str(tmp_path / "t.png"), "mask": str(tmp_path / "m.png")}
    body = omnitexture._request(view, [tmp_path / "own.png"], tmp_path / "out", "turbo", 5, False)
    assert body["keep_prefix"] is False
    assert body["ref_images"][:2] == [view["render"], view["model"]] and body["init_image"] == view["render"]
    assert "mask_image" not in body
    shown = omnitexture._request(view, [tmp_path / "own.png"], tmp_path / "out", "turbo", 5, False,
                                  example=tmp_path / "front.png")
    assert [Path(p).name for p in shown["ref_images"]] == ["r.png", "front.png", "own.png"]
    record = omnitexture._record(body, tmp_path, tmp_path)
    assert record["keep_prefix"] is False and "mask_image" not in record


def test_without_the_add_on_the_paintings_go_on_as_they_are(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    albedo = FakeAlbedo(ready=False)
    patch, worker, warnings = _paint(tmp_path, monkeypatch, albedo)
    assert albedo.calls == [] and warnings == []
    assert _projections(worker) == [{"cmd": "project", "index": k, "picture": "answer.png", "layer": "layer.webp"}
                                    for k in (0, 1)]
    assert patch["projected"] == [] and patch["stats"]["albedo"] is None and patch["stats"]["warning"] is None


def test_from_the_view_the_add_on_fails_on_the_paintings_go_on_with_their_shading(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure of the add-on (short of memory, say) loses no painted view: the page's warning says what happened.
    Only a Qwen-Image that has to start again fails the prop, as a painting's would."""
    albedo = FakeAlbedo()
    albedo.fail[1] = StageError("No room on the card.")
    patch, worker, warnings = _paint(tmp_path, monkeypatch, albedo)
    assert len(albedo.calls) == 2
    assert _projections(worker) == [{"cmd": "project", "index": 0, "picture": "albedo.png",
                                     "keep": "projected.png", "layer": "layer.webp"},
                                    {"cmd": "project", "index": 1, "picture": "answer.png", "layer": "layer.webp"}]
    assert patch["projected"] == ["omnitexture/ot_001/views/0-front/projected.png"]
    assert warnings == [patch["stats"]["warning"]]
    assert patch["stats"]["warning"] == ("Taking the lighting off stopped working at the back view, so it and the "
                                         "views after it went onto the model with their shading. No room on the card.")

    albedo = FakeAlbedo()
    albedo.fail[0] = ToolNeedsRestart("Qwen-Image 2.1 has to start again after an error. Try again.")
    with pytest.raises(ToolNeedsRestart):
        _paint(tmp_path / "again", monkeypatch, albedo)
    assert not list((tmp_path / "again" / "prop" / "omnitexture").glob("ot_*")), "nothing half done is left"


# ---- between two props of a job: the next one's model read early, the last projection behind -----------------------

def _fakes(monkeypatch: pytest.MonkeyPatch, events: list[tuple[Any, ...]], free_mb: int = 64_000) -> list[FakeWorker]:
    """omnitexture.run's Qwen-Image calls and workers played by fakes that log what they do into `events`
    (("worker", which one, cmd, index), ("generate" | "albedo", prop id)) -> the workers started, in order."""
    from spellcast.adapters import qwen

    made: list[FakeWorker] = []

    class Logged(FakeWorker):
        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            events.append(("worker", made.index(self), request["cmd"], request.get("index")))
            answer = super().call(request)
            if request["cmd"] == "finish":         # a GLB takes its time
                time.sleep(0.3)
                events.append(("finished", made.index(self)))
            return answer

        def stop(self) -> None:
            events.append(("stopped", made.index(self)))

    def spawn() -> FakeWorker:
        made.append(Logged())
        return made[-1]

    async def generate(ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        events.append(("generate", ctx.prop_id))
        await asyncio.sleep(0.05)
        events.append(("generated", ctx.prop_id))
        drawn = Path(body["out_dir"]) / "0001.png"
        drawn.write_bytes(PNG)
        return {"images": [str(drawn)]}

    async def albedo(ctx: StageContext, picture: Path, out: Path, model: str) -> Path:
        events.append(("albedo", ctx.prop_id))
        out.write_bytes(picture.read_bytes())
        return out

    async def albedo_ready(ctx: StageContext) -> bool:
        return True

    monkeypatch.setattr(omnitexture, "Worker", spawn)
    monkeypatch.setattr(omnitexture, "free_ram_mb", lambda: free_mb)
    monkeypatch.setattr(omnitexture, "_spare", None)
    monkeypatch.setattr(qwen, "generate", generate)
    monkeypatch.setattr(qwen, "albedo", albedo)
    monkeypatch.setattr(qwen, "albedo_ready", albedo_ready)
    return made


class FakeLook(FakeWorker):
    """The worker of a repaint: look writes its pictures, left says how much of the mask's shape each of
    Qwen-Image's pictures kept (`lefts`, in turn), repaint what went onto the model."""

    lefts: tuple[float, ...] = (0.4,)
    seen = 800

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        cmd = request["cmd"]
        if cmd == "look":
            self.calls.append(request)
            files = {key: self.work / f"look_{key}.png" for key in ("depth", "viewport", "redrawn")}
            for path in files.values():
                path.write_bytes(PNG)
            return {**{key: str(path) for key, path in files.items()}, "masked": 900, "seen": self.seen}
        if cmd == "left":
            judged = [call for call in self.calls if call["cmd"] == "left"]
            self.calls.append(request)
            return {"left": self.lefts[min(len(judged), len(self.lefts) - 1)]}
        if cmd == "repaint":
            self.calls.append(request)
            for kept in ("keep", "layer"):
                if request.get(kept):
                    Path(request[kept]).write_bytes(PNG)
            return {"painted": 850}
        if cmd == "fit":
            self.calls.append(request)
            Path(request["out"]).parent.mkdir(parents=True, exist_ok=True)
            Path(request["out"]).write_bytes(b"fit " + Path(request["picture"]).read_bytes())
            return {"picture": request["out"], "size": [1024, 1024]}
        return super().call(request)


RETOUCH = {"mask": "omnitexture/mask.png", "eye": [0.1, 0.2, 3.0], "forward": [0.0, -0.1, -1.0],
           "up": [0.0, 1.0, 0.0], "tan": 0.29}


def _retouch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, albedo: FakeAlbedo, block: dict[str, Any] | None = None,
             params: dict[str, Any] | None = None, lefts: tuple[float, ...] = (0.4,), seen: int = 800,
             warnings: list[str] | None = None,
             own: tuple[str, ...] = ()) -> tuple[dict[str, Any], FakeLook, list[dict[str, Any]], Path]:
    """omnitexture.run with a "retouch" on a prop that has an Omni-Texture (ot_001) and a mask sent -> (the patch,
    the worker, what Qwen-Image was asked, the prop's folder). own: the prop's own pictures (mesh/views/)."""
    from spellcast.adapters import qwen

    asked: list[dict[str, Any]] = []

    async def generate(ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        asked.append(dict(body))
        drawn = Path(body["out_dir"]) / "0001.png"
        drawn.write_bytes(PNG)
        return {"images": [str(drawn)]}

    async def albedo_ready(ctx: StageContext) -> bool:
        return albedo.ready

    worker = FakeLook()
    worker.lefts, worker.seen = lefts, seen
    monkeypatch.setattr(omnitexture, "Worker", lambda: worker)
    monkeypatch.setattr(qwen, "generate", generate)
    monkeypatch.setattr(qwen, "albedo", albedo)
    monkeypatch.setattr(qwen, "albedo_ready", albedo_ready)
    prop_dir = tmp_path / "prop"
    (prop_dir / "omnitexture" / "ot_001").mkdir(parents=True)
    (prop_dir / "omnitexture" / "ot_001" / "omnitexture.glb").write_bytes(b"glTF st 1")
    (prop_dir / "omnitexture" / "mask.png").write_bytes(PNG)
    for name in own:
        (prop_dir / "mesh" / "views").mkdir(parents=True, exist_ok=True)
        (prop_dir / "mesh" / "views" / name).write_bytes(PNG)
    ctx = _st_ctx(prop_dir)
    if warnings is not None:
        ctx = dataclasses.replace(ctx, warn=warnings.append)
    block = {"glb": "omnitexture/ot_001/omnitexture.glb", "views": ["omnitexture/ot_001/views/0-front/answer.png"],
             "stats": {"seconds": 60.0, "seed": 7}, "steps": [], **(block or {})}
    patch = asyncio.run(omnitexture.run(ctx, {"mesh": {"glb": "mesh/mesh.glb"}, "omnitexture": block},
                                         {"retouch": RETOUCH, **(params or {})}))
    return patch, worker, asked, prop_dir


def test_a_repaint_shows_qwen_image_the_pages_view_and_makes_a_new_step(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """The artist's "Render Masked": the worker reads the OmniTextured model (not the 3D stage's),
    without the stage's plan, and looks through the page's camera; Qwen-Image gets the viewport with the mask in
    magenta, the depth map and the example - the prop's own picture of the side that camera looks from most, here
    its front, and no other picture of the model -, in that order, with the repaint's words and a seed of its own; its picture is looked at for the
    mask's shape and goes onto the masked surface as it was painted: its lighting is not taken off (the add-on is
    asked for the example picture alone) and the worker matches no tone. The result is a new folder
    beside the one it was made from and one more of the prop's steps; its views stay the first result's, its
    numbers too, with what the repaint did. A prop without pictures of its own gets no example."""
    _patch, _worker, bare, _dir = _retouch(tmp_path / "bare", monkeypatch, FakeAlbedo())
    assert [Path(p).name for p in bare[0]["ref_images"]] == ["1-viewport.png", "2-depth.png"]
    # (Which picture is the example, and whether it is mirrored: told here without the add-on, so the picture
    # goes as it is. With it, its lighting comes off first: the test after this one.)
    _patch, _worker, behind, _dir = _retouch(tmp_path / "behind", monkeypatch, FakeAlbedo(ready=False), own=("0_back.png", "1_front.png"),
                                             params={"retouch": {**RETOUCH, "forward": [0.0, -0.1, 1.0]}})
    assert Path(behind[0]["ref_images"][-1]).name == "0_back.png", "masked from behind: the prop's picture of its back"
    # One picture alone, the front its 3D model was made from, and the camera behind it: the prop faces the other
    # way there, so the picture is given mirrored (the worker flips it into the repaint's own folder). From the
    # front, or a side, it goes as it is.
    for forward, flipped in (([0.0, -0.1, 1.0], True), ([0.6, 0.0, 0.8], True), ([0.0, -0.1, -1.0], False), ([1.0, 0.0, 0.0], False)):
        _patch, turned, alone, alone_dir = _retouch(tmp_path / f"alone{forward[0]}{forward[2]}", monkeypatch, FakeAlbedo(ready=False), own=("0_front.png",),
                                                    params={"retouch": {**RETOUCH, "forward": forward}})
        example = Path(alone[0]["ref_images"][-1])
        record = json.loads((alone_dir / "omnitexture" / "ot_002" / "retouch" / "request.json").read_text(encoding="utf-8"))
        assert (record["retouch"]["example"], record["retouch"]["mirrored"]) == ("front", flipped), forward
        mirrors = [call for call in turned.calls if call["cmd"] == "mirror"]
        if flipped:
            assert (example.name, example.parent.name) == ("3-example-mirrored.png", "retouch"), example
            assert [Path(call["picture"]).name for call in mirrors] == ["0_front.png"]
            assert record["pictures"][-1] == "picture 3: 3-example-mirrored.png"
            assert (alone_dir / "omnitexture" / "ot_002" / "retouch" / "3-example-mirrored.png").read_bytes().startswith(b"mirrored ")
        else:
            assert example.name == "0_front.png" and mirrors == [] and record["pictures"][-1] == "picture 3: prop: mesh/views/0_front.png"
    assert [omnitexture.behind(side, [0.0, 0.0, 1.0]) for side in ("front", "back", "left", "top", None)] == [True, False, False, False, False]
    add_on = FakeAlbedo()
    patch, worker, asked, prop_dir = _retouch(tmp_path, monkeypatch, add_on, own=("0_back.png", "1_front.png"))
    # (the example is made to fit before the look: its lighting comes off on the card while the worker looks; and
    # the worker stays, reading the model it made in the place of what it painted)
    load, fit, look, left, repaint, finish, kept = worker.calls
    assert (kept["cmd"], Path(kept["glb"]).parent.name) == ("texture", "ot_002")
    assert omnitexture._fading is not None and omnitexture._fading.model == patch["glb"] and worker.alive()
    # The add-on is asked once, for the example picture - never for the painting.
    (lit_off,) = add_on.calls
    assert lit_off[0].startswith("1_front-") and lit_off[0].endswith(".fit.png") and lit_off[2] == "turbo"
    assert fit["cmd"] == "fit" and Path(fit["picture"]).name == "1_front.png"
    assert left["cmd"] == "left" and Path(left["picture"]).parent.name == "retouch"
    assert load["glb"].endswith("ot_001\\omnitexture.glb") or load["glb"].endswith("ot_001/omnitexture.glb")
    assert load["plan"] is False and load["views"] == 1, "it looks through the page's camera alone"
    assert look["cmd"] == "look" and {key: look[key] for key in ("eye", "forward", "up", "tan")} \
        == {key: RETOUCH[key] for key in ("eye", "forward", "up", "tan")}
    assert Path(look["mask"]).name == "mask.png" and "ot_002" in look["mask"]
    (body,) = asked
    ask, reference = omnitexture.RETOUCH_ASK, omnitexture.RETOUCH_REFERENCE
    assert ask.endswith(".") and body["prompt"] == f"{ask} {reference}" == omnitexture.retouch_prompt()
    # The artist's own words from the field above "Render Masked": a sentence of their own after what to do.
    _patch, _worker, told, _dir = _retouch(tmp_path / "told", monkeypatch, FakeAlbedo(ready=False), own=("1_front.png",),
                                           params={"retouch": {**RETOUCH, "words": "  a red\nstripe  "}})
    assert told[0]["prompt"] == f"{ask} a red stripe. {reference}"
    # "No Facets": the worker is asked for a depth map without the model's facets, and the record says so.
    assert look["smooth"] is False and "smooth" not in json.loads(
        (prop_dir / "omnitexture" / "ot_002" / "retouch" / "request.json").read_text(encoding="utf-8"))["retouch"]
    _patch, smoothly, _asked, smooth_dir = _retouch(tmp_path / "smooth", monkeypatch, FakeAlbedo(ready=False),
                                                    params={"retouch": {**RETOUCH, "smooth": True}})
    assert next(call for call in smoothly.calls if call["cmd"] == "look")["smooth"] is True
    assert json.loads((smooth_dir / "omnitexture" / "ot_002" / "retouch" / "request.json").read_text(
        encoding="utf-8"))["retouch"]["smooth"] is True
    example = Path(body["ref_images"][-1])
    assert [Path(p).name for p in body["ref_images"][:2]] == ["1-viewport.png", "2-depth.png"]
    assert example.name.startswith("1_front-") and example.parent == prop_dir / "omnitexture" / "examples"
    assert Path(body["init_image"]).name == "1-viewport.png" and (body["width"], body["height"]) == (1024, 1024)
    # Drawn anew where the view is masked, and held to the view everywhere else: free, Qwen-Image gave back its
    # example picture instead of the view.
    assert (Path(body["mask_image"]).name, body["strength"]) == ("redrawn.png", 1.0) == (omnitexture.REDRAWN, omnitexture.RETOUCH_STRENGTH)
    # ... whatever strength a job names (the stage's views take one): below 1 the masked part would start from the
    # magenta itself.
    _patch, _worker, weak, _dir = _retouch(tmp_path / "weak", monkeypatch, FakeAlbedo(ready=False), own=("1_front.png",),
                                           params={"retouch": RETOUCH, "strength": 0.6})
    assert weak[0]["strength"] == 1.0
    assert Path(body["mask_image"]).parent == Path(body["init_image"]).parent
    assert body["keep_prefix"] is False and body["cfg_scale"] == 1.0
    assert 1 <= body["seed"] < 2 ** 31
    assert {key: value if key == "cmd" else Path(value).name for key, value in repaint.items()} == {
        "cmd": "repaint", "picture": "answer.png", "keep": "projected.png", "layer": "layer.webp"}
    assert finish == {"cmd": "finish", "out": finish["out"], "tone": False,
                      "maps": str(prop_dir / "omnitexture" / "ot_001" / "omnitexture.glb")}, "the model shown's maps"
    folder = prop_dir / "omnitexture" / "ot_002"
    assert patch["glb"] == "omnitexture/ot_002/omnitexture.glb" and (folder / "omnitexture.glb").is_file()
    assert sorted(p.name for p in (folder / "retouch").iterdir()) == [
        "1-viewport.png", "2-depth.png", "answer.png", "layer.webp", "mask.png",
        "projected.png", "redrawn.png", "request.json"]
    record = json.loads((folder / "retouch" / "request.json").read_text(encoding="utf-8"))
    assert (record["start_image"], record["redrawn"], record["strength"]) == ("1-viewport.png", "redrawn.png", 1.0)
    assert "mask_image" not in record
    assert record["retouch"]["from"].endswith("ot_001/omnitexture.glb")
    assert record["retouch"]["example"] == "front", "the side the example shows, for the page"
    assert record["retouch"]["delit"] is True
    assert record["pictures"] == ["picture 1: 1-viewport.png", "picture 2: 2-depth.png",
                                  f"picture 3: prop: omnitexture/examples/{example.name}"]
    assert record["seed"] == body["seed"] and record["retouch"]["tries"] == [{"seed": body["seed"], "left": 0.4}]
    assert patch["steps"] == ["omnitexture/ot_001/omnitexture.glb", "omnitexture/ot_002/omnitexture.glb"]
    assert patch["repaints"] == [{"glb": "omnitexture/ot_002/omnitexture.glb", "fade": 1.0,
                                  "under": "omnitexture/ot_001/omnitexture.glb",
                                  "picture": "omnitexture/ot_002/retouch/projected.png",
                                  "layer": "omnitexture/ot_002/retouch/layer.webp"}]
    assert "views" not in patch and patch["bases"] == [] and patch["stale"] is False
    assert patch["stats"]["seed"] == 7 and patch["stats"]["retouch"]["painted"] == 850 \
        and patch["stats"]["retouch"]["folder"] == "omnitexture/ot_002/retouch"
    assert patch["stats"]["retouch"]["seed"] == body["seed"] and patch["stats"]["retouch"]["warning"] is None
    assert not (prop_dir / "omnitexture" / "mask.png").exists(), "the mask went with its repaint"


def test_a_repaint_runs_on_the_kept_worker_and_leaves_it_for_the_next(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """The artist takes up the mask marker: the hub's worker reads the model shown (ready_to_repaint). The repaint's
    job takes that worker - only the model's texture is read, whatever the worker held -, and after it the worker
    stays, holding the model the repaint made: the next repaint, or a fade, loads nothing."""
    from spellcast.adapters import qwen

    async def generate(ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        drawn = Path(body["out_dir"]) / "0001.png"
        drawn.write_bytes(PNG)
        return {"images": [str(drawn)]}

    async def albedo_ready(ctx: StageContext) -> bool:
        return False

    workers: list[FakeLook] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeLook()) or workers[-1])
    monkeypatch.setattr(qwen, "generate", generate)
    monkeypatch.setattr(qwen, "albedo_ready", albedo_ready)
    prop_dir = tmp_path / "prop"
    first = "omnitexture/ot_001/omnitexture.glb"
    (prop_dir / first).parent.mkdir(parents=True)
    (prop_dir / first).write_bytes(b"glTF st 1")
    block: dict[str, Any] = {"glb": first, "views": ["omnitexture/ot_001/views/0-front/answer.png"], "steps": [],
                             "stats": {"seconds": 60.0}}
    # Short of memory, no worker is started ahead; with it, one reads the model shown and stays.
    monkeypatch.setattr(omnitexture, "free_ram_mb", lambda: omnitexture.READY_MIN_RAM_MB - 1)
    assert omnitexture.ready_to_repaint(prop_dir, block) is False and not workers
    monkeypatch.setattr(omnitexture, "free_ram_mb", lambda: 64_000)
    assert omnitexture.ready_to_repaint(prop_dir, block) is True
    (worker,) = workers
    assert [call["cmd"] for call in worker.calls] == ["load"] and worker.calls[0]["plan"] is False
    assert omnitexture.ready_to_repaint(prop_dir, block) is True and len(worker.calls) == 1, "there already: kept"
    assert omnitexture.ready_to_repaint(prop_dir, {**block, "glb": "omnitexture/ot_009/omnitexture.glb"}) is False

    def repaint(block: dict[str, Any]) -> dict[str, Any]:
        (prop_dir / "omnitexture" / "mask.png").write_bytes(PNG)
        patch = asyncio.run(omnitexture.run(_st_ctx(prop_dir), {"mesh": {"glb": "mesh/mesh.glb"}, "omnitexture": block},
                                             {"retouch": RETOUCH}))
        return {**block, **patch}

    block = repaint(block)
    assert len(workers) == 1, "the worker that was ready: none started, nothing loaded again"
    cmds = [(call["cmd"], Path(call["glb"]).parent.name if call["cmd"] == "texture" else None) for call in worker.calls]
    assert cmds == [("load", None), ("texture", "ot_001"), ("look", None), ("left", None), ("repaint", None),
                    ("finish", None), ("texture", "ot_002")], "the model shown read first, the one made after"
    assert omnitexture._fading is not None and omnitexture._fading.model == block["glb"] and worker.alive()
    block = repaint(block)
    assert len(workers) == 1 and [call["cmd"] for call in worker.calls].count("load") == 1
    assert [Path(call["glb"]).parent.name for call in worker.calls if call["cmd"] == "texture"] \
        == ["ot_001", "ot_002", "ot_002", "ot_003"]
    assert block["steps"] == [first, "omnitexture/ot_002/omnitexture.glb", "omnitexture/ot_003/omnitexture.glb"]
    # Too little memory free once a repaint is done: its worker is let go instead of kept.
    monkeypatch.setattr(omnitexture, "free_ram_mb", lambda: omnitexture.KEEP_MIN_RAM_MB - 1)
    stopped: list[bool] = []
    monkeypatch.setattr(worker, "stop", lambda: stopped.append(True))
    repaint(block)
    assert stopped and omnitexture._fading is None


def test_a_repaint_of_a_step_back_finds_the_kept_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl+Z after a repaint shows the model before it, which the worker's own model does not lie under: the
    steps have one surface, so the worker stays and reads the texture of the step shown - also when the mask
    marker is taken up. A model it cannot read in place (another texture size) has one loaded anew."""
    from spellcast.adapters import qwen

    async def generate(ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        drawn = Path(body["out_dir"]) / "0001.png"
        drawn.write_bytes(PNG)
        return {"images": [str(drawn)]}

    async def albedo_ready(ctx: StageContext) -> bool:
        return False

    class Sized(FakeLook):
        refuses = False

        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if request["cmd"] == "texture" and self.refuses:
                self.calls.append(request)
                raise StageError("That model's texture is 2048 x 2048 pixels, not this one's 4096 x 4096.")
            return super().call(request)

        def stop(self) -> None:
            self.stopped = True

    workers: list[Sized] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(Sized()) or workers[-1])
    monkeypatch.setattr(qwen, "generate", generate)
    monkeypatch.setattr(qwen, "albedo_ready", albedo_ready)
    prop_dir = tmp_path / "prop"
    first = "omnitexture/ot_001/omnitexture.glb"
    (prop_dir / first).parent.mkdir(parents=True)
    (prop_dir / first).write_bytes(b"glTF st 1")
    block: dict[str, Any] = {"glb": first, "views": ["omnitexture/ot_001/views/0-front/answer.png"], "steps": [],
                             "stats": {}}

    def repaint(block: dict[str, Any]) -> dict[str, Any]:
        (prop_dir / "omnitexture" / "mask.png").write_bytes(PNG)
        patch = asyncio.run(omnitexture.run(_st_ctx(prop_dir), {"mesh": {"glb": "mesh/mesh.glb"}, "omnitexture": block},
                                             {"retouch": RETOUCH}))
        return {**block, **patch}

    block = repaint(block)
    back = {**block, "glb": first}                          # Ctrl+Z
    assert omnitexture._one_surface(back) == [block["glb"], first]
    assert omnitexture.ready_to_repaint(prop_dir, back) is True and len(workers) == 1, "the worker it has"
    repaint(back)
    assert len(workers) == 1 and [call["cmd"] for call in workers[0].calls].count("load") == 1
    workers[0].refuses = True
    repaint(back)
    assert len(workers) == 2 and workers[0].stopped and workers[1].calls[0]["cmd"] == "load"


def test_an_example_that_cannot_be_fitted_costs_the_repaint_its_lighting_pass_alone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker cannot make the example picture fit (a picture it cannot read): the artist is told, the example
    goes as it is, and the repaint is made all the same - the look asked after it does not fail with it."""
    class NoFit(FakeLook):
        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if request["cmd"] == "fit":
                self.calls.append(request)
                raise StageError("the example picture cannot be read")
            return super().call(request)

    monkeypatch.setitem(globals(), "FakeLook", NoFit)       # (_retouch makes its worker by that name)
    warnings: list[str] = []
    add_on = FakeAlbedo()
    patch, worker, asked, _ = _retouch(tmp_path, monkeypatch, add_on, own=("1_front.png",), warnings=warnings)
    assert patch["glb"] == "omnitexture/ot_002/omnitexture.glb" and "shown as it is" in warnings[0]
    assert not add_on.calls and Path(asked[0]["ref_images"][-1]).name == "1_front.png"
    assert [call["cmd"] for call in worker.calls] == ["load", "fit", "look", "left", "repaint", "finish", "texture"]


def test_a_look_that_fails_is_told_at_once_and_the_examples_pass_ends_behind_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing of the mask in sight on a side's first repaint: the artist hears it without waiting for the
    example's lighting pass, which ends behind the job - its picture is kept for the next try, no scratch left."""
    from spellcast.adapters import qwen

    class Unsighted(FakeLook):
        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if request["cmd"] == "look":
                self.calls.append(request)
                raise StageError("Nothing of what you masked is in sight from here.")
            return super().call(request)

    passes: list[str] = []

    async def albedo(ctx: StageContext, picture: Path, out: Path, model: str) -> Path:
        passes.append("began")
        await asyncio.sleep(0.3)
        out.write_bytes(picture.read_bytes())
        passes.append("ended")
        return out

    async def albedo_ready(ctx: StageContext) -> bool:
        return True

    worker = Unsighted()
    monkeypatch.setattr(omnitexture, "Worker", lambda: worker)
    monkeypatch.setattr(qwen, "albedo", albedo)
    monkeypatch.setattr(qwen, "albedo_ready", albedo_ready)
    prop_dir = tmp_path / "prop"
    shown = "omnitexture/ot_001/omnitexture.glb"
    (prop_dir / shown).parent.mkdir(parents=True)
    (prop_dir / shown).write_bytes(b"glTF st 1")
    (prop_dir / "omnitexture" / "mask.png").write_bytes(PNG)
    (prop_dir / "mesh" / "views").mkdir(parents=True)
    (prop_dir / "mesh" / "views" / "0_front.png").write_bytes(PNG)
    block = {"glb": shown, "views": ["omnitexture/ot_001/views/0-front/answer.png"], "steps": [], "stats": {}}

    async def main() -> None:
        with pytest.raises(StageError, match="in sight"):
            await omnitexture.run(_st_ctx(prop_dir), {"mesh": {"glb": "mesh/mesh.glb"}, "omnitexture": block},
                                  {"retouch": RETOUCH})
        assert passes == ["began"], "told while the pass is still at work"
        await asyncio.sleep(0.6)

    asyncio.run(main())
    kept = sorted(p.name for p in (prop_dir / "omnitexture" / "examples").iterdir())
    assert passes == ["began", "ended"] and len(kept) == 1 and kept[0].startswith("0_front-"), kept


def test_a_repaints_worker_let_go_leaves_another_session_of_the_prop_its_folder(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session of the same prop kept between a repaint's end and its worker's return (the page readied one, or
    a fade made one) writes into the folder the repaint's worker had: letting that worker go leaves the folder.
    A worker that stopped meanwhile is not kept either."""
    workers: list[FakeLook] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeLook()) or workers[-1])
    prop_dir = tmp_path / "prop"
    shown = "omnitexture/ot_001/omnitexture.glb"
    (prop_dir / shown).parent.mkdir(parents=True)
    (prop_dir / shown).write_bytes(b"glTF st 1")
    block = {"glb": shown, "views": [], "steps": [], "stats": {}}
    taken = omnitexture._session_taken(prop_dir, omnitexture._one_surface(block), shown)    # a repaint job's
    assert omnitexture._fading is None, "out of keeping while the job has it"
    assert omnitexture.ready_to_repaint(prop_dir, block) is True        # ... gets _fade_lock before _session_back
    kept = omnitexture._fading
    omnitexture._session_back(taken, shown)
    assert omnitexture._fading is kept and kept.scratch.is_dir() and len(workers) == 2
    omnitexture.close_fades()
    gone = omnitexture._session_taken(prop_dir, omnitexture._one_surface(block), shown)
    monkeypatch.setattr(gone.worker, "alive", lambda: False)
    omnitexture._session_back(gone, shown)
    assert omnitexture._fading is None and not gone.scratch.exists()


def test_the_repaints_worker_is_kept_whatever_fails_once_its_model_is_made(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """The model is made and in its folder; clearing the mask file away then fails (a program holds it open): the
    job fails, but its worker is kept as after any repaint - not left running as nobody's."""
    mask = Path("omnitexture") / "mask.png"
    unlink = Path.unlink

    def held(self: Path, missing_ok: bool = False) -> None:
        if self.parts[-2:] == mask.parts:
            raise PermissionError("the mask is held open")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", held)
    with pytest.raises(PermissionError):
        _retouch(tmp_path, monkeypatch, FakeAlbedo(ready=False))
    monkeypatch.setattr(Path, "unlink", unlink)
    kept = omnitexture._fading
    assert kept is not None and kept.model == "omnitexture/ot_002/omnitexture.glb" and kept.worker.alive()


def test_a_hand_painting_lets_go_of_a_worker_that_read_the_model_while_it_was_written(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repaint's worker is kept again behind the job's answer, reading the model it made; a hand painting saved
    into that model at the same moment finds no session before it writes - the one kept meanwhile, which may hold
    the model as it was, is let go once the file is written."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 1)
    session: list[Any] = []

    class Painting(FakeHandPaint):
        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if request["cmd"] == "hand_paint" and not session:      # a repaint's worker comes back meanwhile
                monkeypatch.setattr(omnitexture, "Worker", FakeHandPaint)
                session.append(omnitexture._session_taken(prop_dir, steps, steps[1]))
                omnitexture._session_back(session[0], steps[1])
                assert omnitexture._fading is session[0]
            return super().call(request)

    monkeypatch.setattr(omnitexture, "Worker", Painting)
    patch = tmp_path / "patch.rgba"
    patch.write_bytes(b"\x01" * 64)
    omnitexture.hand_paint(prop_dir, steps[1], patch, 4, 4)
    assert session and omnitexture._fading is None and session[0].worker.stopped


def test_a_repaint_that_fails_before_its_picture_goes_on_keeps_the_worker_for_the_next_try(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing of the mask in sight (the worker's word), or Qwen-Image failing: the worker still holds the model
    shown and stays for the artist's next try. Failing with the picture half on the model, it is let go."""
    from spellcast.adapters import qwen

    class Unsighted(FakeLook):
        fail = "look"

        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if request["cmd"] == self.fail:
                self.calls.append(request)
                raise StageError("Nothing of what you masked is in sight from here.")
            return super().call(request)

        def stop(self) -> None:
            self.stopped = True

    async def generate(ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        drawn = Path(body["out_dir"]) / "0001.png"
        drawn.write_bytes(PNG)
        return {"images": [str(drawn)]}

    async def albedo_ready(ctx: StageContext) -> bool:
        return False

    workers: list[Unsighted] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(Unsighted()) or workers[-1])
    monkeypatch.setattr(qwen, "generate", generate)
    monkeypatch.setattr(qwen, "albedo_ready", albedo_ready)
    prop_dir = tmp_path / "prop"
    shown = "omnitexture/ot_001/omnitexture.glb"
    (prop_dir / shown).parent.mkdir(parents=True)
    (prop_dir / shown).write_bytes(b"glTF st 1")
    (prop_dir / "omnitexture" / "mask.png").write_bytes(PNG)
    block = {"glb": shown, "views": ["omnitexture/ot_001/views/0-front/answer.png"], "steps": [], "stats": {}}

    def repaint() -> None:
        asyncio.run(omnitexture.run(_st_ctx(prop_dir), {"mesh": {"glb": "mesh/mesh.glb"}, "omnitexture": block},
                                    {"retouch": RETOUCH}))

    with pytest.raises(StageError, match="in sight"):
        repaint()
    (worker,) = workers
    assert omnitexture._fading is not None and omnitexture._fading.model == shown and worker.alive(), "kept"
    assert [call["cmd"] for call in worker.calls] == ["load", "look", "texture"]
    assert not list((prop_dir / "omnitexture").glob("ot_002*")), "nothing half done is left"
    worker.fail = "finish"
    with pytest.raises(StageError):
        repaint()
    assert len(workers) == 1 and worker.stopped and omnitexture._fading is None, "its picture half on: let go"
    assert not list((prop_dir / "omnitexture").glob("ot_002*"))


def test_a_repaints_example_has_its_lighting_taken_off_once_per_picture(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """The example a repaint is shown is the prop's own picture, lit as it was drawn, while the view it helps to
    restore is flat: its lighting is taken off first (the worker makes it fit the pass, the add-on takes the
    lighting off), and what comes back is kept in the prop's omnitexture/examples - the next repaint from that side
    asks nobody, a repaint from another side makes that side's, and a picture drawn anew gets a new one beside the
    old (the repaints made with that one still name it). Without the add-on, or when the pass fails, the picture
    goes as it is and nothing is kept (a failure is told)."""
    from spellcast.adapters import qwen

    prop_dir = tmp_path / "prop"
    views = prop_dir / "mesh" / "views"
    views.mkdir(parents=True)
    front, back = views / "0_front.png", views / "1_back.png"
    front.write_bytes(b"front as drawn")
    back.write_bytes(b"back as drawn")
    add_on = FakeAlbedo()

    async def albedo_ready(ctx: StageContext) -> bool:
        return add_on.ready

    monkeypatch.setattr(qwen, "albedo", add_on)
    monkeypatch.setattr(qwen, "albedo_ready", albedo_ready)
    told: list[str] = []
    ctx = dataclasses.replace(_st_ctx(prop_dir), warn=told.append)
    worker = FakeLook()

    def shown(picture: Path) -> tuple[Path, bool]:
        async def asked() -> tuple[Path, bool]:
            return await (await omnitexture._example_delit(ctx, omnitexture._Line(worker), picture, "turbo"))

        return asyncio.run(asked())

    kept = prop_dir / "omnitexture" / "examples"
    first, delit = shown(front)
    assert delit and first.parent == kept and first.name.startswith("0_front-") and first.suffix == ".png"
    assert first.read_bytes() == b"fit front as drawn", "what the add-on gave back, of the picture made to fit"
    (fit,) = worker.calls
    assert (fit["cmd"], fit["most"], fit["step"]) == ("fit", 1024, 32) and Path(fit["picture"]) == front.resolve()
    assert len(add_on.calls) == 1 and [p.name for p in kept.iterdir()] == [first.name], "no scratch file is left"
    assert shown(front) == (first, True) and len(add_on.calls) == 1 and len(worker.calls) == 1, "kept: nobody asked"
    other, delit = shown(back)
    assert delit and other.name.startswith("1_back-") and len(add_on.calls) == 2, "another side: that side's own"
    assert sorted(p.name for p in kept.iterdir()) == sorted([first.name, other.name])
    # The picture drawn anew (another size here): its example is made anew, and the old one stays for its repaints.
    front.write_bytes(b"front, drawn again")
    again, delit = shown(front)
    assert delit and again != first and again.read_bytes() == b"fit front, drawn again"
    assert first.read_bytes() == b"fit front as drawn"
    assert sorted(p.name for p in kept.iterdir()) == sorted([first.name, again.name, other.name])
    # The pass fails: the picture as it is, told, nothing kept - and the next repaint tries again.
    front.write_bytes(b"front, a third time")
    add_on.fail[len(add_on.calls)] = StageError("No room on the card.")
    assert shown(front) == (front, False) and len(told) == 1 and "No room on the card." in told[0]
    assert sorted(p.name for p in kept.iterdir()) == sorted([first.name, again.name, other.name]), "nothing new, no scratch"
    assert shown(front)[1] is True, "tried again, and made"
    # A card that has to start again is not swallowed; without the add-on the picture goes as it is, untold.
    front.write_bytes(b"front, once more ...")
    add_on.fail[len(add_on.calls)] = ToolNeedsRestart("Qwen-Image 2.1 has to start again after an error. Try again.")
    with pytest.raises(ToolNeedsRestart):
        shown(front)
    add_on.ready = False
    calls = len(add_on.calls)
    assert shown(front) == (front, False) and len(add_on.calls) == calls and len(told) == 1


def test_a_picture_that_kept_the_masks_shape_goes_on_as_it_came_and_the_artist_is_told(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Qwen-Image now and then lays a patch of one colour where the magenta was, instead of the surface restored:
    the worker's "left" tells. The picture is never drawn again: it goes onto the model as it came, and the artist is
    told (Ctrl+Z, then render it again) - as when most of the mask was out of the camera's sight."""
    told: list[str] = []
    patch, _worker, asked, prop_dir = _retouch(tmp_path / "kept", monkeypatch, FakeAlbedo(), params={"seed": 40},
                                              lefts=(80.0, 3.0), seen=300, warnings=told)
    assert [body["seed"] for body in asked] == [40], "one picture"
    retouch = prop_dir / "omnitexture" / "ot_002" / "retouch"
    assert (retouch / "answer.png").is_file() and not list(retouch.glob("rejected-*"))
    record = json.loads((retouch / "request.json").read_text(encoding="utf-8"))
    assert record["seed"] == 40 and record["retouch"]["tries"] == [{"seed": 40, "left": 80.0}]
    assert told == [omnitexture.OUT_OF_SIGHT_WARNING, omnitexture.MASK_LEFT_WARNING]
    assert patch["stats"]["retouch"]["warning"] == " ".join(told)


def test_a_repaints_progress_says_what_it_is_at_and_under_it_what_qwen_image_says(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The busy layer shows each line as one: what the repaint is at and, on a line of their own, Qwen-Image's
    words - once, however much of the mask the picture kept."""
    from spellcast.adapters import qwen

    async def generate(ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        ctx.report(0.5, "Drawing")
        drawn = tmp_path / f"drawn-{body['seed']}.png"
        drawn.write_bytes(PNG)
        return {"images": [str(drawn)]}

    monkeypatch.setattr(qwen, "generate", generate)
    worker = FakeLook()
    worker.lefts = (80.0, 3.0)                      # the picture kept the mask's shape
    said: list[str] = []
    ctx = dataclasses.replace(_st_ctx(tmp_path), report=lambda fraction, words: said.append(words))
    assert asyncio.run(omnitexture._restored(ctx, worker, {"seed": 1}, tmp_path / "answer.png")) == 80.0
    assert said == ["Painting what you masked\nDrawing"]


def test_a_repaint_after_ctrl_z_drops_what_was_taken_back_and_keeps_the_newest_steps(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    steps = [f"omnitexture/ot_{n:03d}/omnitexture.glb" for n in (1, 2, 3)]
    assert omnitexture.steps_after({"glb": steps[1], "steps": steps}, "new") == [steps[0], steps[1], "new"]
    assert omnitexture.steps_after({"glb": steps[0], "steps": []}, "new") == [steps[0], "new"]
    many = [f"s{n}" for n in range(omnitexture.MAX_STEPS)]
    assert omnitexture.steps_after({"glb": many[-1], "steps": many}, "new") == [*many[1:], "new"]
    # Without the add-on too the picture goes on as it is; a request without its camera is refused in plain words.
    _patch, worker, _asked, _dir = _retouch(tmp_path, monkeypatch, FakeAlbedo(ready=False))
    assert Path(worker.calls[3]["picture"]).name == "answer.png" and "colour" not in worker.calls[3]
    for bad in ({}, {**RETOUCH, "tan": 0}, {**RETOUCH, "eye": [1, 2]}, {**RETOUCH, "mask": ""}, "nope",
                {**RETOUCH, "words": ["a red stripe"]}, {**RETOUCH, "smooth": "yes"}):
        with pytest.raises(StageError, match="incomplete"):
            omnitexture.retouch_camera(bad)
    # The artist's words, when there are any: one sentence, kept short.
    assert "words" not in omnitexture.retouch_camera({**RETOUCH, "words": "  "})
    assert omnitexture.retouch_camera({**RETOUCH, "words": "rivets!"})["words"] == "rivets!"
    assert omnitexture.retouch_prompt("Rivets!") == f"{omnitexture.RETOUCH_ASK} Rivets! {omnitexture.RETOUCH_REFERENCE}"
    assert len(omnitexture.retouch_prompt("x" * 5000)) == len(omnitexture.retouch_prompt()) + omnitexture.WORDS_MOST + 2
    # An Omni-Texture made anew starts the steps afresh, and holds no repaint.
    anew, _worker, _warnings = _paint(tmp_path / "anew", monkeypatch, FakeAlbedo())
    assert anew["steps"] == [] and anew["repaints"] == [] and anew["bases"] == []
    # The repaints the models hold: those of steps taken back with Ctrl+Z are gone with them.
    held = [repaint_record(step, 2.0, under=before) for before, step in zip(steps, steps[1:])]
    new = "omnitexture/ot_009/omnitexture.glb"
    kept = omnitexture.steps_after({"glb": steps[1], "steps": steps}, new)
    after = omnitexture.records_after(kept, [*held, repaint_record(new, under=steps[1])], [])
    assert [made["glb"] for made in after["repaints"]] == [steps[1], new] and after["bases"] == []
    assert after["repaints"][0]["fade"] == 2.0 and after["repaints"][1]["fade"] == 1.0


def test_a_repaint_through_the_pages_bent_lens_names_it_to_the_worker_and_keeps_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The page's "Inverse perspective": the retouch names the bent lens ("wide", with "tan" 0 or below as well);
    the worker looks through it and the repaint's record keeps it: put on again (its fade, its eye), it goes
    through that lens. A camera sends none; a lens whose picture would span nothing is refused."""
    bent = {**RETOUCH, "tan": -0.3, "wide": 0.8}
    assert omnitexture.retouch_camera(bent) == bent
    assert "wide" not in omnitexture.retouch_camera(RETOUCH) and "wide" not in omnitexture.retouch_camera({**RETOUCH, "wide": 0})
    for bad in ({**RETOUCH, "tan": -0.3}, {**RETOUCH, "tan": 0.0}, {**bent, "wide": -1.0}, {**bent, "wide": "x"},
                {**bent, "tan": -20.0}, {**bent, "wide": float("inf")}):
        with pytest.raises(StageError, match="incomplete"):
            omnitexture.retouch_camera(bad)
    _patch, worker, _asked, prop_dir = _retouch(tmp_path, monkeypatch, FakeAlbedo(ready=False), params={"retouch": bent})
    look = next(call for call in worker.calls if call["cmd"] == "look")
    assert (look["tan"], look["wide"]) == (-0.3, 0.8)
    record = json.loads((prop_dir / "omnitexture" / "ot_002" / "retouch" / "request.json").read_text(encoding="utf-8"))
    assert (record["retouch"]["tan"], record["retouch"]["wide"]) == (-0.3, 0.8)
    omnitexture.close_fades()           # (the repaint's own worker, kept: this fade is another fake's)
    fading: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: fading.append(FakeFades()) or fading[-1])
    try:
        omnitexture.refade(prop_dir, {**_patch, "stale": False}, _patch["glb"], 2.0)
        (again,) = fading[0].calls[-1]["repaints"]
        assert (again["tan"], again["wide"], again["fade"]) == (-0.3, 0.8, 2.0)
    finally:
        omnitexture.close_fades()


def test_a_repaints_mask_is_the_one_the_page_sent_and_no_other_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repaint job takes the mask the store keeps for it (PUT .../omnitexture/mask), which it removes once
    painted. A job that names another file is refused, and that file stays."""
    other = tmp_path / "other.png"
    other.write_bytes(PNG)
    with pytest.raises(StageError, match="incomplete"):
        _retouch(tmp_path, monkeypatch, FakeAlbedo(), params={"retouch": {**RETOUCH, "mask": "../other.png"}})
    assert other.is_file()


class FakeFades(FakeWorker):
    """The edge fade's worker: "fades" writes the models asked ("outs") and the layers; `stopped` once stopped."""

    stopped = False

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        if request["cmd"] == "texture":
            self.calls.append(request)
            return {"texture": [64, 64]}
        if request["cmd"] != "fades":
            return super().call(request)
        self.calls.append(request)
        _maps_named(request)
        for out in request.get("outs") or []:
            if out:
                Path(out).write_bytes(b"glTF faded")
        for asked in request["repaints"]:
            if request.get("outs") and asked.get("layer"):
                Path(asked["layer"]).write_bytes(PNG)
        return {"painted": [10] * len(request["repaints"])}

    def stop(self) -> None:
        self.stopped = True


def _repainted(prop_dir: Path, count: int) -> list[str]:
    """A prop folder with an Omni-Texture (ot_001) and `count` repaints of it after it (their kept pictures)."""
    steps = [f"omnitexture/ot_{n:03d}/omnitexture.glb" for n in range(1, count + 2)]
    for n, step in enumerate(steps):
        (prop_dir / step).parent.mkdir(parents=True)
        (prop_dir / step).write_bytes(b"glTF")
        if n:
            _kept_repaint(prop_dir, step, n)
    return steps


def _kept_repaint(prop_dir: Path, step: str, seed: int) -> None:
    """What the repaint that made `step` keeps to be put on again: its mask, picture and camera."""
    kept = (prop_dir / step).parent / "retouch"
    kept.mkdir()
    for name in ("mask.png", "projected.png", "answer.png"):
        (kept / name).write_bytes(PNG)
    (kept / "request.json").write_text(json.dumps({"seed": seed, "retouch": {
        key: RETOUCH[key] for key in ("eye", "forward", "up", "tan")}}), encoding="utf-8")


def test_a_change_that_fails_lets_the_kept_worker_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repaint put on again that fails - here Windows refuses to rename the new folder, a file in it held open -
    leaves nothing of it behind, and the kept worker is let go: what it holds by then is not known (after a
    failed hide of the views, a model that is deleted and whose name the next change gives to another). The next
    change loads its model anew."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 1)
    block = {"glb": steps[1], "steps": steps, "stale": False, "repaints": [repaint_record(steps[1], 1.0, under=steps[0])]}
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])

    def refused(source: Any, target: Any) -> None:
        raise PermissionError(5, "Access is denied")

    try:
        assert omnitexture.make_ready(prop_dir, block, steps[1])
        with monkeypatch.context() as held:
            held.setattr(os, "replace", refused)
            with pytest.raises(StageError, match="could not be put on again"):
                omnitexture.refade(prop_dir, block, steps[1], 3.0)
        assert omnitexture._fading is None and workers[0].stopped
        assert sorted(p.name for p in (prop_dir / "omnitexture").iterdir()) == ["ot_001", "ot_002"]
        _patch, renamed = omnitexture.refade(prop_dir, block, steps[1], 3.0)
        assert list(renamed) == [steps[1]] and [call["cmd"] for call in workers[1].calls] == ["load", "fades"]
    finally:
        omnitexture.close_fades()


def test_a_repaint_is_put_on_again_with_another_fade_and_the_later_ones_onto_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The page's fade slider on a repaint: the worker alone - no
    Qwen-Image - reads the model before that repaint once and keeps it for the next change (FadeSession): every
    fade after the first is one "fades" call, the picked repaint with its new fade, the later ones with theirs.
    Every repaint from that one on gets a new folder, its pictures linked into it, and the last of them its model:
    the one the prop shows next, whatever the number of repaints before it. The steps before keep their models as
    they were made. The pointer at a repaint's slider makes the worker ready and writes nothing. Unused, the
    worker is stopped (FADE_IDLE)."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 2)
    block = {"glb": steps[2], "steps": steps, "stale": False,
             "repaints": [repaint_record(steps[1], 1.0, under=steps[0]), repaint_record(steps[2], 2.0, under=steps[1])]}
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])
    try:
        # Made ready for its slider: the model before the repaint loaded, the repaints' sight read - nothing
        # written.
        assert omnitexture.make_ready(prop_dir, block, steps[1])
        (worker,) = workers
        load, ready = worker.calls
        assert Path(load["glb"]) == prop_dir / steps[0] and load["plan"] is False and ready["outs"] is None
        assert ready["ahead"] == 0, "the picked repaint's other fades worked out meanwhile"
        assert ready["earlier"] == []
        assert [asked["fade"] for asked in ready["repaints"]] == [1.0, 2.0]
        assert sorted(p.name for p in (prop_dir / "omnitexture").iterdir()) == ["ot_001", "ot_002", "ot_003", "refade.tmp"]
        # Let go of at x3: one call; both repaints in new folders, the model of the one shown written.
        patch, renamed = omnitexture.refade(prop_dir, block, steps[1], 3.0)
        new = [f"omnitexture/ot_{n:03d}/omnitexture.glb" for n in (4, 5)]
        assert renamed == {steps[2]: new[1]}, "the model shown"
        assert patch == {"glb": new[1], "steps": [steps[0], steps[1], new[1]], "stale": False,
                         "repaints": [repaint_record(steps[1], 1.0, under=steps[0]),      # (the step before: as it was)
                                      repaint_record(new[0], 3.0, under=steps[0]), repaint_record(new[1], 2.0, under=new[0])],
                         "bases": []}
        faded = worker.calls[-1]
        assert faded["cmd"] == "fades" and [asked["fade"] for asked in faded["repaints"]] == [3.0, 2.0]
        first, later = faded["repaints"]
        assert first["eye"] == RETOUCH["eye"] and Path(first["picture"]).name == "projected.png"
        assert "ot_004" in first["layer"] and "ot_005" in later["layer"], "a layer where there was none"
        assert faded["outs"][0] is None and "ot_005.tmp" in faded["outs"][1], "one model: the one shown"
        assert Path(faded["maps"]) == prop_dir / steps[2], "with the other maps of the model shown, not the loaded one's"
        for n, fade in ((4, 3.0), (5, 2.0)):
            folder = prop_dir / "omnitexture" / f"ot_{n:03d}"
            assert (folder / "omnitexture.glb").is_file() == (n == 5) and not folder.with_name(folder.name + ".tmp").exists()
            assert sorted(p.name for p in (folder / "retouch").iterdir()) == [
                "answer.png", "layer.webp", "mask.png", "projected.png", "request.json"]
            assert json.loads((folder / "retouch" / "request.json").read_text(encoding="utf-8"))["retouch"]["fade"] == fade
            assert os.stat(folder / "retouch" / "mask.png").st_nlink == 2, "linked, not copied"
        assert os.stat(prop_dir / "omnitexture" / "ot_002" / "retouch" / "request.json").st_nlink == 1
        # The next change: the same worker, the model not loaded again; the repaint after it keeps its layer.
        block = {**block, **patch}
        patch, renamed = omnitexture.refade(prop_dir, block, new[0], 5.0)
        assert len(workers) == 1 and [call["cmd"] for call in worker.calls].count("load") == 1
        assert [asked["fade"] for asked in worker.calls[-1]["repaints"]] == [5.0, 2.0]
        assert "layer" not in worker.calls[-1]["repaints"][1], "its layer was there: linked"
        # The newest repaint picked: the same worker serves it (the model before both is loaded - the repaint
        # between has none); nothing before it is written again.
        block = {**block, **patch}
        patch, _renamed = omnitexture.refade(prop_dir, block, block["steps"][2], 4.0)
        assert len(workers) == 1 and worker.calls[-1]["outs"][0] is None and worker.calls[-1]["outs"][1]
        assert worker.calls[-1]["ahead"] == 1
        # Unused: stopped (here at once).
        monkeypatch.setattr(omnitexture, "FADE_IDLE", 0.05)
        block = {**block, **patch}
        omnitexture.make_ready(prop_dir, block, block["steps"][2])
        time.sleep(0.4)
        assert worker.stopped and omnitexture._fading is None
        assert not (prop_dir / "omnitexture" / "refade.tmp").exists()
        # The fade stays within what the worker takes; the first step is no repaint; one whose pictures are gone,
        # or whose model before it is, cannot be put on again.
        assert omnitexture.refade(prop_dir, block, block["steps"][2], 99.0)[0]["repaints"][-1]["fade"] \
            == omnitexture.MAX_FADE
        for bad in (steps[0], "omnitexture/ot_077/omnitexture.glb", None):
            with pytest.raises(StageError, match="cannot be faded again"):
                omnitexture.refade(prop_dir, block, bad, 2.0)
        (prop_dir / block["steps"][2]).with_name("retouch").joinpath("projected.png").unlink()
        with pytest.raises(StageError, match="cannot be faded again"):
            omnitexture.refade(prop_dir, block, omnitexture.line_of(block)[1], 2.0)
    finally:
        omnitexture.close_fades()


def test_the_worker_is_made_ready_for_what_the_artist_is_at_within_a_budget(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The page shows a model with repaints: the worker loads the kept model before the newest and is asked what a
    click on that one lays, and the repaints before that model ("earlier") one at a time ("gently"); with the
    pointer at the pictures (`every`), those at once - each as shown: a hidden one may be shown again. Nothing
    is written, and no repaint is the slider's. No worker is started for it with little RAM free (one kept
    serves, whatever is free), and a model without repaints has nothing to make ready."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 3)
    block = {"glb": steps[3], "steps": steps,
             "repaints": [repaint_record(step, under=before, hidden=step == steps[2])
                          for before, step in zip(steps, steps[1:])]}
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])
    free = [omnitexture.READY_MIN_RAM_MB - 1]
    monkeypatch.setattr(omnitexture, "free_ram_mb", lambda: free[0])
    folder = lambda asked: Path(asked["picture"]).parent.parent.name       # noqa: E731
    try:
        assert omnitexture.make_ready(prop_dir, block) is False and not workers, "short of RAM: none started"
        free[0] = omnitexture.READY_MIN_RAM_MB
        assert omnitexture.make_ready(prop_dir, block) is True
        (worker,) = workers
        load, ready = worker.calls
        assert Path(load["glb"]) == prop_dir / steps[2] and ready["outs"] is None and ready["ahead"] is None
        assert [folder(asked) for asked in ready["repaints"]] == ["ot_004"] and ready["gently"] is True
        free[0] = 0
        assert omnitexture.make_ready(prop_dir, block, every=True) is True, "the worker kept serves"
        every = worker.calls[-1]
        assert every["gently"] is False and every["outs"] is None and every["ahead"] is None
        for asked in (ready, every):
            assert [folder(one) for one in asked["earlier"]] == ["ot_002", "ot_003"]
            assert not any(one["hidden"] for one in [*asked["repaints"], *asked["earlier"]])
        assert omnitexture.make_ready(prop_dir, block, steps[3]) is True
        slider = worker.calls[-1]
        assert (slider["ahead"], slider["earlier"]) == (0, []), "the pointer at a slider: that repaint's fades alone"
        bare = {"glb": steps[0], "steps": steps[:1], "repaints": []}
        assert omnitexture.make_ready(prop_dir, bare) is False and len(worker.calls) == 4
        assert omnitexture.make_ready(prop_dir, block, "omnitexture/ot_077/omnitexture.glb") is False
        assert sorted(p.name for p in (prop_dir / "omnitexture").glob("ot_*")) == ["ot_001", "ot_002", "ot_003", "ot_004"]
    finally:
        omnitexture.close_fades()


def test_a_worker_that_could_not_be_made_ready_is_kept_unless_it_stopped(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Making ready changes nothing, so a failure of it leaves the kept worker as it was - what it holds is still
    known - and only answers False: the change that follows says what is wrong. A worker that stopped is let go."""
    class Refusing(MortalFades):
        refuses = False

        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if self.refuses and request["cmd"] == "fades":
                raise StageError("Omni-Texture failed (a folder tidied away meanwhile).")
            return super().call(request)

    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 2)
    block = {"glb": steps[2], "steps": steps,
             "repaints": [repaint_record(step, under=before) for before, step in zip(steps, steps[1:])]}
    workers: list[Refusing] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(Refusing()) or workers[-1])
    try:
        assert omnitexture.make_ready(prop_dir, block) is True
        (worker,) = workers
        worker.refuses = True
        assert omnitexture.make_ready(prop_dir, block, every=True) is False
        assert omnitexture._fading is not None and not worker.stopped, "kept"
        worker.refuses = False
        _patch, renamed = omnitexture.refade(prop_dir, block, steps[2], 2.0)
        assert len(workers) == 1 and list(renamed) == [steps[2]]
        worker.stopped = True
        assert omnitexture.make_ready(prop_dir, {**block, **_patch}) is True and len(workers) == 2, "replaced"
    finally:
        omnitexture.close_fades()


def test_an_earlier_repaint_that_cannot_be_read_does_not_stand_in_a_later_ones_way(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A change lays the repaints after the kept model it starts from; the ones before it are only kept ready for
    a later change. One of those whose pictures are gone, or whose record cannot be read, is left out - the
    change itself goes through. Asked for itself, it is refused as ever."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 4)
    block = {"glb": steps[4], "steps": steps,
             "repaints": [repaint_record(step, under=before) for before, step in zip(steps, steps[1:])]}
    (prop_dir / steps[1]).with_name("retouch").joinpath("projected.png").unlink()
    (prop_dir / steps[2]).with_name("retouch").joinpath("request.json").write_text("{", encoding="utf-8")
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])
    folder = lambda asked: Path(asked["picture"]).parent.parent.name       # noqa: E731
    try:
        assert omnitexture.make_ready(prop_dir, block, every=True) is True
        assert [folder(asked) for asked in workers[0].calls[-1]["earlier"]] == ["ot_004"]
        patch, _renamed = omnitexture.refade(prop_dir, block, steps[4], None, True)
        assert patch["repaints"][-1]["hidden"] is True
        assert [folder(asked) for asked in workers[0].calls[-1]["earlier"]] == ["ot_004"]
        with pytest.raises(StageError, match="cannot be hidden"):
            omnitexture.refade(prop_dir, block, steps[1], None, True)
    finally:
        omnitexture.close_fades()


def test_a_repaint_between_the_kept_model_and_the_one_changed_needs_its_pictures(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a change of an early repaint the later ones have no model of their own: a change of the newest then
    starts from the model before them all and lays each again. One of them without its pictures: the change is
    refused in plain words before anything is asked of the worker, and nothing is made ready."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 3)
    block = {"glb": steps[3], "steps": steps, "stale": False,
             "repaints": [repaint_record(step, under=before) for before, step in zip(steps, steps[1:])]}
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])
    try:
        patch, _renamed = omnitexture.refade(prop_dir, block, steps[1], None, True)
        block = {**block, **patch}
        line = omnitexture.line_of(block)
        assert [(prop_dir / model).is_file() for model in line] == [True, False, False, True]
        (prop_dir / line[2]).with_name("retouch").joinpath("mask.png").unlink()
        asked = len(workers[0].calls)
        with pytest.raises(StageError, match="cannot be hidden"):
            omnitexture.refade(prop_dir, block, line[3], None, True)
        assert omnitexture.make_ready(prop_dir, block) is False and len(workers[0].calls) == asked
        with pytest.raises(StageError, match="can no longer be put on again"):
            omnitexture.take_off(prop_dir, {"omnitexture": block}, repaint=line[3])
    finally:
        omnitexture.close_fades()


def test_a_fade_of_another_prop_loads_its_model_anew_and_another_repaint_of_the_prop_reads_a_texture(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One worker is kept at a time: a fade of another prop stops it and loads that prop's model. Another repaint
    of the same prop keeps it: the model before that repaint has the same surface, so its texture alone is read
    in the loaded one's place."""
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])
    try:
        one, two = tmp_path / "one", tmp_path / "two"
        steps_one, steps_two = _repainted(one, 1), _repainted(two, 2)
        block_one = {"glb": steps_one[1], "steps": steps_one,
                     "repaints": [repaint_record(steps_one[1], 1.0, under=steps_one[0])]}
        block_two = {"glb": steps_two[2], "steps": steps_two,
                     "repaints": [repaint_record(step, 1.0, under=before) for before, step in zip(steps_two, steps_two[1:])]}
        omnitexture.refade(one, block_one, steps_one[1], 2.0)
        omnitexture.refade(two, block_two, steps_two[2], 2.0)
        assert len(workers) == 2 and workers[0].stopped and not workers[1].stopped
        # the second prop's first repaint: the model before it is not the one loaded - its texture is read
        assert omnitexture.make_ready(two, block_two, steps_two[1])
        assert len(workers) == 2 and not workers[1].stopped
        texture, ready = workers[1].calls[-2:]
        assert (texture["cmd"], Path(texture["glb"])) == ("texture", two / steps_two[0]) and ready["cmd"] == "fades"
        # a model of the same prop that is none of this line's (another result: maybe another surface) is loaded
        other = [f"omnitexture/ot_{n:03d}/omnitexture.glb" for n in (8, 9)]
        for model in other:
            (two / model).parent.mkdir()
            (two / model).write_bytes(b"glTF")
        _kept_repaint(two, other[1], 9)
        block_other = {"glb": other[1], "steps": other, "repaints": [repaint_record(other[1], under=other[0])]}
        assert omnitexture.make_ready(two, block_other)
        assert len(workers) == 3 and workers[1].stopped and Path(workers[2].calls[0]["glb"]) == two / other[0]
    finally:
        omnitexture.close_fades()
    assert workers[2].stopped


class MortalFades(FakeFades):
    """A fade's worker that is of no use once stopped, as the real one."""

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.stopped:
            raise StageError("The program that paints the texture stopped unexpectedly.")
        return super().call(request)


def _outcome(function: Callable[..., Any], *args: Any) -> Any:
    try:
        return function(*args)
    except StageError as exc:
        return exc


def test_a_fade_under_way_is_not_stopped_by_the_page_readying_another_repaint(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One worker is kept, for one prop: while it writes a fade's models, a repaint of another prop is pointed at
    (the page readies its worker). That waits; the fade is finished first, and neither fails."""
    entered, go = threading.Event(), threading.Event()

    class Slow(MortalFades):
        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if request["cmd"] == "fades" and request.get("outs") and not entered.is_set():
                entered.set()
                go.wait(10)
            return super().call(request)

    workers: list[Slow] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(Slow()) or workers[-1])
    one, two = tmp_path / "one", tmp_path / "two"
    steps_one, steps_two = _repainted(one, 1), _repainted(two, 1)
    block_one = {"glb": steps_one[1], "steps": steps_one, "repaints": [repaint_record(steps_one[1], under=steps_one[0])]}
    block_two = {"glb": steps_two[1], "steps": steps_two, "repaints": [repaint_record(steps_two[1], under=steps_two[0])]}
    made: dict[str, Any] = {}
    fade = threading.Thread(target=lambda: made.update(fade=_outcome(omnitexture.refade, one, block_one,
                                                                    steps_one[1], 2.0)))
    ready = threading.Thread(target=lambda: made.update(ready=_outcome(omnitexture.make_ready, two, block_two,
                                                                      steps_two[1])))
    try:
        fade.start()
        assert entered.wait(10)
        ready.start()
        time.sleep(0.3)
        assert not workers[0].stopped, "the worker is left alone while it writes the fade's models"
        go.set()
        fade.join(10)
        ready.join(10)
        assert not isinstance(made["fade"], StageError), made["fade"]
        assert made["ready"] is True and len(workers) == 2 and workers[0].stopped and not workers[1].stopped
    finally:
        go.set()
        omnitexture.close_fades()


def test_a_kept_worker_that_stopped_by_itself_is_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The kept worker crashed, or was stopped over a command that took too long: the next fade loads the model
    anew instead of failing on it."""
    workers: list[MortalFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(MortalFades()) or workers[-1])
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 1)
    block = {"glb": steps[1], "steps": steps, "repaints": [repaint_record(steps[1], under=steps[0])]}
    try:
        assert omnitexture.make_ready(prop_dir, block, steps[1])
        workers[0].stopped = True
        patch, _renamed = omnitexture.refade(prop_dir, block, steps[1], 2.0)
        assert len(workers) == 2 and patch["repaints"][0]["fade"] == 2.0
    finally:
        omnitexture.close_fades()


# ---- a picture taken off the model (the page's ×) --------------------------------------------------------------------

def test_a_repaint_taken_off_is_one_more_step_and_the_one_before_still_holds_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The page's × on a repaint: the repaints made after it go on again, each with its own fade, onto the model
    it went onto (the fade's worker, no Qwen-Image), into new folders; the model without it is one more step, so
    the step before still holds it (Ctrl+Z) and nothing of it is gone. A fade there fades the repaint put on
    again, in the worker kept. With nothing after it the model under it is the new step, a copy in a folder of its
    own; with no repaint left, a copy of the result, holding its views. Taken off after a Ctrl+Z, the steps ahead
    go, and the records only they held."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 3)
    records = [repaint_record(step, fade, under=before) for before, step, fade in zip(steps, steps[1:], (1.0, 2.0, 3.0))]
    views = ["omnitexture/ot_001/views/0-front/answer.png"]
    block = {"glb": steps[3], "steps": steps, "repaints": records, "bases": [], "views": views, "stale": False}
    st = [f"omnitexture/ot_{n:03d}/omnitexture.glb" for n in range(5, 9)]
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])
    try:
        patch = omnitexture.take_off(prop_dir, {"omnitexture": block}, repaint=steps[2])
        assert patch == {"glb": st[0], "steps": [*steps, st[0]], "stale": False, "bases": [],
                         "repaints": [*records, repaint_record(st[0], 3.0, under=steps[1])]}
        (worker,) = workers
        load, put_on = worker.calls
        assert Path(load["glb"]) == prop_dir / steps[1] and load["plan"] is False, "the model it went onto"
        (later,) = put_on["repaints"]
        assert later["fade"] == 3.0 and "ot_004" in later["picture"] and "ot_005.tmp" in put_on["outs"][0]
        assert put_on["ahead"] is None, "no repaint picked"
        assert Path(put_on["maps"]) == prop_dir / steps[3], "the other maps the model shown's"
        assert all((prop_dir / step).is_file() for step in [*steps, st[0]])
        assert os.stat(prop_dir / "omnitexture" / "ot_005" / "retouch" / "mask.png").st_nlink == 2
        block = {**block, **patch}
        assert omnitexture.parts_of(block, st[0]) == (steps[0], [records[0], patch["repaints"][-1]])
        assert omnitexture.parts_of(block, steps[3]) == (steps[0], records), "Ctrl+Z: the model with it"
        # A fade of the repaint put on again: the worker kept serves it; the steps before keep theirs.
        faded, renamed = omnitexture.refade(prop_dir, block, st[0], 5.0)
        assert renamed == {st[0]: st[1]} and len(workers) == 1 and [c["cmd"] for c in worker.calls].count("load") == 1
        (out,) = worker.calls[-1]["outs"]
        assert "ot_006.tmp" in out and worker.calls[-1]["ahead"] == 0
        assert faded["steps"] == [*steps, st[1]] and faded["repaints"] == [*records, repaint_record(st[1], 5.0, under=steps[1])]
        block = {**block, **faded}
        # The newest taken off: the model under it, a copy of its own (the first repaint's, its pictures linked),
        # with the other maps of the model shown.
        patch = omnitexture.take_off(prop_dir, {"omnitexture": block}, repaint=st[1])
        copy = repaint_record(st[2], 1.0, under=steps[0])
        assert patch["glb"] == st[2] and patch["steps"] == [*steps, st[1], st[2]] and patch["repaints"][-1] == copy
        assert (prop_dir / st[2]).parent.joinpath("retouch", "projected.png").is_file()
        assert workers[-1].calls == [{"cmd": "with_maps", "model": str(prop_dir / steps[1]),
                                      "maps": str(prop_dir / st[1]), "out": str((prop_dir / st[2]).parent.with_name(
                                          "ot_007.tmp") / "omnitexture.glb")}]
        block = {**block, **patch}
        # The last repaint taken off: a copy of the result, which holds every view.
        patch = omnitexture.take_off(prop_dir, {"omnitexture": block}, repaint=st[2])
        assert patch["glb"] == st[3] and patch["bases"] == [{"glb": st[3], "views": [
            {"folder": "omnitexture/ot_001/views/0-front", "picture": views[0], "layer": None}]}]
        assert omnitexture.parts_of({**block, **patch}, st[3]) == (st[3], [])
        assert [(Path(c["model"]), Path(c["maps"])) for c in workers[-1].calls] == [(prop_dir / steps[0],
                                                                                    prop_dir / st[2])]
        # After Ctrl+Z to the first repaint: the steps ahead go, and what only they held.
        back = {**block, **patch, "glb": steps[1]}
        patch = omnitexture.take_off(prop_dir, {"omnitexture": back}, repaint=steps[1])
        assert patch["steps"] == [steps[0], steps[1], patch["glb"]] and patch["repaints"] == [records[0]]
        assert [made["glb"] for made in patch["bases"]] == [patch["glb"]]
        # What is not on the model shown, or no longer kept, is not taken off.
        for bad in ({"repaint": steps[3]}, {"repaint": "omnitexture/ot_077/omnitexture.glb"}, {}, {"view": "nope"}):
            with pytest.raises(StageError, match="no longer on the model shown"):
                omnitexture.take_off(prop_dir, {"omnitexture": back}, **bad)
        (prop_dir / steps[3]).with_name("retouch").joinpath("mask.png").unlink()
        with pytest.raises(StageError, match="can no longer be put on again"):
            omnitexture.take_off(prop_dir, {"omnitexture": {**block, "glb": steps[3]}}, repaint=steps[1])
        (prop_dir / steps[0]).unlink()
        with pytest.raises(StageError, match="no longer kept"):
            omnitexture.take_off(prop_dir, {"omnitexture": {**block, "glb": steps[1]}}, repaint=steps[1])
    finally:
        omnitexture.close_fades()


def test_a_repaint_taken_off_keeps_the_worker_that_holds_its_model(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The kept worker holds the model before the newest repaint (made ready as the page showed the model). The
    repaint that made that model taken off, it is no model of the line any more - the same surface all the same:
    the worker serves on, by the texture of the model before it."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 3)
    block = {"glb": steps[3], "steps": steps, "bases": [], "stale": False,
             "repaints": [repaint_record(step, under=before) for before, step in zip(steps, steps[1:])]}
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])
    try:
        assert omnitexture.make_ready(prop_dir, block) and omnitexture._fading.model == steps[2]
        patch = omnitexture.take_off(prop_dir, {"omnitexture": block}, repaint=steps[2])
        (worker,) = workers
        assert [call["cmd"] for call in worker.calls] == ["load", "fades", "texture", "fades"]
        assert Path(worker.calls[2]["glb"]) == prop_dir / steps[1] and (prop_dir / patch["glb"]).is_file()
    finally:
        omnitexture.close_fades()


def test_the_newest_repaint_taken_off_leaves_a_step_with_its_model(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a change of an early repaint the later ones have no model of their own. The newest then taken off,
    the model under it is the prop's next step: it is put on again and written - a step always has its file."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 2)
    block = {"glb": steps[2], "steps": steps, "bases": [], "stale": False,
             "repaints": [repaint_record(step, under=before) for before, step in zip(steps, steps[1:])]}
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])
    try:
        patch, _renamed = omnitexture.refade(prop_dir, block, steps[1], 3.0)
        block = {**block, **patch}
        line = omnitexture.line_of(block)
        assert not (prop_dir / line[1]).is_file(), "laid for the newest one's sake: no model of its own"
        patch = omnitexture.take_off(prop_dir, {"omnitexture": block}, repaint=line[2])
        assert (prop_dir / patch["glb"]).is_file() and patch["steps"][-1] == patch["glb"]
        put_on = workers[0].calls[-1]
        assert [asked["fade"] for asked in put_on["repaints"]] == [3.0] and put_on["outs"] == [put_on["outs"][0]]
        assert omnitexture.parts_of({**block, **patch}, patch["glb"])[1][-1]["fade"] == 3.0
    finally:
        omnitexture.close_fades()


class FakeLayout(FakeFades, FakeSheetWorker):
    """A worker that lays the views out in `sheets` and answers what taking a view off reads, as the real one:
    each view's window in its sheet and the texture's size at the load, the sheets in the finished model's stats;
    it also puts repaints on again ("fades"). `shift` moves the windows, as another version's layout would."""

    shift = 0

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        answer = super().call(request)
        alone = [len(views) == 1 for views in self.sheets]
        if request["cmd"] == "load":
            windows = {k: [0, 0, 1024, 1024] if one else [10 + 100 * n + self.shift, 20, 90, 200]
                       for views, one in zip(self.sheets, alone) for n, k in enumerate(views)}
            answer = {**answer, "texture": [64, 64], "windows": [windows[k] for k in sorted(windows)]}
        elif request["cmd"] == "finish":
            answer["stats"] = {**answer["stats"], "texture": 64, "sheets": [
                {"side": 1024 if one else self.side, "views": [self.NAMES[k] for k in views]}
                for views, one in zip(self.sheets, alone)]}
        return answer


def _composed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], Path, list[FakeLayout]]:
    """A prop OmniTextured from three views - the front and the front right in one sheet, the back alone - with
    the albedo add-on -> (the prop, its folder, the workers started from here on)."""
    patch, _worker, _ = _paint(tmp_path, monkeypatch, FakeAlbedo(), worker=FakeLayout([[0, 2], [1]], side=1024))
    workers: list[FakeLayout] = []
    monkeypatch.setattr(omnitexture, "Worker",
                        lambda: workers.append(FakeLayout([[0, 2], [1]], side=1024)) or workers[-1])
    return {"mesh": {"glb": "mesh/mesh.glb"}, "omnitexture": {**patch, "stale": False}}, tmp_path / "prop", workers


def test_a_view_taken_off_composes_the_result_again_from_the_others(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The page's × on a painted view: the worker loads the 3D model as the job did - its views, its sheets - the
    view taken off painting nothing ("skip"), and puts each other view's picture on again as the job did, from
    what the job kept (the add-on's answer; a sheet's whole picture for the views in it):
    no Qwen-Image. Each view's share of the texture and what of it went on are new, beside the new model, which
    is one more step and the record of the views it holds (omnitexture.bases). The last view stays; an Omni-Texture
    whose 3D model was made again, or whose views come out laid out otherwise, is not composed again."""
    prop, prop_dir, workers = _composed(tmp_path, monkeypatch)
    block = prop["omnitexture"]
    front, right, back = (view.rsplit("/", 1)[0] for view in block["views"])
    assert (front, right, back) == tuple(f"omnitexture/ot_001/views/{k}" for k in ("0-front", "2-front_right", "1-back"))
    patch = omnitexture.take_off(prop_dir, prop, view=front)
    made = "omnitexture/ot_002"
    assert patch["glb"] == f"{made}/omnitexture.glb" and patch["steps"] == [ST, patch["glb"]]
    assert patch["repaints"] == [] and patch["stale"] is False
    assert patch["bases"] == [{"glb": patch["glb"], "views": [
        {"folder": folder, "picture": f"{made}/views/{name}/projected.png", "layer": f"{made}/views/{name}/layer.webp"}
        for folder, name in ((right, "2-front_right"), (back, "1-back"))]}]
    assert all((prop_dir / view[key]).is_file() for view in patch["bases"][0]["views"] for key in ("picture", "layer"))
    (worker,) = workers
    load, sheet, alone, finish = worker.calls
    assert (Path(load["glb"]), load["views"], load["together"], load["skip"]) == (prop_dir / "mesh" / "mesh.glb", 3, [1024], [0])
    assert _names(sheet) == {"cmd": "paint", "index": 0, "picture": "sheets/1/albedo.png", "views": [
        {"index": 2, "layer": "views/2-front_right/layer.webp", "keep": "views/2-front_right/projected.png"}]}
    assert "ot_001" in sheet["picture"] and "ot_002.tmp" in sheet["views"][0]["layer"]
    assert _names(alone) == {"cmd": "project", "index": 1, "picture": "views/1-back/albedo.png",
                             "layer": "views/1-back/layer.webp", "keep": "views/1-back/projected.png"}
    assert finish["cmd"] == "finish" and "tone" not in finish, "the own texture retinted, as by the job"
    # The model composed again holds the two views; the step before it, all three.
    block = {**block, **patch}
    assert [v["folder"] for v in omnitexture.views_of(block, omnitexture.parts_of(block, block["glb"])[0])] == [right, back]
    assert len(omnitexture.views_of(block, omnitexture.parts_of(block, ST)[0])) == 3
    # The next: the two taken off are left out, from the job's own pictures again; the last one stays.
    again = omnitexture.take_off(prop_dir, {**prop, "omnitexture": block}, view=back)
    assert workers[-1].calls[0]["skip"] == [0, 1] and [c["cmd"] for c in workers[-1].calls] == ["load", "paint", "finish"]
    assert [v["folder"] for v in again["bases"][-1]["views"]] == [right] and len(again["bases"]) == 2
    block = {**block, **again}
    with pytest.raises(StageError, match="only view"):
        omnitexture.take_off(prop_dir, {**prop, "omnitexture": block}, view=right)
    with pytest.raises(StageError, match="no longer on the model shown"):
        omnitexture.take_off(prop_dir, {**prop, "omnitexture": block}, view=back)
    with pytest.raises(StageError, match="made again"):
        omnitexture.take_off(prop_dir, {**prop, "omnitexture": {**prop["omnitexture"], "stale": True}}, view=front)
    monkeypatch.setattr(FakeLayout, "shift", 3)
    with pytest.raises(StageError, match="laid out otherwise"):
        omnitexture.take_off(prop_dir, prop, view=front)
    assert sorted(p.name for p in (prop_dir / "omnitexture").iterdir()) == ["ot_001", "ot_002", "ot_003"], \
        "nothing left of the one refused"


def test_a_view_taken_off_is_laid_out_with_every_side_the_job_could_take(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The layout follows from the sides it may take, not from the largest sheet it came to: the job's stats keep
    the largest ("sheet_side"); a result from before they did is laid out up to its largest sheet."""
    patch, _worker, _ = _paint(tmp_path, monkeypatch, FakeAlbedo(), worker=FakeLayout([[0, 2], [1]], side=1536),
                               card_side=2048)
    workers: list[FakeLayout] = []
    monkeypatch.setattr(omnitexture, "Worker",
                        lambda: workers.append(FakeLayout([[0, 2], [1]], side=1536)) or workers[-1])
    prop = {"mesh": {"glb": "mesh/mesh.glb"}, "omnitexture": {**patch, "stale": False}}
    front = patch["views"][0].rsplit("/", 1)[0]
    omnitexture.take_off(tmp_path / "prop", prop, view=front)
    assert workers[-1].calls[0]["together"] == list(range(1024, 2049, 128))
    stats = {key: value for key, value in patch["stats"].items() if key != "sheet_side"}
    omnitexture.take_off(tmp_path / "prop", {**prop, "omnitexture": {**prop["omnitexture"], "stats": stats}}, view=front)
    assert workers[-1].calls[0]["together"] == list(range(1024, 1537, 128))


def test_a_view_taken_off_is_laid_out_as_the_job_laid_its_views_out(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker names the layout it painted a result's views in (the finished model's stats), and the result
    composed again asks for that one. A result that names none was painted before results did: on the grid."""
    patch, worker, _ = _paint(tmp_path, monkeypatch, FakeAlbedo(), worker=FakeLayout([[0, 2], [1]], side=1024))
    assert "layout" not in worker.calls[0], "a new painting: the worker's own layout"
    workers: list[FakeLayout] = []
    monkeypatch.setattr(omnitexture, "Worker",
                        lambda: workers.append(FakeLayout([[0, 2], [1]], side=1024)) or workers[-1])
    prop = {"mesh": {"glb": "mesh/mesh.glb"}, "omnitexture": {**patch, "stale": False}}
    front = patch["views"][0].rsplit("/", 1)[0]
    for named, asked in (("rows", "rows"), (None, "grid")):
        stats = {**patch["stats"], "layout": named}
        omnitexture.take_off(tmp_path / "prop", {**prop, "omnitexture": {**prop["omnitexture"], "stats": stats}}, view=front)
        assert workers[-1].calls[0]["layout"] == asked


def test_the_repaints_go_on_again_onto_the_result_composed_without_the_view(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A view taken off a repainted model: the result is composed again without it, and the repaint goes on again
    onto that (the fade's worker), with its fade; the new step is that repaint's, and the step before still holds
    the view and the repaint as they were."""
    prop, prop_dir, workers = _composed(tmp_path, monkeypatch)
    repaint = "omnitexture/ot_002/omnitexture.glb"
    (prop_dir / repaint).parent.mkdir()
    (prop_dir / repaint).write_bytes(b"glTF repainted")
    _kept_repaint(prop_dir, repaint, 9)
    record = repaint_record(repaint, 2.0, under=ST)
    block = {**prop["omnitexture"], "glb": repaint, "steps": [ST, repaint], "repaints": [record]}
    front = block["views"][0].rsplit("/", 1)[0]
    try:
        patch = omnitexture.take_off(prop_dir, {**prop, "omnitexture": block}, view=front)
    finally:
        omnitexture.close_fades()
    base, again = "omnitexture/ot_003/omnitexture.glb", "omnitexture/ot_004/omnitexture.glb"
    assert patch["glb"] == again and patch["steps"] == [ST, repaint, again]
    assert [made["glb"] for made in patch["bases"]] == [base]
    assert patch["repaints"] == [record, repaint_record(again, 2.0, under=base)]
    composer, fades = workers
    assert composer.calls[0]["skip"] == [0] and Path(fades.calls[0]["glb"]) == prop_dir / base
    assert fades.calls[1]["repaints"][0]["fade"] == 2.0 and "ot_004.tmp" in fades.calls[1]["outs"][0]
    block = {**block, **patch}
    assert omnitexture.parts_of(block, again) == (base, [patch["repaints"][1]])
    assert omnitexture.parts_of(block, repaint) == (ST, [record]) and len(omnitexture.views_of(block, ST)) == 3


# ---- hand painting on a step (the page's marker and clone stamp) -------------------------------------------------

def test_a_result_is_composed_again_from_the_larger_pictures_of_its_views(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The detail pass's end (enlarged): the pictures made larger lie beside the ones that went onto the model - a
    sheet's once for the views in it -, and the worker puts those on with all their pixels, as they come: they
    were made from pictures in the tone of the ones before them. The new model is one more step and says what it
    was composed with; its views keep their pictures. A view taken off it later: from the larger pictures again."""
    prop, prop_dir, workers = _composed(tmp_path, monkeypatch)
    block = prop["omnitexture"]
    front, right, back = (view.rsplit("/", 1)[0] for view in block["views"])
    folders = omnitexture.painted_folders(prop_dir, block, omnitexture.views_of(block, ST))
    assert [folder.relative_to(prop_dir).as_posix() for folder in folders] == [
        "omnitexture/ot_001/sheets/1", "omnitexture/ot_001/views/1-back"]
    assert [omnitexture.went_on(folder).name for folder in folders] == ["projected.png", "projected.png"]
    for folder in folders:
        (folder / "upscaled.png").write_bytes(PNG)
    plan = omnitexture.kept_plan(prop_dir, ST)          # the job's worker kept its plan: the pass's takes it
    plan.write_bytes(b"plan")
    patch = omnitexture.enlarged(prop_dir, prop, "upscaled")
    made = "omnitexture/ot_002"
    assert patch["glb"] == f"{made}/omnitexture.glb" and patch["steps"] == [ST, patch["glb"]]
    assert patch["bases"] == [{"glb": patch["glb"], "detail": "upscaled", "views": [
        {"folder": folder, "picture": f"{folder}/projected.png", "layer": f"{made}/views/{name}/layer.webp"}
        for folder, name in ((front, "0-front"), (right, "2-front_right"), (back, "1-back"))]}]
    load, sheet, alone, finish = workers[0].calls
    assert load["views"] == 3 and not load.get("skip") and Path(load["kept_plan"]) == plan
    assert "depth" not in load, "no picture is asked for: no depth map is made"
    assert _names(sheet) == {"cmd": "paint", "index": 0, "picture": "sheets/1/upscaled.png", "scale": 2,
                             "agree": False, "views": [{"index": 0, "layer": "views/0-front/layer.webp"},
                                                       {"index": 2, "layer": "views/2-front_right/layer.webp"}]}
    assert _names(alone) == {"cmd": "project", "index": 1, "picture": "views/1-back/upscaled.png", "scale": 2,
                             "agree": False, "layer": "views/1-back/layer.webp"}
    assert omnitexture.DETAIL_SCALE == 2 and finish["cmd"] == "finish"
    assert Path(finish["maps"]) == prop_dir / ST, "the other maps the model shown's, not the 3D model's"
    # Ctrl+Z shows the result as painted; a view taken off the larger one keeps the others' larger pictures.
    larger = {**prop, "omnitexture": {**block, **patch}}
    again = omnitexture.take_off(prop_dir, larger, view=front)
    assert Path(workers[-1].calls[-1]["maps"]) == prop_dir / patch["glb"]
    assert again["bases"][-1]["detail"] == "upscaled" and again["steps"] == [ST, patch["glb"], again["glb"]]
    assert [_names(call).get("picture") for call in workers[-1].calls[1:3]] == [
        "sheets/1/upscaled.png", "views/1-back/upscaled.png"]
    assert "kept_plan" not in workers[-1].calls[0], "a view fewer: another plan"
    assert "depth" not in workers[-1].calls[0]
    # A picture that went on as painted (the add-on failed) was made larger from the painting: its larger one is
    # still brought to the tone of those before it. One whose larger picture is gone goes on as the job put it.
    (folders[1] / "projected.png").unlink()
    (folders[0] / "upscaled.png").unlink()
    mixed = omnitexture.enlarged(prop_dir, prop, "upscaled")
    _load, sheet, alone, _finish = workers[-1].calls
    assert _names(sheet)["picture"] == "sheets/1/albedo.png" and "scale" not in sheet
    assert (alone["scale"], alone["agree"]) == (2, True) and mixed["bases"][-1]["detail"] == "upscaled"
    assert "kept_plan" not in _load, "a picture brought to the others' tone needs their cameras looked through"
    hidden = {**block, "bases": [{"glb": ST, "hidden": True, "views": []}]}
    with pytest.raises(StageError, match="nothing to make larger"):
        omnitexture.enlarged(prop_dir, {**prop, "omnitexture": hidden}, "upscaled")


def test_a_result_composed_from_larger_pictures_says_so_in_the_project_file_too(tmp_path: Path) -> None:
    """The record of a result composed again keeps what it was composed with through the project's file: the page
    says it, and a view taken off later goes on from the larger pictures."""
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    pid = store.add_prop("P", "Lamp")["id"]
    larger = "omnitexture/ot_002/omnitexture.glb"
    view = {"folder": "omnitexture/ot_001/views/0-front", "picture": "omnitexture/ot_001/views/0-front/projected.png",
            "layer": "omnitexture/ot_002/views/0-front/layer.webp"}
    store.apply_stage_patch("P", pid, "omnitexture", {
        "glb": larger, "steps": [ST, larger], "views": [f"{view['folder']}/answer.png"],
        "bases": [{"glb": larger, "views": [view], "detail": "upscaled"}, {"glb": ST, "views": [view], "detail": "8k"}]})
    for read in (store, ProjectStore(tmp_path / "projects")):
        bases = read.get_prop("P", pid)["omnitexture"]["bases"]
        assert bases == [{"glb": larger, "views": [view], "detail": "upscaled"}, {"glb": ST, "views": [view]}]


def test_only_a_textured_models_sheet_starts_from_its_texture_and_never_is_shown_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A sheet of several views of a model with its own texture starts from it, one step in; a model made without
    its texture is plain grey, which would stay in the painting, so its sheets are drawn from noise like every view
    alone. Neither is shown the model with its texture as a picture. "Upscale / Detail its original" has nothing to
    make finer on such a model, and says so."""
    for textured in (True, False):
        asked: list[dict[str, Any]] = []
        _patch, worker, _ = _paint(tmp_path / str(textured), monkeypatch, FakeAlbedo(), asked=asked,
                                   own=("0_front.png", "1_back.png"), worker=FakeSheetWorker([[0, 2], [1]]),
                                   textured=textured)
        sheet, alone = asked
        assert (Path(sheet["init_image"]).name, sheet["strength"]) == (
            ("model.png", omnitexture.SHEET_STRENGTH) if textured else ("1-render.png", omnitexture.STRENGTH))
        assert (Path(alone["init_image"]).name, alone["strength"]) == ("1-render.png", omnitexture.STRENGTH)
        for body in asked:
            assert "model.png" not in [Path(picture).name for picture in body["ref_images"]]
    with pytest.raises(StageError, match="made without a texture"):
        _paint(tmp_path / "own", monkeypatch, FakeAlbedo(), params={"from_model": True, "detail": "detailed"},
               textured=False)


def test_a_prop_that_asks_for_detail_has_its_worker_keep_the_plan_for_the_pass(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Asked right after the load, beside the model the job writes; an older job's plan the pass never used goes.
    A prop left as painted keeps none, nor one whose kind's network is not on this PC (no pass follows)."""
    from spellcast.adapters import omnitexture_detail

    here = {"upscaled"}
    monkeypatch.setattr(omnitexture_detail, "available", lambda kind: kind in here)
    old = tmp_path / "prop" / "omnitexture" / "ot_000" / omnitexture.PLAN
    old.parent.mkdir(parents=True)
    old.write_bytes(b"plan")
    _patch, worker, _ = _paint(tmp_path, monkeypatch, FakeAlbedo(), params={"detail": "upscaled"})
    assert [call["cmd"] for call in worker.calls[:2]] == ["load", "keep_plan"] and not old.exists()
    assert Path(worker.calls[1]["out"]).parent.name == "ot_001.tmp"
    assert omnitexture.kept_plan(tmp_path / "prop", ST).is_file()
    assert omnitexture.detail_asked({"detail": "original"}) is omnitexture.detail_asked({}) is None
    for case, detail in (("plain", "original"), ("absent", "detailed")):
        _patch, worker, _ = _paint(tmp_path / case, monkeypatch, FakeAlbedo(), params={"detail": detail})
        assert "keep_plan" not in [call["cmd"] for call in worker.calls], case
    assert [omnitexture.detail_here({"detail": kind}) for kind in ("upscaled", "detailed", "original")] == [
        "upscaled", None, None]


class FakeHandPaint(FakeFades):
    """The worker's "hand_paint" as the real one writes its files: the patch after the paint layer before it (as
    the layer), and the model as made with it (as the step's model), each under another name first, then moved."""

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        if request["cmd"] != "hand_paint":
            return super().call(request)
        self.calls.append(request)
        layer, out = Path(request["layer"]), Path(request["out"])
        held = layer.read_bytes() if layer.is_file() else b""
        writes = [(out, Path(request["model"]).read_bytes() + b" + " + held)]
        if request.get("patch"):                # (without one: the layer as it is over another model)
            held += Path(request["patch"]).read_bytes()
            writes = [(layer, held), (out, Path(request["model"]).read_bytes() + b" + " + held)]
        for path, data in writes:
            path.with_name("moved.tmp").write_bytes(data)
            os.replace(path.with_name("moved.tmp"), path)
        return {"painted": len(held), "texture": [request.get("width"), request.get("height")]}


def _hand_painted(prop_dir: Path, step: str) -> Path:
    """What the hub keeps of a step painted by hand: its paint layer, and its model as made -> the layer."""
    folder = (prop_dir / step).parent
    (folder / projects.UNPAINTED_MODEL).write_bytes(b"glTF as made")
    (folder / projects.HAND_PAINT).write_bytes(b"paint of " + step.encode())
    return folder / projects.HAND_PAINT


def test_another_map_painted_by_hand_goes_into_the_steps_model_and_its_model_as_made(
        api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """PUT .../omnitexture/paint?map=: a map other than the base colour goes whole into the step's model and, where
    the step keeps one, its model as made (the base colour's paint layer goes over that one again), by the export
    worker; the thumbnail is drawn again and the bake is out of date as after a base colour painting. 422 for no map
    to paint."""
    from spellcast import exports

    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    store = app.state.hub.store
    pid = _meshed(client, app, "Barrel")
    first = _give_omnitexture(store, "Demo", pid, stats={"texture": 4})
    prop_dir = store.prop_dir("Demo", pid)
    store.set_thumb("Demo", pid, "omnitexture", PNG)
    calls: list[tuple[list[Path], bytes, int, int, str]] = []
    monkeypatch.setattr(exports, "run_model_repaint_worker", lambda models, rgba, w, h, kind: calls.append(
        (list(models), Path(rgba).read_bytes(), w, h, kind)) or {"files": []})
    url = f"/api/projects/Demo/props/{pid}/omnitexture/paint"

    def paint(kind: str) -> Any:
        return client.put(url, params={"glb": first, "width": 4, "height": 4, "map": kind}, content=b"\x07" * 64)

    saved = paint("orm")
    assert saved.status_code == 200, saved.text
    assert calls == [([prop_dir / first], b"\x07" * 64, 4, 4, "orm")]
    assert "omnitexture" not in saved.json()["thumbs"] and not list(prop_dir.glob(".paint-*"))
    _hand_painted(prop_dir, first)
    assert paint("normal").status_code == 200
    assert calls[-1][0] == [prop_dir / first, (prop_dir / first).with_name(projects.UNPAINTED_MODEL)]
    assert calls[-1][4] == "normal"
    refused = paint("height")
    assert refused.status_code == 422 and "Only these maps can be painted" in refused.text
    assert len(calls) == 2


def test_a_hand_painting_is_saved_into_its_steps_model_over_the_model_as_made(
        api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """PUT .../omnitexture/paint: the first save keeps the step's model as made (a hard link) and its paint
    layer; every save sends the worker the patch, the layer and the model as made - never the painted one - and
    the step's model is written anew (under another name, then moved: the model as made keeps its bytes). As when
    a repaint changes the model shown: its thumbnail is drawn again and the bake made from it is out of date. A
    step the page stepped away from since is painted all the same; meanwhile Ctrl+Z goes on, but no job, fade or
    picture taken off starts. Refused: no Omni-Texture (404); no kept step, a job of the prop, a fade under way
    (409); too big (413); not the texture's size, or incomplete (422)."""
    from spellcast import server

    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    hub = app.state.hub
    store = hub.store
    pid = _meshed(client, app, "Barrel")
    first = _give_omnitexture(store, "Demo", pid, stats={"texture": 4})
    prop_dir = store.prop_dir("Demo", pid)
    made = (prop_dir / first).read_bytes()
    store.set_thumb("Demo", pid, "omnitexture", PNG)
    store.apply_stage_patch("Demo", pid, "projection", {"glb": "projection/bake.glb", "stale": False,
                                                        "source_mesh": first})
    workers: list[FakeHandPaint] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeHandPaint()) or workers[-1])
    url = f"/api/projects/Demo/props/{pid}/omnitexture"

    def paint(glb: str, body: bytes = b"\x01" * 64, side: int = 4) -> Any:
        return client.put(f"{url}/paint", params={"glb": glb, "width": side, "height": side}, content=body)

    saved = paint(first)
    assert saved.status_code == 200, saved.text
    folder = (prop_dir / first).parent
    (call,) = workers[0].calls
    assert (Path(call["model"]), Path(call["out"]), Path(call["layer"])) == (
        folder / "unpainted.glb", prop_dir / first, folder / "hand-paint.png")
    assert (call["width"], call["height"]) == (4, 4) and not list(prop_dir.glob(".paint-*")), "the patch let go of"
    assert (folder / "unpainted.glb").read_bytes() == made
    assert (prop_dir / first).read_bytes() == made + b" + " + b"\x01" * 64
    prop = saved.json()
    assert "omnitexture" not in prop["thumbs"] and prop["projection"]["stale"] is True
    assert prop["omnitexture"]["glb"] == first and prop["omnitexture"]["steps"] == []
    # The next save: over the layer, from the model as made again.
    assert paint(first, b"\x02" * 64).status_code == 200
    assert (folder / "hand-paint.png").read_bytes() == b"\x01" * 64 + b"\x02" * 64
    assert (prop_dir / first).read_bytes() == made + b" + " + b"\x01" * 64 + b"\x02" * 64
    assert (folder / "unpainted.glb").read_bytes() == made
    # A step the page stepped away from since (Ctrl+Z after painting it) keeps its painting; the shown one's
    # thumbnail stays, the bake (made from the first) is out of date only because it was made from that file.
    second = _give_omnitexture(store, "Demo", pid, number=2, steps=[first, "omnitexture/ot_002/omnitexture.glb"],
                                repaints=[repaint_record("omnitexture/ot_002/omnitexture.glb", under=first)],
                                stats={"texture": 4})
    assert client.post(f"{url}/step", json={"glb": first}).status_code == 200
    store.set_thumb("Demo", pid, "omnitexture", PNG)
    store.apply_stage_patch("Demo", pid, "projection", {"glb": "projection/bake.glb", "stale": False,
                                                        "source_mesh": first})
    away = paint(second)
    assert away.status_code == 200 and (prop_dir / second).read_bytes().endswith(b"\x01" * 64)
    assert "omnitexture" in away.json()["thumbs"] and away.json()["projection"]["stale"] is False
    # Refused.
    other = client.post("/api/projects/Demo/props", json={"name": "Chest"}).json()["id"]
    assert client.put(f"/api/projects/Demo/props/{other}/omnitexture/paint",
                      params={"glb": first, "width": 4, "height": 4}, content=b"\x01" * 64).status_code == 404
    gone = paint("omnitexture/ot_077/omnitexture.glb")
    assert gone.status_code == 409 and "no longer kept" in gone.text
    assert paint(first, side=8, body=b"\x01" * 256).status_code == 422, "not the texture's size"
    assert paint(first, body=b"\x01" * 63).status_code == 422, "incomplete"
    monkeypatch.setattr(server, "MAX_PAINT_BYTES", 32)
    assert paint(first).status_code == 413
    monkeypatch.undo()
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeHandPaint()) or workers[-1])
    hub.fading.add(("Demo", pid))
    try:
        assert paint(first).status_code == 409, "a fade or a picture taken off under way"
    finally:
        hub.fading.discard(("Demo", pid))
    with monkeypatch.context() as busy:
        busy.setattr(hub.jobs, "active_props", lambda project, stage=None: {pid})
        assert paint(first).status_code == 409, "an Omni-Texture job of the prop"
    # While a painting is being saved: Ctrl+Z goes on; nothing that would read the model before it does.
    hub.painting[("Demo", pid)] += 1
    try:
        assert client.post(f"{url}/step", json={"glb": second}).status_code == 200
        for refused in (client.post(f"{url}/fade", json={"glb": second, "fade": 2.0}),
                        client.post(f"{url}/remove", json={"glb": second, "repaint": second}),
                        client.post("/api/jobs", json={"stage": "omnitexture", "project": "Demo", "prop_ids": [pid]})):
            assert refused.status_code == 409 and "being painted on" in refused.text, refused.text
    finally:
        hub.painting[("Demo", pid)] -= 1


def test_the_fades_worker_is_let_go_when_the_model_it_loaded_is_painted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The edge fade's kept worker holds the model under a repaint as it loaded it: a hand painting saved into
    that model lets it go (the next fade loads the painted one); one saved into a later step leaves it (it reads a
    step's paint layer again whenever that file changed)."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 2)
    block = {"glb": steps[2], "steps": steps,
             "repaints": [repaint_record(step, under=before) for before, step in zip(steps, steps[1:])]}
    workers: list[FakeHandPaint] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeHandPaint()) or workers[-1])
    patch = tmp_path / "patch.rgba"
    patch.write_bytes(b"\x01" * 64)
    try:
        assert omnitexture.make_ready(prop_dir, block, steps[2])
        kept = omnitexture._fading
        assert kept is not None and kept.model == steps[1]
        omnitexture.hand_paint(prop_dir, steps[2], patch, 4, 4)
        assert omnitexture._fading is kept and not kept.worker.stopped, "a later step painted: still serves"
        omnitexture.hand_paint(prop_dir, steps[1], patch, 4, 4)
        assert omnitexture._fading is None and kept.worker.stopped, "the model it loaded painted: let go"
        assert omnitexture.make_ready(prop_dir, block, steps[2])
        assert omnitexture._fading is not None and omnitexture._fading is not kept
    finally:
        omnitexture.close_fades()


def test_a_fade_puts_each_steps_hand_paint_on_again_in_its_new_folder(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fade of an earlier repaint puts the repaints from it on again: each step painted by hand has its paint
    layer put on again over its repaint (the worker's "fades": "hand_paint"), and its new folder keeps the layer
    (a hard link); the model shown has its model as made written beside it ("unpainted")."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 2)
    block = {"glb": steps[2], "steps": steps,
             "repaints": [repaint_record(step, under=before) for before, step in zip(steps, steps[1:])]}
    layers = [_hand_painted(prop_dir, step) for step in steps[1:]]
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])
    try:
        patch, _renamed = omnitexture.refade(prop_dir, block, steps[1], 3.0)
    finally:
        omnitexture.close_fades()
    asked = workers[0].calls[-1]["repaints"]
    assert [Path(ask["hand_paint"]) for ask in asked] == layers
    folders = [(prop_dir / record["glb"]).parent for record in patch["repaints"][-2:]]
    assert "unpainted" not in asked[0], "no model of the one before the model shown"
    assert Path(asked[1]["unpainted"]) == folders[1].with_name(folders[1].name + ".tmp") / "unpainted.glb"
    for old, folder in zip(steps[1:], folders):
        assert (folder / "hand-paint.png").read_bytes() == b"paint of " + old.encode()
        assert os.stat(folder / "hand-paint.png").st_nlink == 2, "linked, not copied"


def test_a_view_taken_off_lays_the_results_hand_paint_on_the_one_composed_again(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The result composed again without a view gets the hand paint of the result it replaces over it (the
    worker's "finish": "hand_paint", and the model as made beside it), and keeps the layer in its folder."""
    prop, prop_dir, workers = _composed(tmp_path, monkeypatch)
    layer = _hand_painted(prop_dir, ST)
    patch = omnitexture.take_off(prop_dir, prop, view=prop["omnitexture"]["views"][0].rsplit("/", 1)[0])
    finish = workers[0].calls[-1]
    folder = (prop_dir / patch["glb"]).parent
    assert finish["cmd"] == "finish" and Path(finish["hand_paint"]) == layer
    assert Path(finish["unpainted"]) == folder.with_name(folder.name + ".tmp") / "unpainted.glb"
    assert (folder / "hand-paint.png").read_bytes() == layer.read_bytes()


def test_a_repaint_taken_off_takes_its_steps_hand_paint_with_it_and_keeps_the_later_ones(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repaint taken off: the hand paint of its own step goes with it (its step, kept for Ctrl+Z, still holds
    it), the later steps' goes on again in their new folders; with nothing to put on again, the copy of the model
    under it keeps that model's hand paint and its model as made."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 3)
    records = [repaint_record(step, under=before) for before, step in zip(steps, steps[1:])]
    block = {"glb": steps[3], "steps": steps, "repaints": records, "bases": [], "stale": False}
    gone, later = _hand_painted(prop_dir, steps[2]), _hand_painted(prop_dir, steps[3])
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])
    try:
        patch = omnitexture.take_off(prop_dir, {"omnitexture": block}, repaint=steps[2])
    finally:
        omnitexture.close_fades()
    (asked,) = workers[0].calls[-1]["repaints"]
    assert Path(asked["hand_paint"]) == later and gone.is_file(), "the later step's, not its own"
    assert ((prop_dir / patch["glb"]).parent / "hand-paint.png").read_bytes() == later.read_bytes()
    under = _hand_painted(prop_dir, steps[1])
    copy = omnitexture.take_off(prop_dir, {"omnitexture": {**block, "glb": steps[2]}}, repaint=steps[2])
    folder = (prop_dir / copy["glb"]).parent
    assert (folder / "hand-paint.png").read_bytes() == under.read_bytes()
    assert [(Path(c["model"]), Path(c["out"]).name) for c in workers[-1].calls] == [
        (prop_dir / steps[1], "omnitexture.glb"), ((prop_dir / steps[1]).with_name("unpainted.glb"), "unpainted.glb")]
    assert {Path(c["maps"]) for c in workers[-1].calls} == {prop_dir / steps[2]}, "the model shown's other maps"


# ---- the eye on a picture (the page's click on its middle) --------------------------------------------------------

def test_a_repaint_hidden_keeps_its_place_and_one_kept_worker_serves_every_change(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The page's eye on a repaint: the worker is asked it "hidden" (nothing of it goes on), its record keeps its
    place and its fade, and the model shown is made again as by a fade - one model, whichever repaint it is; no
    step is added, and the steps before keep theirs. Shown again the same way. The worker kept on the model before
    it serves what follows - another repaint's eye, a fade, a repaint taken off - without loading again; one that
    is so already is left alone. The model under a hidden repaint (the repaint after it taken off) is hidden too."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 3)
    records = [repaint_record(step, fade, under=before) for before, step, fade in zip(steps, steps[1:], (1.0, 2.0, 3.0))]
    block = {"glb": steps[3], "steps": steps, "repaints": records, "bases": [], "stale": False}
    workers: list[FakeFades] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeFades()) or workers[-1])

    def hidden(patch: dict[str, Any]) -> list[bool]:
        return [made.get("hidden", False) for made in omnitexture.parts_of(patch, patch["glb"])[1]]

    try:
        patch, renamed = omnitexture.refade(prop_dir, block, steps[1], None, hidden=True)
        new = [f"omnitexture/ot_{n:03d}/omnitexture.glb" for n in (5, 6, 7)]
        assert renamed == {steps[3]: new[2]}, "the model shown"
        assert patch["glb"] == new[2] and patch["steps"] == [*steps[:3], new[2]], "no step added, the others as made"
        assert patch["repaints"] == [*records[:2], repaint_record(new[0], 1.0, under=steps[0], hidden=True),
                                     repaint_record(new[1], 2.0, under=new[0]), repaint_record(new[2], 3.0, under=new[1])]
        assert [(prop_dir / model).is_file() for model in new] == [False, False, True], "one model written"
        (worker,) = workers
        load, put_on = worker.calls
        assert Path(load["glb"]) == prop_dir / steps[0] and put_on["ahead"] is None
        assert [bool(out) for out in put_on["outs"]] == [False, False, True]
        assert [(asked["hidden"], asked["fade"]) for asked in put_on["repaints"]] == [(True, 1.0), (False, 2.0), (False, 3.0)]
        assert "layer" not in put_on["repaints"][0] or "ot_005" in put_on["repaints"][0]["layer"]
        block = {**block, **patch}
        assert omnitexture.refade(prop_dir, block, new[0], None, hidden=True) is None, "hidden already"
        # Made ready while hidden: to be shown again - asked as shown, none of the slider's fades ahead.
        assert omnitexture.make_ready(prop_dir, block, new[0])
        ready = worker.calls[-1]
        assert ready["outs"] is None and ready["ahead"] is None and ready["repaints"][0]["hidden"] is False
        # The newest hidden too: the worker kept on the model before the first writes that step alone.
        patch, renamed = omnitexture.refade(prop_dir, block, new[2], None, hidden=True)
        assert list(renamed) == [new[2]] and hidden({**block, **patch}) == [True, False, True]
        assert [bool(out) for out in worker.calls[-1]["outs"]] == [False, False, True]
        assert [asked["hidden"] for asked in worker.calls[-1]["repaints"]] == [True, False, True]
        block = {**block, **patch}
        # A fade of the one between them leaves both hidden; the first shown again.
        patch, _renamed = omnitexture.refade(prop_dir, block, new[1], 4.0)
        block = {**block, **patch}
        assert hidden(block) == [True, False, True] and omnitexture.parts_of(block, block["glb"])[1][1]["fade"] == 4.0
        patch, _renamed = omnitexture.refade(prop_dir, block, omnitexture.line_of(block)[1], None, hidden=False)
        block = {**block, **patch}
        assert hidden(block) == [False, False, True] and worker.calls[-1]["repaints"][0]["hidden"] is False
        assert len(block["steps"]) == 4 and all((prop_dir / step).is_file() for step in block["steps"])
        # The one between taken off: the newest goes on again onto the first, hidden as it is - the same worker.
        first, between = omnitexture.line_of(block)[1:3]
        taken = omnitexture.take_off(prop_dir, {"omnitexture": block}, repaint=between)
        assert [asked["hidden"] for asked in worker.calls[-1]["repaints"]] == [False, True]
        assert [bool(out) for out in worker.calls[-1]["outs"]] == [False, True]
        assert taken["steps"] == [*block["steps"], taken["glb"]]
        assert taken["repaints"][-1] == repaint_record(taken["glb"], 3.0, under=first, hidden=True)
        assert len(workers) == 1 and [call["cmd"] for call in worker.calls].count("load") == 1
        # The newest taken off: the model under it - never written, so put on again -, hidden as that one is.
        block = {**block, **taken}
        patch, _renamed = omnitexture.refade(prop_dir, block, first, None, hidden=True)
        block = {**block, **patch}
        copied = omnitexture.take_off(prop_dir, {"omnitexture": block}, repaint=block["glb"])
        assert copied["repaints"][-1] == repaint_record(copied["glb"], 1.0, under=steps[0], hidden=True)
        for bad in (steps[0], "omnitexture/ot_077/omnitexture.glb", None):
            with pytest.raises(StageError, match="cannot be hidden or shown"):
                omnitexture.refade(prop_dir, block, bad, None, hidden=True)
    finally:
        omnitexture.close_fades()


def test_the_painted_views_hidden_give_way_to_the_3d_models_own_texture_and_come_back(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The page's eye on a painted view - on all of them at once: hidden, the result they lie on gives way to the
    3D model's texture, recorded with the views it hides and the model that holds them; the repaints go on again
    onto it, each as it lies. No step is added. What was painted by hand goes over the other model (the worker's
    "hand_paint" without a patch). Shown again, the result as it was made is back, under what is painted by hand
    now; the worker kept on the one model is given the other's texture instead of loading it. Each model made
    holds the other maps of the model shown (the worker's "with_maps"). While they are hidden no view is taken
    off; an Omni-Texture whose 3D model was made again does not hide them; a result of the model's own texture
    has none."""
    prop_dir = tmp_path / "prop"
    steps = _repainted(prop_dir, 1)
    (prop_dir / "mesh").mkdir()
    (prop_dir / "mesh" / "mesh.glb").write_bytes(b"glTF mesh")
    views = [f"omnitexture/ot_001/views/{name}/answer.png" for name in ("0-front", "1-back")]
    listed = [{"folder": view.rsplit("/", 1)[0], "picture": view, "layer": None} for view in views]
    block = {"glb": steps[1], "steps": steps, "repaints": [repaint_record(steps[1], 2.0, under=steps[0])], "bases": [],
             "views": views, "source_mesh": "mesh/mesh.glb", "stale": False}
    prop = {"mesh": {"glb": "mesh/mesh.glb"}, "omnitexture": block}
    workers: list[FakeHandPaint] = []
    monkeypatch.setattr(omnitexture, "Worker", lambda: workers.append(FakeHandPaint()) or workers[-1])
    try:
        assert omnitexture.show_views(prop_dir, prop, hidden=False) is None, "shown already"
        patch, renamed = omnitexture.show_views(prop_dir, prop, hidden=True)
        bare, onto = (f"omnitexture/ot_{n:03d}/omnitexture.glb" for n in (3, 4))
        assert renamed == {steps[1]: onto}, "the model shown"
        assert patch["glb"] == onto and patch["steps"] == [steps[0], onto], "no step added, the one before as made"
        assert patch["bases"] == [{"glb": bare, "views": listed, "hidden": True, "shown": steps[0]}]
        assert patch["repaints"] == [repaint_record(onto, 2.0, under=bare)]
        assert (prop_dir / bare).read_bytes() == b"glTF mesh" and os.stat(prop_dir / bare).st_nlink == 1
        laid, worker = workers
        assert laid.calls == [{"cmd": "with_maps", "model": str(prop_dir / "mesh" / "mesh.glb"),
                               "maps": str(prop_dir / steps[1]), "out": str(prop_dir / "omnitexture/ot_003.tmp/omnitexture.glb")}]
        assert Path(worker.calls[0]["glb"]) == prop_dir / bare and "ot_004.tmp" in worker.calls[1]["outs"][0]
        assert Path(worker.calls[1]["maps"]) == prop_dir / steps[1]
        hidden = {**prop, "omnitexture": {**block, **patch}}
        assert omnitexture.views_hidden(hidden["omnitexture"], bare) and not omnitexture.views_hidden(block, steps[0])
        assert omnitexture.views_of(hidden["omnitexture"], bare) == listed
        assert omnitexture.show_views(prop_dir, hidden, hidden=True) is None, "hidden already"
        with pytest.raises(StageError, match="Show them again first"):
            omnitexture.take_off(prop_dir, hidden, view=listed[0]["folder"])
        # Painted by hand while they are hidden; shown again: the result as made with that paint over it.
        layer = _hand_painted(prop_dir, bare)
        patch, renamed = omnitexture.show_views(prop_dir, hidden, hidden=False)
        back, again = (f"omnitexture/ot_{n:03d}/omnitexture.glb" for n in (5, 6))
        assert renamed == {onto: again} and patch["steps"] == [steps[0], again]
        assert patch["bases"] == [{"glb": back, "views": listed}] and patch["repaints"] == [repaint_record(again, 2.0, under=back)]
        folder = (prop_dir / back).parent
        assert (folder / "unpainted.glb").read_bytes() == b"glTF"
        assert (folder / "hand-paint.png").read_bytes() == layer.read_bytes()
        assert (prop_dir / back).read_bytes() == b"glTF + " + layer.read_bytes()
        (painted,) = [call for made in workers for call in made.calls if call["cmd"] == "hand_paint"]
        assert "patch" not in painted and Path(painted["layer"]) == layer
        (laid,) = [call for made in workers for call in made.calls if call["cmd"] == "with_maps"][1:]
        assert (Path(laid["model"]), Path(laid["maps"]), Path(laid["out"]).name) == (
            prop_dir / steps[0], prop_dir / onto, "unpainted.glb"), "the other maps the model shown's"
        # The worker kept on the model without the views is given the other texture: the surface is the same.
        assert [call["cmd"] for call in worker.calls] == ["load", "fades", "texture", "fades"]
        assert Path(worker.calls[2]["glb"]) == prop_dir / back and omnitexture._fading.model == back
        # Hidden again, from a result painted by hand: its model as made is the one named to come back.
        shown = {**prop, "omnitexture": {**block, **patch}}
        patch, _renamed = omnitexture.show_views(prop_dir, shown, hidden=True)
        (record,) = patch["bases"]
        assert record["shown"] == "omnitexture/ot_005/unpainted.glb" and record["hidden"] is True
        folder = (prop_dir / record["glb"]).parent
        assert (folder / "unpainted.glb").read_bytes() == b"glTF mesh"
        assert (prop_dir / record["glb"]).read_bytes() == b"glTF mesh + " + layer.read_bytes()
        with pytest.raises(StageError, match="made again"):
            omnitexture.show_views(prop_dir, {**prop, "omnitexture": {**block, "stale": True}}, hidden=True)
        with pytest.raises(StageError, match="no longer on the model shown"):
            omnitexture.show_views(prop_dir, {**prop, "omnitexture": {**block, "views": []}}, hidden=True)
        (prop_dir / steps[1]).with_name("retouch").joinpath("mask.png").unlink()
        with pytest.raises(StageError, match="can no longer be put on again"):
            omnitexture.show_views(prop_dir, prop, hidden=True)
        assert sorted(p.name for p in (prop_dir / "omnitexture").glob("ot_*")) == [f"ot_{n:03d}" for n in range(1, 9)], \
            "nothing left of the ones refused"
    finally:
        omnitexture.close_fades()


def test_the_pages_eye_hides_a_picture_and_what_is_hidden_stays_so(api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """POST .../omnitexture/hide: a repaint, or the painted views all at once, hidden or shown again -> the prop,
    the model it shows made again and which that is; the bake made from the model it showed is out of date. What is
    hidden is so when the project is read again, and the result the hidden views lie on stays when older folders
    are tidied away. Refused without "hidden", while the page shows another model, and while another change of
    the prop's Omni-Texture is being made."""
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    hub = app.state.hub
    store = hub.store
    pid = _meshed(client, app, "Barrel")
    front = "omnitexture/ot_001/views/0-front"
    first = _give_omnitexture(store, "Demo", pid, views=[f"{front}/answer.png"])
    prop_dir = store.prop_dir("Demo", pid)
    second = "omnitexture/ot_002/omnitexture.glb"
    (prop_dir / second).parent.mkdir()
    (prop_dir / second).write_bytes(b"glTF repainted")
    _kept_repaint(prop_dir, second, 1)
    store.apply_stage_patch("Demo", pid, "omnitexture", {"glb": second, "steps": [first, second],
                                                         "repaints": [repaint_record(second, under=first)]})
    store.apply_stage_patch("Demo", pid, "projection", {"glb": "projection/bake.glb", "stale": False})
    monkeypatch.setattr(omnitexture, "Worker", FakeFades)
    url = f"/api/projects/Demo/props/{pid}/omnitexture/hide"
    try:
        assert client.post(url, json={"glb": second, "repaint": second}).status_code == 422
        assert client.post(url, json={"glb": first, "repaint": second, "hidden": True}).status_code == 409
        hub.fading.add(("Demo", pid))
        try:
            busy = client.post(url, json={"glb": second, "repaint": second, "hidden": True})
            assert busy.status_code == 409 and "being changed" in busy.text
        finally:
            hub.fading.discard(("Demo", pid))
        made = client.post(url, json={"glb": second, "repaint": second, "hidden": True})
        assert made.status_code == 200 and not hub.fading
        third = "omnitexture/ot_003/omnitexture.glb"
        block = made.json()["prop"]["omnitexture"]
        assert made.json()["renamed"] == {second: third} and block["glb"] == third and block["steps"] == [first, third]
        assert block["repaints"] == [repaint_record(third, under=first, hidden=True)]
        assert made.json()["prop"]["projection"]["stale"] is True
        same = client.post(url, json={"glb": third, "repaint": third, "hidden": True})
        assert same.status_code == 200 and same.json()["renamed"] == {} and same.json()["prop"]["omnitexture"] == block
        views = client.post(url, json={"glb": third, "views": True, "hidden": True})
        assert views.status_code == 200, views.text
        bare, onto = (f"omnitexture/ot_{n:03d}/omnitexture.glb" for n in (4, 5))
        block = views.json()["prop"]["omnitexture"]
        assert views.json()["renamed"] == {third: onto} and block["steps"] == [first, onto]
        assert block["bases"] == [{"glb": bare, "hidden": True, "shown": first, "views": [
            {"folder": front, "picture": f"{front}/answer.png", "layer": None}]}]
        assert (prop_dir / bare).read_bytes() == (prop_dir / "mesh" / "mesh.glb").read_bytes()
    finally:
        omnitexture.close_fades()
    # Read again from the project's file: as hidden as before. Tidied: the result the views lie on stays.
    again = ProjectStore(store.root).get_prop("Demo", pid)["omnitexture"]
    assert again["bases"] == block["bases"] and again["repaints"] == [repaint_record(onto, under=bare, hidden=True)]
    for number in (6, 7, 8):
        (prop_dir / "omnitexture" / f"ot_{number:03d}").mkdir()
    store.apply_stage_patch("Demo", pid, "omnitexture", {"glb": onto})
    assert sorted(p.name for p in (prop_dir / "omnitexture").glob("ot_*")) == ["ot_001", "ot_004", "ot_005", "ot_007", "ot_008"]


def test_a_fade_and_a_job_of_one_prop_never_run_together(api: Any, paint: FakePaint,  # noqa: F811
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Both write the prop's next result folder. While a repaint is being faded an Omni-Texture job of the prop is
    refused; while a job of it waits or runs, no worker is made ready for a fade (the page pointing at a repaint)."""
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    pid = _meshed(client, app, "Barrel")
    hub = app.state.hub
    first = _give_omnitexture(hub.store, "Demo", pid)
    hub.fading.add(("Demo", pid))
    try:
        refused = client.post("/api/jobs", json={"stage": "omnitexture", "project": "Demo", "prop_ids": [pid]})
        assert refused.status_code == 409 and "being changed" in refused.text
    finally:
        hub.fading.discard(("Demo", pid))
    readied: list[Any] = []
    monkeypatch.setattr(omnitexture, "make_ready", lambda *args: readied.append(args[2:]) or True)
    url = f"/api/projects/Demo/props/{pid}/omnitexture/fade"
    with monkeypatch.context() as busy:
        busy.setattr(hub.jobs, "active_props", lambda project, stage=None: {pid})
        refused = client.post(url, json={"glb": first, "prepare": True})
        assert refused.status_code == 409 and not readied
    # Nor beside a job of any other prop: the memory and the processor are the tools' first. The page is told so,
    # and the change that follows is only as slow as without.
    with monkeypatch.context() as busy:
        busy.setattr(hub.jobs, "active_projects", lambda: {"Another"})
        left = client.post(url, json={"prepare": True, "all": True})
        assert (left.status_code, left.json()) == (200, {"ready": False, "busy": True}) and not readied
        assert client.post(url, json={"prepare": True, "mask": True}).json() == {"ready": False, "busy": True}
    # The mask marker taken up: the worker is readied for a repaint of the model shown, by its own rule.
    masking: list[Any] = []
    monkeypatch.setattr(omnitexture, "ready_to_repaint", lambda *args: masking.append(args[1]["glb"]) or True)
    assert client.post(url, json={"prepare": True, "mask": True}).json() == {"ready": True}
    assert masking == [hub.store.get_prop("Demo", pid)["omnitexture"]["glb"]] and not readied
    # With no job about: what the page says the artist is at goes to the adapter.
    for body, asked in (({"prepare": True}, (None, False)), ({"prepare": True, "all": True}, (None, True)),
                        ({"glb": first, "prepare": True}, (first, False))):
        made = client.post(url, json=body)
        assert (made.status_code, made.json(), readied.pop()) == (200, {"ready": True}, asked)


def test_the_page_the_hub_and_the_worker_agree_on_the_fade_and_on_the_clay() -> None:
    """Three programs in two languages hold the fade slider's range - the page offers it, the hub checks it, the
    worker works its values out ahead - and two the clay grey of a layer (the worker lays a picture's share over
    it, the page's viewer shows the model in it). Changed in one place alone they would drift apart unnoticed."""
    def read(*parts: str) -> str:
        return Path(omnitexture.__file__).parents[1].joinpath(*parts).read_text(encoding="utf-8")

    def number(text: str, pattern: str) -> float:
        return float(re.search(pattern, text, re.MULTILINE).group(1))

    worker, page = read("launchers", "omnitexture_repaint.py"), read("static", "js", "stages", "rules.js")
    assert number(worker, r"^MAX_FADE = ([\d.]+)$") == number(page, r"^export const MAX_FADE = ([\d.]+);$") \
        == omnitexture.MAX_FADE
    assert number(worker, r"^FADE_STEP = ([\d.]+)$") == number(page, r"^export const FADE_STEP = ([\d.]+);$")
    clay = re.search(r"^CLAY = \((\d+), (\d+), (\d+)\)", read("launchers", "omnitexture_tone.py"), re.MULTILINE)
    viewer = re.search(r"^const CLAY = \{ color: 0x([0-9a-f]{6}),", read("static", "js", "viewer3d.js"), re.MULTILINE)
    assert "{:02x}{:02x}{:02x}".format(*(int(v) for v in clay.groups())) == viewer.group(1)
    # ... and one how deep an inverse lens sees: the page's viewer draws no deeper than the worker looks.
    assert number(read("launchers", "omnitexture_views.py"), r"^LENS_REACH = ([\d.]+)$") \
        == number(read("static", "js", "viewer3d.js"), r"^export const LENS_REACH = ([\d.]+);$")


def test_the_mask_is_kept_for_its_job_and_ctrl_z_steps_between_the_results(api: Any) -> None:
    """The page's routes: the mask of a repaint (a PNG) is kept in the prop's folder for the job that follows, only
    for the Omni-Texture the page shows; Ctrl+Z and Ctrl+Y have the prop show another of its steps - the bake made
    from the one it showed is then out of date - and the folders the steps and the painted views lie in are kept
    when older results are tidied away."""
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    store = app.state.hub.store
    pid = _meshed(client, app, "Barrel")
    project = "Demo"
    first = _give_omnitexture(store, project, pid, number=1, steps=[],
                               views=["omnitexture/ot_001/views/0-front/answer.png"])
    url = f"/api/projects/{project}/props/{pid}/omnitexture"
    sent = client.put(f"{url}/mask", params={"glb": first}, content=PNG)
    assert sent.status_code == 200 and sent.json() == {"mask": "omnitexture/mask.png"}
    assert (store.prop_dir(project, pid) / "omnitexture" / "mask.png").read_bytes() == PNG
    assert client.put(f"{url}/mask", params={"glb": "omnitexture/ot_009/omnitexture.glb"}, content=PNG).status_code == 409
    assert client.put(f"{url}/mask", params={"glb": first}, content=b"not a picture").status_code == 422
    # Three repaints: each a new folder; the first result's folder stays (the views are its own), and the steps'.
    glbs = [first]
    for number in (2, 3, 4):
        glbs.append(_give_omnitexture(store, project, pid, number=number, steps=[*glbs, f"omnitexture/ot_{number:03d}/omnitexture.glb"],
                                       views=["omnitexture/ot_001/views/0-front/answer.png"]))
    folder = store.prop_dir(project, pid) / "omnitexture"
    assert sorted(p.name for p in folder.iterdir() if p.is_dir()) == ["ot_001", "ot_002", "ot_003", "ot_004"]
    store.apply_stage_patch(project, pid, "projection", {"glb": "projection/bake.glb", "stale": False})
    back = client.post(f"{url}/step", json={"glb": glbs[2]})
    assert back.status_code == 200 and back.json()["omnitexture"]["glb"] == glbs[2]
    assert back.json()["omnitexture"]["steps"] == glbs and back.json()["projection"]["stale"] is True
    assert client.post(f"{url}/step", json={"glb": glbs[3]}).json()["omnitexture"]["glb"] == glbs[3]
    assert client.post(f"{url}/step", json={"glb": "omnitexture/ot_077/omnitexture.glb"}).status_code == 404
    # A repaint's fade (the page's slider): the worker's part stands in here; the prop then shows the steps as
    # they were made again, and the page is told which is which. Only a number from 1 to 8, never beside a fade
    # of the same prop that is still being made.
    from spellcast.adapters import omnitexture as adapter

    asked: list[tuple[str, float]] = []

    def refade(prop_dir: Path, block: dict[str, Any], glb: str, fade: float) -> tuple[dict[str, Any], dict[str, str]]:
        asked.append((glb, fade))
        assert client.post(f"{url}/step", json={"glb": glbs[2]}).status_code == 409, "not while it is being faded"
        made = "omnitexture/ot_006/omnitexture.glb"
        (prop_dir / made).parent.mkdir(parents=True)
        (prop_dir / made).write_bytes(b"glTF")
        steps = [made if step == glb else step for step in block["steps"]]
        return ({"glb": made, "steps": steps, "stale": False, "repaints": [
            {"glb": made, "picture": "omnitexture/ot_006/retouch/projected.png", "layer": None, "fade": fade}]},
            {glb: made})

    adapter_refade, adapter.refade = adapter.refade, refade
    try:
        faded = client.post(f"{url}/fade", json={"glb": glbs[3], "fade": 2.5})
    finally:
        adapter.refade = adapter_refade
    assert faded.status_code == 200 and asked == [(glbs[3], 2.5)]
    assert faded.json()["renamed"] == {glbs[3]: "omnitexture/ot_006/omnitexture.glb"}
    block = faded.json()["prop"]["omnitexture"]
    assert block["glb"] == "omnitexture/ot_006/omnitexture.glb" and block["steps"][-1] == block["glb"]
    assert block["repaints"] == [{"glb": block["glb"], "picture": "omnitexture/ot_006/retouch/projected.png",
                                  "layer": None, "fade": 2.5}]
    for bad in (0.5, 9, "2", None, True):
        assert client.post(f"{url}/fade", json={"glb": glbs[3], "fade": bad}).status_code == 422, bad
    assert client.post(f"{url}/step", json={"glb": glbs[2]}).status_code == 200, "free again once it is made"
    # Repaints from before they were recorded are told from the steps: every step after the first, shown by its mask.
    store.apply_stage_patch(project, pid, "omnitexture", {"repaints": []})
    told = store.get_prop(project, pid)["omnitexture"]
    assert [made["glb"] for made in told["repaints"]] == told["steps"][1:]
    assert told["repaints"][0]["picture"].endswith("/retouch/projected.png")         and told["repaints"][0]["layer"].endswith("/retouch/mask.png") and told["repaints"][0]["fade"] == 1.0
    # An Omni-Texture made anew starts the steps afresh: the folders of the old ones go, but for the newest two.
    _give_omnitexture(store, project, pid, number=7, steps=[], repaints=[], views=[])
    assert sorted(p.name for p in folder.iterdir() if p.is_dir()) == ["ot_006", "ot_007"]


def test_the_page_takes_a_picture_off_and_ctrl_z_and_ctrl_y_step_over_it(api: Any,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """POST .../omnitexture/remove: the model shown without that picture becomes the prop's next step (here its
    only repaint, so a copy of the result, which holds the views, with the model shown's other maps), and the bake
    made from the model it showed is out of date; Ctrl+Z (POST .../step) shows the model with it again, Ctrl+Y the
    one without. Refused while the page shows another model, for a picture not on the model shown, and while
    another change of the prop's Omni-Texture is being made."""
    monkeypatch.setattr(omnitexture, "Worker", FakeWorker)
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    hub = app.state.hub
    store = hub.store
    pid = _meshed(client, app, "Barrel")
    front = "omnitexture/ot_001/views/0-front"
    first = _give_omnitexture(store, "Demo", pid, views=[f"{front}/answer.png"])
    prop_dir = store.prop_dir("Demo", pid)
    second = "omnitexture/ot_002/omnitexture.glb"
    (prop_dir / second).parent.mkdir()
    (prop_dir / second).write_bytes(b"glTF repainted")
    _kept_repaint(prop_dir, second, 1)
    record = repaint_record(second, under=first)
    store.apply_stage_patch("Demo", pid, "omnitexture", {"glb": second, "steps": [first, second], "repaints": [record]})
    store.apply_stage_patch("Demo", pid, "projection", {"glb": "projection/bake.glb", "stale": False})
    url = f"/api/projects/Demo/props/{pid}/omnitexture"
    shown_before = client.post(f"{url}/remove", json={"glb": first, "repaint": second})
    assert shown_before.status_code == 409 and "changed meanwhile" in shown_before.text
    assert client.post(f"{url}/remove", json={"glb": second, "repaint": first}).status_code == 409
    hub.fading.add(("Demo", pid))
    try:
        busy = client.post(f"{url}/remove", json={"glb": second, "repaint": second})
        assert busy.status_code == 409 and "being changed" in busy.text
    finally:
        hub.fading.discard(("Demo", pid))
    taken = client.post(f"{url}/remove", json={"glb": second, "repaint": second})
    assert taken.status_code == 200 and not hub.fading
    prop = taken.json()["prop"]
    block, third = prop["omnitexture"], "omnitexture/ot_003/omnitexture.glb"
    assert block["glb"] == third and block["steps"] == [first, second, third] and block["repaints"] == [record]
    assert block["bases"] == [{"glb": third, "views": [{"folder": front, "picture": f"{front}/answer.png",
                                                         "layer": None}]}]
    assert (prop_dir / third).read_bytes() == (prop_dir / first).read_bytes() and prop["projection"]["stale"] is True
    back = client.post(f"{url}/step", json={"glb": second}).json()["omnitexture"]
    assert back["glb"] == second and omnitexture.parts_of(back, second) == (first, [record])
    assert client.post(f"{url}/step", json={"glb": third}).json()["omnitexture"]["glb"] == third


def test_older_repaints_went_onto_the_step_before_and_what_the_steps_hold_is_kept(tmp_path: Path) -> None:
    """Repaints recorded before "under" was went onto the step before theirs (one made after another); a result
    composed again is read as written. Without records every step after the first is a repaint (from before they
    were recorded), unless a result was composed again. When older folders are tidied away, those the steps'
    models are made of stay: the repaints', what they went onto, the results composed again and their views'
    pictures."""
    root = tmp_path / "projects"
    steps = [f"omnitexture/ot_{n:03d}/omnitexture.glb" for n in (1, 2, 3)]
    composed = {"glb": "omnitexture/ot_004/omnitexture.glb", "views": [
        {"folder": "omnitexture/ot_001/views/1-back", "picture": "omnitexture/ot_005/views/1-back/projected.png",
         "layer": 7}, {"nope": True}]}
    blocks = {
        "p_000001": {"glb": steps[2], "steps": steps, "repaints": [
            {"glb": steps[1], "picture": "a.png"}, {"glb": steps[2], "picture": "b.png", "under": None},
            {"glb": "omnitexture/ot_009/omnitexture.glb", "picture": "c.png"}], "bases": [composed, "x"]},
        "p_000002": {"glb": steps[1], "steps": steps[:2]},
        "p_000003": {"glb": composed["glb"], "steps": [steps[0], composed["glb"]], "bases": [composed]},
    }
    (root / "P").mkdir(parents=True)
    (root / "P" / "project.json").write_text(json.dumps({"name": "P", "props": [
        {"id": pid, "name": pid, "omnitexture": block} for pid, block in blocks.items()]}), encoding="utf-8")
    store = ProjectStore(root)
    one, two, three = (store.get_prop("P", pid)["omnitexture"] for pid in blocks)
    assert [(r["glb"], r["under"]) for r in one["repaints"]] == [
        (steps[1], steps[0]), (steps[2], None), ("omnitexture/ot_009/omnitexture.glb", None)]
    assert one["bases"] == [{**composed, "views": [{**composed["views"][0], "layer": None}]}]
    assert [(r["glb"], r["under"]) for r in two["repaints"]] == [(steps[1], steps[0])]
    assert three["repaints"] == [] and three["bases"] == one["bases"]
    prop_dir = store.prop_dir("P", "p_000001")
    for n in range(1, 10):
        (prop_dir / "omnitexture" / f"ot_{n:03d}").mkdir(parents=True)
    block = {"glb": "omnitexture/ot_006/omnitexture.glb", "steps": [steps[0], "omnitexture/ot_006/omnitexture.glb"],
             "views": ["omnitexture/ot_001/views/1-back/answer.png"], "bases": [composed],
             "repaints": [repaint_record("omnitexture/ot_006/omnitexture.glb", under=composed["glb"])]}
    store._tidy_omnitextures("P", "p_000001", block)
    assert sorted(p.name for p in (prop_dir / "omnitexture").iterdir()) == [
        "ot_001", "ot_004", "ot_005", "ot_006", "ot_008", "ot_009"]


def _st_prop(root: Path, name: str) -> Path:
    prop_dir = root / name
    (prop_dir / "mesh").mkdir(parents=True)
    (prop_dir / "mesh" / "mesh.glb").write_bytes(b"glTF of " + name.encode())
    return prop_dir


def _st_ctx(prop_dir: Path, **fields: Any) -> StageContext:
    return StageContext(project="P", prop_id=prop_dir.name, prop_dir=prop_dir, base_url="http://qwen",
                        client=None, settings={}, report=lambda f, m: None, cancelled=lambda: False,  # type: ignore[arg-type]
                        stage="omnitexture", **fields)


PROP = {"mesh": {"glb": "mesh/mesh.glb"}}


def test_the_next_prop_is_read_while_the_last_view_is_painted_and_draws_while_this_one_finishes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """At the last view of a prop a second worker reads the job's next prop's 3D model (ctx.upcoming) while
    Qwen-Image paints; once the last albedo is in the prop lets go of Qwen-Image (ctx.release) before its last
    projection and its GLB, and the next prop's run takes the waiting worker: no second start, no second load."""
    events: list[tuple[Any, ...]] = []
    made = _fakes(monkeypatch, events)
    a, b = _st_prop(tmp_path, "a"), _st_prop(tmp_path, "b")

    async def main() -> tuple[dict[str, Any], dict[str, Any]]:
        b_turn = asyncio.Event()

        def release(words: str) -> None:
            events.append(("release", words))
            b_turn.set()

        async def upcoming() -> tuple[dict[str, Any], Path]:
            return PROP, b

        first = asyncio.create_task(omnitexture.run(_st_ctx(a, release=release, upcoming=upcoming), PROP, {}))
        await b_turn.wait()
        second = await omnitexture.run(_st_ctx(b), PROP, {})
        return await first, second

    patch_a, patch_b = asyncio.run(main())
    assert len(made) == 2, "one worker per prop, the second started by the first prop"
    spare = [e for e in events if e[:2] == ("worker", 1)]
    assert [e[2:] for e in spare] == [("load", None), ("view", 0), ("mask", 0), ("view", 1), ("mask", 1),
                                      ("project", 0), ("project", 1), ("finish", None)]
    assert made[1].work == b / "omnitexture" / "ot_001.tmp" / "views"
    assert made[1].calls[0]["depth"] is True, "its depth maps too are made while the last view is painted"
    painted = max(i for i, e in enumerate(events) if e == ("generated", "a"))
    assert events.index(("worker", 1, "load", None)) < painted, "read while the last view is painted"
    last_albedo = max(i for i, e in enumerate(events) if e == ("albedo", "a"))
    assert last_albedo < events.index(("release", omnitexture.FINISHING)) < events.index(("worker", 0, "project", 1))
    for prop_dir, patch in ((a, patch_a), (b, patch_b)):
        assert (prop_dir / patch["glb"]).is_file() and patch["glb"] == "omnitexture/ot_001/omnitexture.glb"
    assert omnitexture._spare is None


def test_the_card_never_waits_for_the_worker_within_a_prop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first picture is drawn while the worker still makes its plan (the mask waits for it, what Qwen-Image
    is given does not), and a picture goes onto the model while the next one is drawn. The worker's commands keep
    their order all the same: a picture's mask before it goes on, the pictures on in turn, then the finish."""
    import threading

    from spellcast.adapters import qwen

    events: list[tuple[Any, ...]] = []
    made = _fakes(monkeypatch, events)
    plain = FakeSheetWorker.call
    generate = qwen.generate
    drawing = threading.Event()

    class Slow(FakeSheetWorker):
        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            events.append(("worker", request["cmd"], request.get("index")))
            if request["cmd"] == "mask" and request["index"] == 0:
                assert drawing.wait(10), "the first picture is drawn before its mask is there"
            if request["cmd"] == "paint":
                time.sleep(0.3)                     # (a picture takes its time to go on)
            answer = plain(self, request)
            events.append(("answered", request["cmd"], request.get("index")))
            return answer

    async def watched(ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        drawing.set()
        return await generate(ctx, body)

    monkeypatch.setattr(qwen, "generate", watched)
    worker = Slow([[0, 2], [1, 3]], side=1024)
    monkeypatch.setattr(omnitexture, "Worker", lambda: worker)
    a = _st_prop(tmp_path, "a")
    patch = asyncio.run(omnitexture.run(_st_ctx(a), PROP, {"views": 4}))
    assert (a / patch["glb"]).is_file() and len(patch["views"]) == 4 and not made
    first, second = (i for i, e in enumerate(events) if e == ("generate", "a"))
    assert first < events.index(("answered", "mask", 0)), "drawn while the plan is made"
    assert second < events.index(("answered", "paint", 0)), "the second is drawn while the first goes on"
    asked = [e[1:] for e in events if e[0] == "worker"]
    assert asked == [("load", None), ("sheet", 0), ("mask", 0), ("sheet", 1), ("mask", 1), ("paint", 0), ("paint", 1),
                     ("finish", None)]
    for sheet in patch["sheets"]:
        assert (a / sheet["folder"] / "2-mask.png").is_file(), "each picture's mask is kept with its inputs"
    assert not list((a / "omnitexture" / "ot_001" / "views").glob("*.png"))


def test_a_view_alone_that_paints_next_to_nothing_is_not_drawn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A view alone in its picture whose mask says it paints under MIN_PAINT of the model (a better camera takes
    nearly all it sees) is skipped: Qwen-Image is not asked, nothing of it is kept."""
    asked: list[dict[str, Any]] = []
    worker = FakeWorker()
    worker.paints[1] = omnitexture.MIN_PAINT / 2
    patch, _, _ = _paint(tmp_path, monkeypatch, FakeAlbedo(), asked=asked, worker=worker)
    assert len(asked) == 1 and patch["views"] == ["omnitexture/ot_001/views/0-front/answer.png"]
    assert [call["cmd"] for call in worker.calls] == ["load", "view", "mask", "view", "mask", "project", "finish"]
    assert [p.name for p in (tmp_path / "prop" / "omnitexture" / "ot_001" / "views").iterdir()] == ["0-front"]


def test_a_picture_that_cannot_go_onto_the_model_fails_the_prop_and_leaves_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker fails while a picture goes on, behind the next one's drawing: the prop fails with the worker's
    words, the commands asked after it are not run, and nothing half done is left."""
    class Failing(FakeWorker):
        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if request["cmd"] == "project":
                self.calls.append(request)
                raise StageError("The computer ran out of memory while painting the texture.")
            return super().call(request)

    worker = Failing()
    with pytest.raises(StageError, match="ran out of memory"):
        _paint(tmp_path, monkeypatch, FakeAlbedo(), worker=worker)
    cmds = [call["cmd"] for call in worker.calls]
    assert cmds.count("project") == 1 and "finish" not in cmds
    assert not list((tmp_path / "prop" / "omnitexture").glob("ot_*")), "nothing half done is left"


def test_a_picture_that_cannot_go_onto_the_model_stops_the_one_drawn_behind_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first picture cannot go onto the model while the second is drawn: Qwen-Image is stopped as by a cancel,
    the prop fails with the worker's words (not "Cancelled."), its lighting pass is not run and the card is not
    handed to the next prop."""
    from spellcast.adapters import qwen

    events: list[tuple[Any, ...]] = []
    _fakes(monkeypatch, events)
    plain = FakeSheetWorker.call

    class Failing(FakeSheetWorker):
        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if request["cmd"] == "paint" and request["index"] == 0:
                self.calls.append(request)
                raise StageError("The computer ran out of memory while painting the texture.")
            return plain(self, request)

    async def generate(ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        events.append(("generate", ctx.prop_id))
        if len([e for e in events if e[0] == "generate"]) > 1:      # the second: drawn until told to stop
            for _ in range(500):
                if ctx.cancelled():
                    events.append(("stopped drawing", ctx.prop_id))
                    raise StageError("Cancelled.")
                await asyncio.sleep(0.01)
        drawn = Path(body["out_dir"]) / "0001.png"
        drawn.write_bytes(PNG)
        return {"images": [str(drawn)]}

    monkeypatch.setattr(qwen, "generate", generate)
    worker = Failing([[0, 2], [1, 3]], side=1024)
    monkeypatch.setattr(omnitexture, "Worker", lambda: worker)
    a = _st_prop(tmp_path, "a")
    released: list[str] = []
    with pytest.raises(StageError, match="ran out of memory"):
        asyncio.run(omnitexture.run(_st_ctx(a, release=released.append), PROP, {"views": 4}))
    assert ("stopped drawing", "a") in events and [e for e in events if e[0] == "albedo"] == [("albedo", "a")]
    assert not released and "finish" not in [call["cmd"] for call in worker.calls]
    assert not list((a / "omnitexture").glob("ot_*")), "nothing half done is left"


def test_a_prop_painted_in_one_picture_starts_the_next_props_worker_once_its_own_plan_is_made(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two workers planning at once are both at their peak of memory: with a prop's only picture drawn before its
    plan is made, the next prop's worker starts once the plan is (the mask's answer), behind the drawing."""
    import threading

    events: list[tuple[Any, ...]] = []
    made = _fakes(monkeypatch, events)
    planned = threading.Event()
    plain = FakeSheetWorker.call

    class Planning(FakeSheetWorker):
        def call(self, request: dict[str, Any]) -> dict[str, Any]:
            if request["cmd"] == "mask":
                assert planned.wait(10)
                events.append(("planned",))
            return plain(self, request)

    first = Planning([[0, 1]], side=1024)
    workers = iter([first])
    monkeypatch.setattr(omnitexture, "Worker", lambda: next(workers, None) or made.append(FakeWorker()) or made[-1])
    a, b = _st_prop(tmp_path, "a"), _st_prop(tmp_path, "b")

    async def upcoming() -> tuple[dict[str, Any], Path]:
        return PROP, b

    async def main() -> None:
        job = asyncio.create_task(omnitexture.run(_st_ctx(a, upcoming=upcoming), PROP, {"views": 2}))
        await asyncio.sleep(0.3)
        assert ("generate", "a") in events and not made, "drawn at once; no second worker while the first plans"
        planned.set()
        await job
        assert len(made) == 1 and omnitexture._spare is not None, "started once the plan was made"
        omnitexture._stop_spare(omnitexture._take_spare())

    asyncio.run(main())


def test_a_spare_nobody_takes_is_stopped_after_its_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker started for a job's next prop waits SPARE_SECONDS from the moment the prop before it lets go of
    Qwen-Image; a prop that never comes (the job failed, was cancelled) does not leave it running."""
    events: list[tuple[Any, ...]] = []
    made = _fakes(monkeypatch, events)
    monkeypatch.setattr(omnitexture, "SPARE_SECONDS", 0.2)
    a, b = _st_prop(tmp_path, "a"), _st_prop(tmp_path, "b")

    async def upcoming() -> tuple[dict[str, Any], Path]:
        return PROP, b

    async def main() -> None:
        await omnitexture.run(_st_ctx(a, upcoming=upcoming), PROP, {})
        assert len(made) == 2, "a worker was started for the next prop"
        await asyncio.sleep(0.6)
        assert omnitexture._spare is None and ("stopped", 1) in events

    asyncio.run(main())


def test_no_worker_waits_for_a_prop_that_does_not_take_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The next prop's worker starts only with the RAM free for two (SPARE_MIN_RAM_MB); one made for a 3D model that
    changed before its turn (or for another prop) is stopped and the prop reads its model itself."""
    events: list[tuple[Any, ...]] = []
    made = _fakes(monkeypatch, events, free_mb=omnitexture.SPARE_MIN_RAM_MB - 1)
    a, b = _st_prop(tmp_path, "a"), _st_prop(tmp_path, "b")

    async def upcoming() -> tuple[dict[str, Any], Path]:
        return PROP, b

    asyncio.run(omnitexture.run(_st_ctx(a, upcoming=upcoming), PROP, {}))
    assert len(made) == 1 and omnitexture._spare is None, "short of RAM: nothing started early"

    monkeypatch.setattr(omnitexture, "free_ram_mb", lambda: 64_000)

    async def main() -> None:
        await omnitexture.run(_st_ctx(a, upcoming=upcoming), PROP, {})
        assert len(made) == 3 and omnitexture._spare is not None
        (b / "mesh" / "mesh.glb").write_bytes(b"glTF of b, made again")       # its turn finds another model
        await omnitexture.run(_st_ctx(b), PROP, {})
        await asyncio.sleep(0.1)                                              # the spare's stop, in a thread

    asyncio.run(main())
    assert len(made) == 4 and ("stopped", 2) in events
    assert [e[2] for e in events if e[:2] == ("worker", 3)][0] == "load", "its own worker, its own load"
    assert omnitexture._spare is None


def _glb_holding(picture: bytes) -> bytes:
    """A GLB whose one picture starts with `picture` (as much of the file as texture_side reads)."""
    text = json.dumps({"images": [{"bufferView": 1}],
                       "bufferViews": [{"buffer": 0, "byteLength": 8}, {"buffer": 0, "byteOffset": 8, "byteLength": 64}]})
    text += " " * (-len(text) % 4)
    binary = b"\0" * 8 + picture.ljust(64, b"\0")
    return (b"glTF" + (2).to_bytes(4, "little") + (28 + len(text) + len(binary)).to_bytes(4, "little")
            + len(text).to_bytes(4, "little") + b"JSON" + text.encode() + len(binary).to_bytes(4, "little") + b"BIN\0"
            + binary)


def test_a_worker_for_a_larger_texture_needs_more_ram_free(tmp_path: Path) -> None:
    """What a worker holds grows with the texture's texels, so the RAM that must be free to start one ahead follows
    the size of the model's texture, read from the file's headers: PNG, and WebP with loss, without, with alpha."""
    riff = lambda kind, rest: b"RIFF" + (1000).to_bytes(4, "little") + b"WEBP" + kind + (100).to_bytes(4, "little") + rest      # noqa: E731
    pictures = {
        "png": b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + (4096).to_bytes(4, "big") + (4096).to_bytes(4, "big"),
        "lossy": riff(b"VP8 ", b"\0\0\0\x9d\x01\x2a" + (4096).to_bytes(2, "little") + (4096).to_bytes(2, "little")),
        "lossless": riff(b"VP8L", b"\x2f" + ((4096 - 1) | (4096 - 1) << 14).to_bytes(4, "little")),
        "alpha": riff(b"VP8X", b"\x10\0\0\0" + (4096 - 1).to_bytes(3, "little") + (4096 - 1).to_bytes(3, "little")),
    }
    for name, picture in pictures.items():
        glb = tmp_path / f"{name}.glb"
        glb.write_bytes(_glb_holding(picture))
        assert omnitexture.texture_side(glb) == 4096, name
        assert omnitexture.ram_needed(2560, 700, glb) == 2560 + 3 * 700, name
    small = tmp_path / "small.glb"
    small.write_bytes(_glb_holding(pictures["png"].replace((4096).to_bytes(4, "big"), (1024).to_bytes(4, "big"))))
    assert omnitexture.texture_side(small) == 1024 and omnitexture.ram_needed(2560, 700, small) == 2560
    for other in (b"glTF of b, made again", b"", _glb_holding(b"\xff\xd8\xff\xe0 a JPEG")):       # no size to read
        small.write_bytes(other)
        assert omnitexture.texture_side(small) is None and omnitexture.ram_needed(2560, 700, small) == 2560
    assert omnitexture.texture_side(tmp_path / "missing.glb") is None


def test_omnitexture_props_take_turns_on_qwen_in_groups_of_their_image_model(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """An Omni-Texture job draws each prop with its own Images model; the launcher holds one model and switches at
    every change, so the props go in groups, the one it holds first (the model of its last picture while it runs; a
    new one holds the Turbo), the artist's order inside a group: the model is switched once at most."""
    import httpx

    from spellcast.adapters import qwen
    from spellcast.adapters.qwen import QwenAdapter

    def prop(pid: str, model: str | None) -> dict[str, Any]:
        return {"id": pid, "images": {"settings": {"qwen_model": model} if model else {}}}

    monkeypatch.setattr(qwen, "_holding", "turbo")
    adapter = QwenAdapter(quality="Q4_K_M", text_encoder="UD-Q4_K_XL")
    order = adapter.prop_order
    props = [prop("a", "turbo"), prop("b", "full"), prop("c", None), prop("d", "full"), prop("e", "flux3")]
    assert order("omnitexture", props) == ["a", "c", "e", "b", "d"]      # FLUX.3 props paint with the Turbo
    assert order("images", props) == ["a", "b", "c", "d", "e"]
    full_first = [prop("a", "full"), prop("b", "turbo"), prop("c", None)]
    assert order("omnitexture", full_first) == ["b", "c", "a"], "the Turbo, which a new launcher holds, first"

    async def draw(model: str) -> None:        # a picture request answered: the launcher holds its model now
        answer = httpx.MockTransport(lambda request: httpx.Response(200, json={"images": [], "seeds": []}))
        async with httpx.AsyncClient(transport=answer) as client:
            ctx = StageContext(project="P", prop_id="a", prop_dir=tmp_path, base_url="http://qwen", client=client,
                               settings={}, report=lambda f, m: None, cancelled=lambda: False)
            await qwen.generate(ctx, {"model": model, "batch_count": 1})

    asyncio.run(draw("full"))
    assert order("omnitexture", full_first) == ["a", "b", "c"]
    assert order("omnitexture", props) == ["b", "d", "a", "c", "e"]
    assert order("omnitexture", full_first, running=False) == ["b", "c", "a"], "stopped: a new one starts"
    monkeypatch.setattr(paths, "QWEN_SDCPP", tmp_path / "no engine")
    with pytest.raises(StageError):
        adapter.launch_spec(7777, {})
    assert qwen._holding == "turbo" and order("omnitexture", full_first) == ["b", "c", "a"], "started afresh"


def test_arriving_at_omnitexture_through_the_call_to_action_loads_qwen_once(api: Any, paint: FakePaint) -> None:
    """A 3D job done leaves Pixal3D on the card and starts nothing. The artist goes on to Omni-Texture through the
    call to action: the page's early start for the stage, which may displace an idle tool, starts Qwen-Image and
    takes the card from Pixal3D. Whatever the page asks while it loads - the early start again, a start
    (.../start), the first Omni-Texture job - joins that one load: Qwen-Image is launched once and its
    "Starting… (N s)" keeps counting from the arrival's start."""
    from test_retopo_hub import starts

    app, client, _ = api
    procman = app.state.hub.procman
    procman.get("pixal3d").adapter.gpu_at_start = False      # as Pixal3D's own: it takes the card at its first job
    qwen = procman.get(paths.QWEN)
    qwen.adapter.args = ["--delay", "4"]                     # a load that lasts while the artist arrives
    client.post("/api/projects", json={"name": "Demo"})
    barrel = _meshed(client, app, "Barrel")
    chest = client.post("/api/projects/Demo/props", json={"name": "Chest"}).json()["id"]
    assert _job(client, {"stage": "mesh", "project": "Demo", "prop_ids": [chest]})["status"] == "done"
    tools = client.get("/api/status").json()["tools"]
    assert tools[paths.QWEN]["state"] == "stopped" and tools["pixal3d"]["holds_gpu"]

    wish = {"stage": "omnitexture", "displace": True}
    assert client.post(f"/api/tools/{paths.QWEN}/warm", json=wish).json()["warmed"] is True
    loading = _poll(client, "/api/status", lambda s: s["tools"][paths.QWEN]["port"] is not None, {True})["tools"]
    assert loading[paths.QWEN]["state"] == "starting" and loading["pixal3d"]["state"] == "stopped"
    assert loading[paths.QWEN]["starting_seconds"] >= 0 and loading["pixal3d"]["starting_seconds"] is None
    pid, started, start = qwen.proc.pid, qwen.started_at, qwen.start_task
    again = client.post(f"/api/tools/{paths.QWEN}/warm", json=wish).json()
    assert again["warmed"] is False and again["state"] == "starting"
    assert client.post(f"/api/tools/{paths.QWEN}/start").json()["state"] == "starting"
    seen: list[int] = []
    paint.during = lambda ctx: seen.append(qwen.proc.pid)
    queued = client.post("/api/jobs", json={"stage": "omnitexture", "project": "Demo", "prop_ids": [barrel]}).json()
    assert client.get("/api/status").json()["tools"][paths.QWEN]["state"] == "starting", "asked while it loads"
    assert qwen.start_task is start

    job = _poll(client, f"/api/jobs/{queued['id']}", lambda j: j["status"], FINISHED)
    assert job["status"] == "done", job
    assert seen == [pid] and starts(procman, paths.QWEN) == 1 and qwen.started_at == started


def test_a_prop_that_lets_go_of_qwen_finishes_behind_the_next_one(api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """jobs._run_props with StageContext.release: the next prop goes to Qwen-Image at once while the one before
    writes its GLB, which the page shows with its words; each prop is told the one after it (StageContext.upcoming)
    and both end done."""
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    a, b = _meshed(client, app, "Barrel"), _meshed(client, app, "Crate")
    seen: list[tuple[Any, ...]] = []

    async def fake(ctx: StageContext, prop: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        nxt = await ctx.upcoming() if ctx.upcoming is not None else None
        seen.append(("start", ctx.prop_id, nxt[1].name if nxt else None))
        ctx.report(0.95, "Painting the bottom onto the model (8 of 8)…")
        assert ctx.release is not None
        ctx.release(omnitexture.FINISHING)
        if ctx.prop_id == a:
            for _ in range(500):            # until the next prop has begun
                if ("start", b, None) in seen:
                    break
                await asyncio.sleep(0.01)
            seen.append(("states", app.state.hub.jobs.list()[0]["props"]))
        out = ctx.prop_dir / "omnitexture" / "ot_001"
        out.mkdir(parents=True, exist_ok=True)
        (out / "omnitexture.glb").write_bytes(b"glTF")
        return {"glb": ctx.rel(out / "omnitexture.glb"), "source_mesh": prop["mesh"]["glb"], "views": [],
                "stats": {}}

    monkeypatch.setattr(omnitexture, "run", fake)
    job = _job(client, {"stage": "omnitexture", "project": "Demo", "prop_ids": [a, b]})
    assert job["status"] == "done", job
    assert seen[:2] == [("start", a, b), ("start", b, None)]
    states = seen[2][1]
    assert states[a] == {"state": "working", "fraction": 0.95, "message": omnitexture.FINISHING}
    assert states[b]["state"] == "working"
    assert job["props"] == {p: {"state": "done", "fraction": 1.0, "message": ""} for p in (a, b)}


def test_a_job_of_two_props_reads_the_second_model_early_and_paints_it_behind_the_first(
        api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """omnitexture.run itself through the job runner (its worker and Qwen-Image's calls played by fakes): the
    second prop's worker is the one the first prop started at its last view, its first picture is asked for before
    the first prop's GLB is written, and both props end done with their own Omni-Texture."""
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    a, b = _meshed(client, app, "Barrel"), _meshed(client, app, "Crate")
    events: list[tuple[Any, ...]] = []
    made = _fakes(monkeypatch, events)
    job = _job(client, {"stage": "omnitexture", "project": "Demo", "prop_ids": [a, b]})
    assert job["status"] == "done" and job["errors"] == {}, job
    assert len(made) == 2
    assert [e[2] for e in events if e[:2] == ("worker", 1)][:2] == ["load", "view"]
    assert events.index(("worker", 1, "load", None)) < max(i for i, e in enumerate(events) if e == ("generated", a))
    assert events.index(("generate", b)) < events.index(("finished", 0)), "the GLB is written behind"
    for pid in (a, b):
        prop = next(p for p in client.get("/api/projects/Demo").json()["props"] if p["id"] == pid)
        assert prop["omnitexture"]["glb"] == "omnitexture/ot_001/omnitexture.glb", pid
    assert omnitexture._spare is None


def test_the_next_prop_takes_its_worker_however_long_the_last_view_takes(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """The next prop's worker waits SPARE_SECONDS from the moment this prop lets go of Qwen-Image, not from its own
    start: a last view slower than that (an old card, the full model) still hands it over."""
    from spellcast.adapters import qwen

    events: list[tuple[Any, ...]] = []
    made = _fakes(monkeypatch, events)
    monkeypatch.setattr(omnitexture, "SPARE_SECONDS", 0.2)
    plain = qwen.generate
    asked: list[str] = []

    async def slow(ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        asked.append(ctx.prop_id)
        if asked.count("a") == 2 and ctx.prop_id == "a":       # its last view
            await asyncio.sleep(0.6)
        return await plain(ctx, body)

    monkeypatch.setattr(qwen, "generate", slow)
    a, b = _st_prop(tmp_path, "a"), _st_prop(tmp_path, "b")

    async def main() -> None:
        b_turn = asyncio.Event()

        async def upcoming() -> tuple[dict[str, Any], Path]:
            return PROP, b

        first = asyncio.create_task(omnitexture.run(_st_ctx(a, release=lambda words: b_turn.set(),
                                                             upcoming=upcoming), PROP, {}))
        await b_turn.wait()
        await omnitexture.run(_st_ctx(b), PROP, {})
        await first
        await asyncio.sleep(0.4)                # past SPARE_SECONDS: no timer is left to fire

    asyncio.run(main())
    assert len(made) == 2 and ("stopped", 1) in events
    assert [e[2] for e in events if e[:2] == ("worker", 1)][:2] == ["load", "view"], "the spare, taken"
    assert events.count(("stopped", 1)) == 1, "stopped by its own run, once"
    assert omnitexture._spare is None


def test_a_cancel_during_the_last_albedo_saves_the_prop_and_stops_the_next_ones_worker(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancel after the last picture: the prop is made in full and saved (completed), the job ends there, so the
    worker started for its next prop is stopped at once rather than after SPARE_SECONDS."""
    import dataclasses

    from spellcast.adapters import qwen

    events: list[tuple[Any, ...]] = []
    made = _fakes(monkeypatch, events)
    plain = qwen.albedo
    cancelled: list[bool] = []

    async def albedo(ctx: StageContext, picture: Path, out: Path, model: str) -> Path:
        if len([e for e in events if e == ("albedo", "a")]) == 1:      # the second (last) one
            cancelled.append(True)
        return await plain(ctx, picture, out, model)

    monkeypatch.setattr(qwen, "albedo", albedo)
    a, b = _st_prop(tmp_path, "a"), _st_prop(tmp_path, "b")

    async def upcoming() -> tuple[dict[str, Any], Path]:
        return PROP, b

    ctx = dataclasses.replace(_st_ctx(a, upcoming=upcoming), cancelled=lambda: bool(cancelled))

    async def main() -> dict[str, Any]:
        patch = await omnitexture.run(ctx, PROP, {})
        await asyncio.sleep(0.1)                # the spare's stop, in a thread
        return patch

    patch = asyncio.run(main())
    assert ctx.completed is True and (a / patch["glb"]).is_file()
    assert len(made) == 2 and ("stopped", 1) in events and omnitexture._spare is None

    # A cancel just as the last view's turn has begun (the run asked at each of the two turns): no spare is
    # started at all.
    events.clear()
    turns = iter((False, False))
    late = dataclasses.replace(_st_ctx(a, upcoming=upcoming), cancelled=lambda: next(turns, True))
    asyncio.run(omnitexture.run(late, PROP, {}))
    assert late.completed is True and len(made) == 3 and omnitexture._spare is None


def test_the_next_prop_starts_without_the_last_ones_preview(api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The job's one preview picture is the prop's on the card: it goes when that prop lets go of Qwen-Image, so the
    next prop's viewport starts without it, and a prop finishing behind never shows a picture over the next one's."""
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    a, b = _meshed(client, app, "Barrel"), _meshed(client, app, "Crate")
    seen: list[tuple[str, Any]] = []

    def shown() -> Any:
        return app.state.hub.jobs.list()[0]["progress"].get("preview")

    async def fake(ctx: StageContext, prop: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        assert ctx.preview is not None and ctx.release is not None
        if ctx.prop_id == a:
            ctx.preview(PNG, 7)
            seen.append(("a drew", shown()))
            ctx.release(omnitexture.FINISHING)
            for _ in range(500):            # until the next prop shows a picture of its own
                if any(what == "b drew" for what, _ in seen):
                    break
                await asyncio.sleep(0.01)
            ctx.preview(b"a late picture of a", 8)
            seen.append(("a behind", shown()))
        else:
            seen.append(("b starts", shown()))
            ctx.preview(PNG, 1)
            seen.append(("b drew", shown()))
            for _ in range(500):            # until the one behind has tried
                if any(what == "a behind" for what, _ in seen):
                    break
                await asyncio.sleep(0.01)
        out = ctx.prop_dir / "omnitexture" / "ot_001"
        out.mkdir(parents=True, exist_ok=True)
        (out / "omnitexture.glb").write_bytes(b"glTF")
        return {"glb": ctx.rel(out / "omnitexture.glb"), "source_mesh": prop["mesh"]["glb"], "views": [],
                "stats": {}}

    monkeypatch.setattr(omnitexture, "run", fake)
    job = _job(client, {"stage": "omnitexture", "project": "Demo", "prop_ids": [a, b]})
    assert job["status"] == "done", job
    pictures = dict(seen)
    assert (pictures["a drew"]["step"], pictures["a drew"]["prop"]) == (7, a)
    assert pictures["b starts"] is None, "the prop before's picture went with it"
    assert (pictures["b drew"]["step"], pictures["b drew"]["prop"]) == (1, b)
    assert pictures["a behind"] == pictures["b drew"], "the prop behind shows nothing over the next one"
    assert "preview" not in job["progress"]


def test_a_prop_that_ends_while_the_one_before_finishes_behind_says_how_it_ended() -> None:
    """Job.prop_states with a prop finishing behind: the props after it may end first (a failure at once, a cancel),
    and say so by their own record (Job.ended), not by their place in the order."""
    from spellcast.jobs import Job

    def states(**fields: Any) -> dict[str, str]:
        job = Job(id="j_1", stage="omnitexture", tool=paths.QWEN, project="P", prop_ids=["a", "b", "c"], params={},
                  status="running", behind={"a": (0.95, omnitexture.FINISHING)}, **fields)
        return {prop_id: entry["state"] for prop_id, entry in job.to_dict()["props"].items()}

    assert states(current_prop="b") == {"a": "working", "b": "working", "c": "waiting"}
    assert states(current_prop="c", done=1, ended={"b": "failed"}, errors={"b": "x"}) == {
        "a": "working", "b": "failed", "c": "working"}
    assert states(current_prop="c", done=2, ended={"b": "failed", "c": "failed"}, errors={"b": "x", "c": "y"}) == {
        "a": "working", "b": "failed", "c": "failed"}
    cut = states(current_prop="b", done=1, cut_short=1, ended={"b": "cancelled"}, cancel_requested=True)
    assert (cut["a"], cut["b"]) == ("working", "cancelled")


def test_the_page_sees_a_prop_fail_while_the_one_before_finishes_behind(api: Any,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the job runner: the first prop lets go of Qwen-Image, the second fails at once, the third is drawn,
    all while the first still writes its GLB."""
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    a, b, c = (_meshed(client, app, name) for name in ("Barrel", "Crate", "Lamp"))
    seen: list[tuple[str, Any]] = []

    async def wait_for(what: str) -> None:
        for _ in range(500):
            if any(w == what for w, _ in seen):
                return
            await asyncio.sleep(0.01)

    async def fake(ctx: StageContext, prop: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        if ctx.prop_id == b:
            raise StageError("Its 3D model is missing.")
        if ctx.prop_id == a:
            ctx.release(omnitexture.FINISHING)
            await wait_for("c started")
            seen.append(("states", app.state.hub.jobs.list()[0]["props"]))
        else:
            seen.append(("c started", None))
            await wait_for("states")
        out = ctx.prop_dir / "omnitexture" / "ot_001"
        out.mkdir(parents=True, exist_ok=True)
        (out / "omnitexture.glb").write_bytes(b"glTF")
        return {"glb": ctx.rel(out / "omnitexture.glb"), "source_mesh": prop["mesh"]["glb"], "views": [],
                "stats": {}}

    monkeypatch.setattr(omnitexture, "run", fake)
    job = _job(client, {"stage": "omnitexture", "project": "Demo", "prop_ids": [a, b, c]})
    states = {pid: entry["state"] for pid, entry in dict(seen)["states"].items()}
    assert states == {a: "working", b: "failed", c: "working"}
    assert job["status"] == "error" and {pid: e["state"] for pid, e in job["props"].items()} == {
        a: "done", b: "failed", c: "done"}


# ---- Export all ----------------------------------------------------------------------------------------------------

def test_export_all_saves_a_used_omnitexture_as_the_high_poly(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    store.create_project("Demo")
    ids = {}
    for name in ("Used", "Left out", "Stale"):
        pid = ids[name] = store.add_prop("Demo", name)["id"]
        glb = store.prop_dir("Demo", pid) / "mesh" / "mesh.glb"
        glb.parent.mkdir(parents=True)
        glb.write_bytes(f"glTF of {name}".encode())
        store.apply_stage_patch("Demo", pid, "mesh", {"glb": "mesh/mesh.glb"})
        _give_omnitexture(store, "Demo", pid)
        store.patch_prop("Demo", pid, {"omnitexture": {"settings": {"chosen": name != "Left out"}}})
    store.apply_stage_patch("Demo", ids["Stale"], "mesh", {"glb": "mesh/mesh.glb"})
    converter = FakeConverter()
    exporter = Exporter(store, converter, lambda fmt: None)
    saved = exporter.save_all("Demo")
    folder = tmp_path / "exports" / "Demo"
    assert saved.props == 3 and saved.warnings == []
    assert (folder / "Used" / "H_Used.glb").read_bytes() == b"glTF-omnitexture 1"
    assert (folder / "Left_out" / "H_Left_out.glb").read_bytes() == b"glTF of Left out"
    assert (folder / "Stale" / "H_Stale.glb").read_bytes() == b"glTF of Stale"
    used_dir = store.prop_dir("Demo", ids["Used"])
    assert (used_dir / ST).resolve() in {src.resolve() for src, _formats, _name in converter.calls}
    assert (used_dir / "export_cache" / "omnitexture" / "fbx").is_dir(), "its conversions are cached apart"
    # Projection's buttons with its High view on save the same high poly; the 3D stage's save the 3D model itself.
    high = exporter.save_prop("Demo", ids["Used"], "high", "glb")
    assert high.shown == "H_Used.glb" and (folder / "Used" / "H_Used.glb").read_bytes() == b"glTF-omnitexture 1"
    assert exporter.save_prop("Demo", ids["Left out"], "high", "glb").shown == "H_Left_out.glb"
    assert (folder / "Left_out" / "H_Left_out.glb").read_bytes() == b"glTF of Left out"     # not used: the 3D model
    one = exporter.save_prop("Demo", ids["Used"], "mesh", "glb")
    assert one.shown == "H_Used.glb" and (folder / "Used" / "H_Used.glb").read_bytes() == b"glTF of Used"


def test_the_whole_omnitexture_taken_off_is_a_step_that_is_no_model_and_ctrl_z_brings_it_back(api: Any) -> None:
    """The page's x beside the painted views: nothing is made - the step that follows is TAKEN_OFF, the prop has no
    result (it bakes its 3D model again; a bake made from the result is out of date) and the result's files and
    record stay for the way back. Ctrl+Z and Ctrl+Y step onto the result and off it; a project read again holds
    the same; a tool taken up on the 3D model then begins a result of its own, the steps before gone."""
    app, client, _ = api
    client.post("/api/projects", json={"name": "Demo"})
    store = app.state.hub.store
    pid = _meshed(client, app, "Barrel")
    project, url = "Demo", f"/api/projects/Demo/props/{pid}/omnitexture"
    result = _give_omnitexture(store, project, pid, number=1, steps=[])
    store.apply_stage_patch(project, pid, "projection", {"glb": "projection/bake.glb", "stale": False})
    assert high_poly(store.get_prop(project, pid)) == result
    off = client.post(f"{url}/remove", json={"glb": result, "whole": True})
    assert off.status_code == 200, off.text
    prop = off.json()["prop"]
    assert projects.TAKEN_OFF == "" and prop["omnitexture"]["glb"] == projects.TAKEN_OFF
    assert prop["omnitexture"]["steps"] == [result, projects.TAKEN_OFF] and prop["omnitexture"]["views"]
    assert not omnitexture_used(prop) and high_poly(prop) == "mesh/mesh.glb" and prop["projection"]["stale"] is True
    assert (store.prop_dir(project, pid) / result).is_file(), "nothing of the result goes"
    assert client.post(f"{url}/remove", json={"glb": result, "whole": True}).status_code == 409, "it is off already"
    # Ctrl+Z, Ctrl+Y: each changes what the bake is made from.
    for glb in (result, projects.TAKEN_OFF):
        store.apply_stage_patch(project, pid, "projection", {"glb": "projection/bake.glb", "stale": False})
        stepped = client.post(f"{url}/step", json={"glb": glb})
        assert stepped.status_code == 200 and stepped.json()["omnitexture"]["glb"] == glb
        assert stepped.json()["omnitexture"]["steps"] == [result, projects.TAKEN_OFF]
        assert stepped.json()["projection"]["stale"] is True, glb
    again = ProjectStore(store.root).get_prop(project, pid)["omnitexture"]
    assert (again["glb"], again["steps"], again["repaints"]) == (projects.TAKEN_OFF, [result, projects.TAKEN_OFF], [])
    own = client.post(f"{url}/own")
    assert own.status_code == 200, own.text
    begun = own.json()["prop"]["omnitexture"]
    assert begun["glb"] and (begun["steps"], begun["views"]) == ([], [])
