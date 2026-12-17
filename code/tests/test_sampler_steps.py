"""The samplers' steps, a project's setting for the 3D stage and for 3D-Refine (project.json "steps"; projects.
SAMPLER_STEPS): one count for each model, kept by the project, added by the hub to every 3D job of it (projects.
job_steps), sent to Pixal3D for the model that makes the prop's shape (adapters/pixal3d.py) and noted among the model's
facts - and nothing of it at all for a project that names none, whose jobs are today's to the byte."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from spellcast import paths
from spellcast.adapters import pixal3d
from spellcast.adapters.pixal3d import Pixal3DAdapter
from spellcast.projects import (GEOMETRIES, REFINERS, SAMPLER_STEPS, STEPS_MODELS, ProjectError, ProjectStore,
                                job_steps, steps_settings)
from test_mesh_batch import asked, mesh_of, pixal3d_hub, project, watch
from test_refine_hub import a_prop
from test_web import RULES, _node

if str(paths.LAUNCHERS) not in sys.path:     # the launchers import their siblings as top-level modules
    sys.path.insert(0, str(paths.LAUNCHERS))

NONE = {"mesh": {}, "refine": {}}


def test_a_project_names_no_steps_until_the_artist_sets_them_and_keeps_those_it_is_given(tmp_path: Path) -> None:
    """A new project, and one saved before there was the setting, names none (each model samples with its own count);
    PATCH sets a model's count in a stage, null or its own count gives it back, and what is no count in its model's
    range is refused."""
    store = ProjectStore(tmp_path / "projects")
    store.create_project("P")
    assert store.get_project("P")["steps"] == NONE
    assert store.patch_project("P", {"steps": {"mesh": {"pixal3d": 20}}})["steps"] == \
        {"mesh": {"pixal3d": 20}, "refine": {}}
    assert store.patch_project("P", {"steps": {"refine": {"direct3d": 25, "hi3d": 42}}})["steps"] == \
        {"mesh": {"pixal3d": 20}, "refine": {"direct3d": 25, "hi3d": 42}}
    assert ProjectStore(tmp_path / "projects").get_project("P")["steps"]["refine"]["hi3d"] == 42, "kept on disk"
    assert store.patch_project("P", {"steps": {"refine": {"hi3d": None, "direct3d": SAMPLER_STEPS["direct3d"][0]}}}
                               )["steps"] == {"mesh": {"pixal3d": 20}, "refine": {}}
    for wrong in ({"mesh": {"direct3d": 20}}, {"refine": {"pixal3d": 20}}, {"retopo": {}},
                  {"mesh": {"pixal3d": SAMPLER_STEPS["pixal3d"][2] + 1}}, {"mesh": {"pixal3d": 12.5}},
                  {"mesh": {"pixal3d": True}}, {"mesh": {"hi3d": SAMPLER_STEPS["hi3d"][1] - 1}}, {"mesh": 20}):
        with pytest.raises(ProjectError):
            store.patch_project("P", {"steps": wrong})
    assert store.get_project("P")["steps"] == {"mesh": {"pixal3d": 20}, "refine": {}}
    file = tmp_path / "projects" / "P" / "project.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    del data["steps"]
    file.write_text(json.dumps(data), encoding="utf-8")
    assert store.get_project("P")["steps"] == NONE


def test_the_steps_are_the_models_of_each_stage_within_their_range() -> None:
    assert STEPS_MODELS == {"mesh": GEOMETRIES, "refine": REFINERS}
    for model, (own, least, most) in SAMPLER_STEPS.items():
        assert least < own < most
        assert steps_settings({"mesh": {model: least}, "refine": {model: most}}) == {
            "mesh": {model: least} if model in GEOMETRIES else {}, "refine": {model: most} if model in REFINERS else {}}
    assert steps_settings({"mesh": {"pixal3d": 12, "hi3d": "30"}, "refine": None}) == NONE
    assert steps_settings(None) == steps_settings([]) == NONE
    project_ = {"steps": {"mesh": {"pixal3d": 20}, "refine": {"direct3d": 8}}}
    assert (job_steps(project_, False), job_steps(project_, True), job_steps({}, True)) == \
        ({"pixal3d": 20}, {"direct3d": 8}, {})


def test_a_request_names_the_steps_of_the_model_that_makes_its_shape_and_its_model_notes_them(tmp_path: Path) -> None:
    """The job's "steps" (the project's for its stage, projects.job_steps) give the request the count of the prop's
    geometry - its Shape in 3D, the refiner in 3D-Refine - and nothing where they name none for it."""
    store, pid, folder = a_prop(tmp_path)
    adapter = Pixal3DAdapter()
    prop = store.get_prop("P", pid)
    asked_ = {"pixal3d": 20, "hi3d": 42, "direct3d": 25}
    assert adapter._request(prop, {"steps": asked_}, folder).body["steps"] == 20
    assert adapter._request(prop, {"steps": asked_, "geometry": "hi3d"}, folder).body["steps"] == 42
    assert adapter._request(prop, {"refine": True, "refiner": "direct3d", "steps": asked_}, folder).body["steps"] == 25
    assert adapter._request(prop, {"refine": True, "refiner": "hi3d", "steps": asked_}, folder).body["steps"] == 42
    for params in ({}, {"steps": {}}, {"steps": {"hi3d": 42}}, {"refine": True, "steps": {"hi3d": 42}}):
        assert "steps" not in adapter._request(prop, params, folder).body
    stats = {"seconds": 1.0, "seed": 0, "views": 1, "mode": "single"}
    stepped = adapter._request(prop, {"steps": asked_}, folder)
    assert adapter._result(prop, stepped, stats)["stats"]["steps"] == 20
    assert "steps" not in adapter._result(prop, adapter._request(prop, {}, folder), stats)["stats"]


def test_api_the_steps_a_project_names_reach_pixal3d_with_every_3d_job_and_none_without(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 3D job of a project that names no steps sends what it sent before the setting; once the project names a
    count for the Shape its props have, every prop of the next job is sent it, and its model says so."""
    monkeypatch.setattr(pixal3d, "POLL_INTERVAL", 0.02)
    store, ids = project(tmp_path, b"", b"")
    store.patch_prop("P", ids[1], {"mesh": {"settings": {"geometry": "hi3d"}}})

    async def main() -> None:
        async with pixal3d_hub(tmp_path, store) as (pm, queue, _):
            job = await queue.submit("mesh", "P", ids)
            assert (await watch(queue, job["id"]))[0]["status"] == "done"
            assert all("steps" not in item for item in (await asked(pm))[-1]["items"])
            store.patch_project("P", {"steps": {"mesh": {"pixal3d": 20}, "refine": {"hi3d": 42}}})
            job = await queue.submit("mesh", "P", ids)
            assert (await watch(queue, job["id"]))[0]["status"] == "done"
            sent = {item["id"]: item.get("steps") for item in (await asked(pm))[-1]["items"]}
            assert sent == {ids[0]: 20, ids[1]: None}, "the 3D stage's, for each prop's own Shape"

    asyncio.run(main())
    assert mesh_of(store, ids[0])["stats"]["steps"] == 20 and "steps" not in mesh_of(store, ids[1])["stats"]


def test_the_pages_steps_are_the_hubs() -> None:
    """rules.js STEPS == projects.SAMPLER_STEPS (each model's own count, least and most), and the launcher's own
    counts (pixal3d_batch.SAMPLER_STEPS, its bar's shares) are the same."""
    import pixal3d_batch

    run = _node("--input-type=module", "-e",
                f"import {{ STEPS }} from {json.dumps(RULES.as_uri())}; console.log(JSON.stringify(STEPS));")
    assert run.returncode == 0, run.stderr
    assert {model: (s["default"], s["min"], s["max"]) for model, s in json.loads(run.stdout).items()} == SAMPLER_STEPS
    assert pixal3d_batch.SAMPLER_STEPS == {model: own for model, (own, _, _) in SAMPLER_STEPS.items()}
