"""Saving finished models for the artist: exports/<project name>/<prop>/, one folder per project with a
folder per prop in it.

The page's .glb / .fbx / .obj buttons (3D and Projection stages), Images' Save and Export all write here, then File
Explorer opens on the result (a saved file selected in its prop's folder; Export all: the project's
folder), so the artist drags the files into a game engine by hand. The page never downloads anything.

A prop's folder is the prop's name made safe, spaces as underscores ("Wooden barrel" -> "Wooden_barrel");
props that share a name get _2, _3 in project order (file_stems), so a prop keeps its folder while props
are added after it. Every file of a model starts with the version of the prop it holds, L_ the low poly and
H_ the high poly, so a folder sorted by name keeps each version's files together. The files of a prop, flat
in its folder:

    L_  the bake (Projection)       L_Wooden_barrel.glb, .fbx (maps embedded), .obj + .mtl + L_Wooden_barrel_<map>.png
        or, not baked, the retopo   L_Wooden_barrel_retopo.obj  (a clean mesh without maps)
    H_  the high poly               H_Wooden_barrel.glb, .fbx (maps embedded), .obj + .mtl + H_Wooden_barrel_<map>.png

The high poly is the model the bake reads its colours from (projects.high_poly): the prop's Omni-Texture while that
is used, else its 3D model (refined or not). Export all saves both versions of every prop - the high poly alone
where there is no clean mesh, or its retopology is skipped. The 3D stage's buttons save its 3D model itself as
the high poly; Projection's save the bake as the low poly, or the high poly while its High view is on. A file of
the same name is replaced; nothing else in the folders is touched, so files saved under older names stay.

Every name inside a file follows: an OBJ's mtllib line, an MTL's maps and an FBX's map files name the files beside
them (a GLB names none: its maps are inside it). The bake's OBJ is copied with its MTL rewritten to the flat map
names; its own FBX is saved again under the new name with its map files renamed (spellbake.fbx.renamed). A model's
FBX and OBJ, and a bake's when it was baked without them, are converted from the GLB. Both are the work of
launchers/export_worker.py in the imesh venv (the hub venv has no numpy), each model read once for all of its
formats; what it makes is kept in the prop's export_cache/<stage>/<format>/ and made again only when the file it
was made from or the file name changes.

The same worker saves the artist's painting on a bake into the bake's own files (run_repaint_worker).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths
from .procman import kill_tree, spawn_in_job
from .projects import VIEWPORT_FILE, ProjectError, ProjectStore, safe_name, omnitexture_used, retopo_skipped

log = logging.getLogger(__name__)

# What a prop's save buttons save (save_prop): its 3D model ("mesh"), its high poly ("high": projects.high_poly) or
# its bake ("projection").
EXPORT_STAGES = ("mesh", "high", "projection")
EXPORT_FORMATS = ("glb", "fbx", "obj")
LOW, HIGH = "L_", "H_"              # the start of every file of a prop's low poly and of its high poly
CONVERTED = ("fbx", "obj")          # the formats export_worker.py makes out of a GLB
CONVERT_TIMEOUT = 15 * 60.0         # a million triangles take seconds; this only catches a hung worker
REPAINT_TIMEOUT = 5 * 60.0          # a 4096 px painting takes seconds
CACHE_VERSION = 2                   # raise it when the worker's files change, so the caches are made again
CACHE_FOLDER = "export_cache"       # props/<id>/export_cache/<stage>/<format>/
_SOURCE_FILE = "source.json"        # in a cache folder: the file and name it was made from, and its files
_MTL_MAP_KEYWORDS = frozenset({"map_kd", "map_ka", "map_ks", "map_ns", "map_d", "map_bump", "bump", "norm", "disp",
                               "decal", "refl", "map_pr", "map_pm", "map_ps", "map_ke"})
NO_EXPLORER_ENV = "SPELLCAST_NO_EXPLORER"

# convert(src GLB, {format: cache folder}, file name without extension, the prop's placement or None, {}) ->
# export_worker.py's result. A bake's FBX as src is saved again as one under the name, the map files it names renamed
# as the last argument says ({"maps/basecolor.png": "L_Crate_basecolor.png"}).
Converter = Callable[[Path, dict[str, Path], str, "dict[str, Any] | None", dict[str, str]], dict[str, Any]]
# repaint(bake folder, raw RGBA file, width, height, where to keep the bake's own map first or None, the map:
# projects.PAINTED_MAPS) -> export_worker.py's result: {"files": [...]}.
Repainter = Callable[[Path, Path, int, int, Path | None, str], dict[str, Any]]


# ---- names ----------------------------------------------------------------------------------------

def file_stem(name: str) -> str:
    """A prop's name as its folder's name and in its file names: "Wooden barrel" -> "Wooden_barrel" ('' when
    nothing is left). Never with a dot at an end: Windows drops the last dot of a folder's name, so "Barrel."
    would be the folder of the prop called "Barrel"."""
    return re.sub(r"_+", "_", safe_name(name).replace(" ", "_")).strip("_.")


def file_stems(props: Iterable[dict[str, Any]]) -> dict[str, str]:
    """{prop id: file stem} of the props (not the draft), in project order: the name of the prop's export
    folder and of its files after their L_ or H_. The second prop called "Barrel" is Barrel_2, the third
    Barrel_3 (Windows takes "Barrel" and "barrel" for one name). Each prop's files are in its own folder, so
    no other name can meet them: a prop called "L Barrel" saves L_L_Barrel.glb into the folder L_Barrel."""
    taken: set[str] = set()
    stems: dict[str, str] = {}
    for prop in props:
        if prop.get("draft"):
            continue
        base = file_stem(str(prop.get("name") or "")) or prop["id"]
        stem, number = base, 2
        while stem.casefold() in taken:
            stem, number = f"{base}_{number}", number + 1
        taken.add(stem.casefold())
        stems[prop["id"]] = stem
    return stems


# ---- File Explorer -----------------------------------------------------------------------------------

_explorers: list[subprocess.Popen[bytes]] = []
_explorers_lock = threading.Lock()


def explorer_allowed() -> bool:
    """False when SPELLCAST_NO_EXPLORER=1: tests and automated runs save files but open no windows."""
    return os.environ.get(NO_EXPLORER_ENV) != "1"


def desktop_here() -> bool:
    """Whether windows can be opened: always on Windows; elsewhere only in a desktop session (a server reached
    over SSH has none)."""
    return os.name == "nt" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _file_manager(target: Path, select: bool) -> list[str] | None:
    """Off Windows: the command that opens the desktop's file manager on the folder `target`, or (select) on the
    file `target` selected in its folder - the file managers' D-Bus call where a program for it is installed, else
    the folder alone (xdg-open). None: no desktop, or neither program."""
    if not desktop_here():
        return None
    send = shutil.which("dbus-send")
    if select and send:
        return [send, "--session", "--dest=org.freedesktop.FileManager1", "--type=method_call",
                "/org/freedesktop/FileManager1", "org.freedesktop.FileManager1.ShowItems",
                f"array:string:{target.resolve().as_uri()}", "string:"]
    opener = shutil.which("xdg-open")
    return [opener, str(target.parent if select else target)] if opener else None


def show_in_explorer(target: Path, select: bool) -> bool:
    """Open File Explorer (elsewhere: the desktop's file manager) on the folder `target`, or (select) on the folder
    of the file `target` with it selected. Not waited for. False when it could not be started."""
    explorer = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "explorer.exe"
    # One command line, quoted the way explorer.exe parses it: /select,"<file>" (Windows paths have no ").
    command: str | list[str] | None = f'"{explorer}" /select,"{target}"' if select else f'"{explorer}" "{target}"'
    if os.name != "nt":
        command = _file_manager(target, select)
        if command is None:
            return False
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, close_fds=True)
    except OSError as e:
        log.warning("Could not open File Explorer on %s (%s)", target, e)
        return False
    with _explorers_lock:       # kept until it exits, so it is reaped rather than reported as leaked
        _explorers[:] = [p for p in _explorers if p.poll() is None] + [process]
    return True


# ---- the worker ------------------------------------------------------------------------------------

def run_export_worker(src: Path, outputs: dict[str, Path], name: str,
                      placement: dict[str, Any] | None = None, files: dict[str, str] | None = None) -> dict[str, Any]:
    """Convert `src` into each of `outputs` ({format: folder}) with launchers/export_worker.py in the imesh
    venv -> its result. With `placement` (the prop's, projects.check_placement) the model is moved and turned by it
    in every file, and "glb" may be asked for too. A bake's FBX is saved again as `name`.fbx ({"fbx": folder}
    alone), the map files it names renamed as `files` says. Blocking (run it in a thread). Raises ProjectError with
    the worker's words."""
    first = next(iter(outputs.values()))
    first.parent.mkdir(parents=True, exist_ok=True)
    request: dict[str, Any] = {"cmd": "convert", "src": str(src), "name": name, "files": files or {},
                               "outputs": {fmt: str(folder) for fmt, folder in outputs.items()}}
    if placement is not None:
        request["placement"] = placement
    return _run_worker(request, first.parent / f"request{os.getpid()}.json", f"Saving {name}",
                       "the program that saves FBX and OBJ files", CONVERT_TIMEOUT)


def run_repaint_worker(bake_dir: Path, rgba: Path, width: int, height: int,
                       unpainted: Path | None = None, kind: str = "basecolor") -> dict[str, Any]:
    """Save the painting in the raw RGBA file `rgba` (width x height) of the bake's map `kind` (projects.PAINTED_MAPS)
    into the bake in `bake_dir` with launchers/export_worker.py -> its result. With `unpainted`, the bake's own map
    is kept there first (unless a file is there already). Blocking (run it in a thread). Raises ProjectError."""
    request: dict[str, Any] = {"cmd": "repaint", "dir": str(bake_dir), **_painting(rgba, width, height, kind)}
    if unpainted is not None:
        request["unpainted"] = str(unpainted)
    return _run_paint_worker(request, rgba)


def run_model_repaint_worker(models: list[Path], rgba: Path, width: int, height: int, kind: str) -> dict[str, Any]:
    """Save the painting in the raw RGBA file `rgba` of the map `kind` ("orm", "normal" or "emissive") into the GLB
    `models` alone with launchers/export_worker.py's repaint_model -> its result. Blocking. Raises ProjectError."""
    request = {"cmd": "repaint_model", "models": [str(m) for m in models], **_painting(rgba, width, height, kind)}
    return _run_paint_worker(request, rgba)


def _painting(rgba: Path, width: int, height: int, kind: str) -> dict[str, Any]:
    """A painting's part of a repaint request: its raw RGBA file, its size and the map it is of."""
    return {"rgba": str(rgba), "width": width, "height": height, "map": kind}


def _run_paint_worker(request: dict[str, Any], rgba: Path) -> dict[str, Any]:
    """_run_worker on a repaint request, its file beside the painting's raw file."""
    return _run_worker(request, rgba.with_name(f"{rgba.name}.json"), "Saving the painting",
                       "the program that saves the painting", REPAINT_TIMEOUT)


def _run_worker(request: dict[str, Any], request_file: Path, task: str, program: str,
                timeout: float) -> dict[str, Any]:
    """Run export_worker.py on `request` (in `request_file` while it runs) -> its result. `task` names the work in
    the messages ("Saving H_Crate"), `program` the worker ("the program that saves FBX and OBJ files")."""
    request_file.write_text(json.dumps(request), encoding="utf-8")
    timed_out = threading.Event()
    result: Any = None
    error: tuple[str, str] | None = None
    try:
        process = spawn_in_job([str(paths.venv_python(paths.IMESH)), str(paths.LAUNCHERS / "export_worker.py"),
                                str(request_file)], cwd=paths.LAUNCHERS, env=paths.clean_env(paths.IMESH),
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

        def stop() -> None:
            timed_out.set()
            kill_tree(process.pid)

        timer = threading.Timer(timeout, stop)
        timer.start()
        try:
            assert process.stdout is not None
            for raw in process.stdout:          # its JSON lines, and its log (stderr) in between
                line = raw.decode("utf-8", "replace").strip()
                try:
                    message = json.loads(line) if line.startswith("{") else None
                except ValueError:
                    message = None
                if not isinstance(message, dict):
                    if line:
                        log.info("export worker: %s", line)
                elif "result" in message:
                    result = message["result"]
                elif "error" in message:
                    error = (str(message["error"]), str(message.get("kind") or "internal"))
            code = process.wait()
        finally:
            timer.cancel()
    except OSError as e:
        raise ProjectError(f"Spellcast3D could not start {program} ({e}). Run tools/{paths.UPDATER}, or download "
                           f"Spellcast3D again.", 500) from e
    finally:
        request_file.unlink(missing_ok=True)
    if timed_out.is_set():
        raise ProjectError(f"{task} took longer than {timeout / 60:.0f} minutes, so it was stopped. Try again; "
                           f"the details are in code/logs/hub.log.", 504)
    if error is not None:
        log.log(logging.INFO if error[1] == "user" else logging.ERROR, "export worker: %s", error[0])
        raise ProjectError(error[0], 422 if error[1] == "user" else 500)
    if code != 0 or not isinstance(result, dict):
        raise ProjectError(f"{task} stopped unexpectedly (exit code {code}). The details are in "
                           f"code/logs/hub.log.", 500)
    return result


# ---- saving -----------------------------------------------------------------------------------------

@dataclass
class Saved:
    """What one save wrote: `files`, named from `folder` (the folder the page names and File Explorer shows)."""

    project: Path                       # the project's export folder: exports/<project name>
    folder: Path                        # one prop's folder in it, or `project` itself (Export all)
    files: list[str] = field(default_factory=list)      # Export all: "Wooden_barrel\\L_Wooden_barrel.glb"
    into: Path = field(init=False)      # the prop's folder being written now (Export all: prop after prop)
    shown: str | None = None            # the file to select in File Explorer
    props: int = 0                      # props that got at least one file (Export all)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.into = self.folder

    def answer(self, opened: bool) -> dict[str, Any]:
        """The route's answer. folder: as the page names it ("exports\\Tavern props"; one prop's:
        "exports\\Tavern props\\Wooden_barrel")."""
        named = (self.project.parent.name, *self.folder.relative_to(self.project.parent).parts)
        out = {"folder": "\\".join(named), "folder_path": str(self.folder),
               "files": list(dict.fromkeys(self.files)), "opened": opened}
        if self.shown is not None:
            out["shown"] = self.shown
        return out


class Exporter:
    """Writes props' results into their project's export folder, each prop into its own folder there. Not
    thread-safe: the hub runs one save at a time (its export lock)."""

    def __init__(self, store: ProjectStore, convert: Converter, can_convert: Callable[[str], None]):
        """convert: runs export_worker.py (run_export_worker, or a stand-in in tests). can_convert(format)
        raises ProjectError saying why an FBX or OBJ cannot be made right now (the imesh venv missing)."""
        self.store = store
        self.convert = convert
        self.can_convert = can_convert

    def save_prop(self, project: str, prop_id: str, stage: Any, fmt: Any) -> Saved:
        """One file (an OBJ with its MTL and maps) of one prop, into the prop's folder, as "glb", "fbx" or "obj":
        the 3D model (stage "mesh") or the high poly ("high", _high_poly) as H_<stem>, or the bake ("projection")
        as L_<stem>."""
        if stage not in EXPORT_STAGES:
            raise ProjectError('Choose what to save: "mesh" (the 3D model), "high" (the high poly) or "projection" '
                               '(the textured low poly).')
        if fmt not in EXPORT_FORMATS:
            raise ProjectError('Choose the file type: "glb", "fbx" or "obj".')
        data = self.store.get_project(project)
        prop = self.store.get_prop(project, prop_id)
        if prop["draft"]:
            raise ProjectError("This prop has no picture yet, so there is nothing to save.", 409)
        stem = file_stems(data["props"])[prop_id]
        folder = self.store.export_dir(data)
        saved = Saved(folder, folder / stem)
        if stage == "projection":
            name = LOW + stem
            self._save_bake(project, prop, self.store.projection_files(project, prop), name, (fmt,), saved)
        else:
            model = self._high_poly(project, prop) if stage == "high" else self._model(project, prop, "mesh")
            if model is None:
                raise ProjectError("This prop has no 3D model yet. Make one in the 3D stage first.", 409)
            name = HIGH + stem
            self._save_model(project, prop, *model, name, (fmt,), saved)
        saved.shown = f"{name}.{fmt}"
        return saved

    def save_picture(self, project: str, prop_id: str, rel: Any) -> Saved:
        """The picture the Images viewport shows, as it is, into the prop's folder: one of its pictures (images.candidates)
        as <stem>_picture_<its number>, or the viewport with the marks painted on it (projects.VIEWPORT_FILE, the
        page uploads it first) as <stem>_marked_<n>.png, the next free n."""
        data = self.store.get_project(project)
        prop = self.store.get_prop(project, prop_id)
        if not isinstance(rel, str) or (rel != VIEWPORT_FILE and rel not in ((prop.get("images") or {}).get("candidates")
                                                                            or [])):
            raise ProjectError("That picture is not one of this prop's. Pick it under the viewport and save again.", 404)
        src = self.store.prop_dir(project, prop_id) / rel
        if not src.is_file():
            raise ProjectError("That picture's file is gone. Pick another picture under the viewport.", 404)
        stem = file_stems(data["props"])[prop_id]
        folder = self.store.export_dir(data)
        saved = Saved(folder, folder / stem)
        if rel == VIEWPORT_FILE:
            n = 1
            while (saved.folder / f"{stem}_marked_{n}.png").exists():
                n += 1
            name = f"{stem}_marked_{n}.png"
        else:
            name = f"{stem}_picture_{Path(rel).stem}{Path(rel).suffix.lower()}"
        self._place(src, saved, name)
        saved.shown = name
        return saved

    def save_all(self, project: str, only: Collection[str] | None = None) -> Saved:
        """Both versions of every prop - or of the props `only` names -, each prop in its own folder: its low poly
        (_save_low: the bake, else the retopo OBJ) and its high poly (_save_high), in GLB, FBX and OBJ + MTL + maps.
        A prop with a picture only has nothing to save. A version or a format that cannot be made leaves the rest
        saved, and a warning says why. With nothing saved at all, the props' reasons are the refusal, each after its
        prop's name - or bare, for a prop asked for alone: the page names it itself."""
        data = self.store.get_project(project)
        stems = file_stems(data["props"])
        folder = self.store.export_dir(data)
        saved = Saved(folder, folder)
        refused: list[str] = []         # why a version could not be saved, without its prop's name
        for prop in data["props"]:
            if prop["draft"] or (only is not None and prop["id"] not in only):
                continue
            stem, before = stems[prop["id"]], len(saved.files)
            saved.into = folder / stem
            for version in (self._save_low, self._save_high):
                try:
                    version(project, prop, stem, saved)
                except ProjectError as e:
                    refused.append(str(e))
                    saved.warnings.append(f"{prop['name']}: {e}")
            if len(saved.files) > before:
                saved.props += 1
        if not saved.props:
            if saved.warnings:
                alone = only is not None and len(only) == 1 and len(refused) == len(saved.warnings)
                raise ProjectError(" ".join(dict.fromkeys(refused if alone else saved.warnings)), 409)
            raise ProjectError("There is nothing to save yet: none of the props has a 3D model.", 404)
        return saved

    # ---- the parts ----------------------------------------------------------------------------------
    def _save_low(self, project: str, prop: dict[str, Any], stem: str, saved: Saved) -> None:
        """The prop's low poly as L_<stem>: its bake (GLB, FBX, OBJ + MTL + maps), else its clean mesh alone
        (L_<stem>_retopo.obj, no maps). Nothing while its retopology is skipped (projects.retopo_skipped) or it has
        neither."""
        if retopo_skipped(prop):
            return
        try:
            baked = self.store.projection_files(project, prop)
        except ProjectError:
            baked = None
        if baked is not None:
            self._save_bake(project, prop, baked, LOW + stem, EXPORT_FORMATS, saved)
        elif (low := self.store.result_file(project, prop, "retopo", "obj")) is not None:
            self._write(saved, f"{LOW}{stem}_retopo.obj", lambda tmp: _copy_obj(low, tmp, None, prop.get("placement")))

    def _save_high(self, project: str, prop: dict[str, Any], stem: str, saved: Saved) -> None:
        """The prop's high poly (_high_poly) as H_<stem>: GLB, FBX, OBJ + MTL + maps. Nothing without a 3D model."""
        model = self._high_poly(project, prop)
        if model is not None:
            self._save_model(project, prop, *model, HIGH + stem, EXPORT_FORMATS, saved)

    def _high_poly(self, project: str, prop: dict[str, Any]) -> tuple[str, Path] | None:
        """(stage, GLB) of the model the prop's bake reads its colours from (projects.high_poly): its Omni-Texture
        while that is used (projects.omnitexture_used), else - or when that file is gone - its 3D model."""
        stages = ("omnitexture", "mesh") if omnitexture_used(prop) else ("mesh",)
        return next(filter(None, (self._model(project, prop, stage) for stage in stages)), None)

    def _model(self, project: str, prop: dict[str, Any], stage: str) -> tuple[str, Path] | None:
        """(stage, its GLB), or None when the stage has none."""
        glb = self.store.result_file(project, prop, stage, "glb")
        return None if glb is None else (stage, glb)

    def _save_model(self, project: str, prop: dict[str, Any], stage: str, glb: Path, name: str,
                    formats: Iterable[str], saved: Saved) -> None:
        """A GLB as <name>.glb (copied) and/or converted to <name>.fbx / <name>.obj + .mtl + maps. A prop with a
        placement (projects.check_placement) is saved where the artist put it: its GLB is made by the worker too,
        with the placement in its vertices."""
        formats = list(formats)
        placement = prop.get("placement")
        if "glb" in formats and placement is None:
            self._place(glb, saved, f"{name}.glb")
        converted = [fmt for fmt in formats if fmt in CONVERTED or (fmt == "glb" and placement is not None)]
        if converted:
            self._place_converted(project, prop, stage, glb, name, converted, saved)

    def _save_bake(self, project: str, prop: dict[str, Any], baked: dict[str, Any], name: str,
                   formats: Iterable[str], saved: Saved) -> None:
        """The bake's own files as `name`, flat in the prop's folder: its GLB copied, its FBX saved again under the
        name (the map files it names renamed with it), its OBJ with the MTL and maps (_place_baked_obj); what it was
        baked without is converted from its GLB. A prop with a placement: the GLB and the FBX made from the bake's
        GLB with the placement in them, the bake's own OBJ with its points moved (its maps and MTL are the bake's
        own either way)."""
        formats = list(formats)
        own_fbx = baked["fbx"] if "fbx" in formats and prop.get("placement") is None else None
        made = [fmt for fmt in formats if not (fmt == "fbx" and own_fbx) and not (fmt == "obj" and baked["obj"])]
        if made:
            self._save_model(project, prop, "projection", baked["glb"], name, made, saved)
        if own_fbx is not None:
            # The map files it names, relative to the bake folder (maps/basecolor.png), by their names beside it.
            files = {os.path.relpath(path, baked["dir"]).replace("\\", "/"): file
                     for path, file in _flat_maps(baked, name)}
            self._place_converted(project, prop, "projection", own_fbx, name, ["fbx"], saved, files)
        if "obj" in formats and baked["obj"] is not None:
            self._place_baked_obj(baked, name, saved, prop.get("placement"))

    def _place_baked_obj(self, baked: dict[str, Any], name: str, saved: Saved,
                         placement: dict[str, Any] | None = None) -> None:
        """The bake's OBJ, its MTL and every baked map, flat: <name>.obj, <name>.mtl, <name>_<map>.png. The
        MTL's map paths (../maps/basecolor.png) and the OBJ's mtllib line name the new files."""
        obj: Path = baked["obj"]
        mtl = obj.with_suffix(".mtl")
        maps = _flat_maps(baked, name)
        has_mtl = mtl.is_file()
        self._write(saved, f"{name}.obj",
                    lambda tmp: _copy_obj(obj, tmp, f"{name}.mtl" if has_mtl else None, placement))
        if has_mtl:
            flat = {os.path.normcase(str(path.resolve())): file for path, file in maps}
            text = _flat_mtl(mtl.read_text(encoding="utf-8", errors="replace"), mtl.parent, flat)
            self._write(saved, f"{name}.mtl", lambda tmp: tmp.write_text(text, encoding="utf-8", newline="\n"))
        for path, file in maps:
            self._place(path, saved, file)

    def _place_converted(self, project: str, prop: dict[str, Any], stage: str, src: Path, name: str,
                         formats: list[str], saved: Saved, files: dict[str, str] | None = None) -> None:
        """What the worker makes of `src` (_converted), copied into the prop's folder."""
        for folder, made in self._converted(project, prop, stage, src, name, formats, saved, files or {}).values():
            for file in made:
                self._place(folder / file, saved, file)

    def _converted(self, project: str, prop: dict[str, Any], stage: str, src: Path, name: str,
                   formats: list[str], saved: Saved, files: dict[str, str]) -> dict[str, tuple[Path, list[str]]]:
        """{format: (cache folder, its files)}: made by the worker from `src` (a GLB, or a bake's FBX whose map files
        are renamed as `files` says), all the formats missing at once, unless the cache still fits that file (and
        the names and the prop's placement)."""
        prop_dir = self.store.prop_dir(project, prop["id"])
        root = prop_dir / CACHE_FOLDER / stage
        stat = src.stat()
        placement = prop.get("placement")
        source: dict[str, Any] = {"file": src.resolve().relative_to(prop_dir.resolve()).as_posix(),
                                  "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "name": name,
                                  "version": CACHE_VERSION}
        if files:
            source["files"] = files
        if placement is not None:
            source["placement"] = placement
        ready: dict[str, tuple[Path, list[str]]] = {}
        for fmt in formats:
            kept = _cached(root / fmt, source)
            if kept is not None:
                ready[fmt] = (root / fmt, kept)
        missing = [fmt for fmt in formats if fmt not in ready]
        if missing:
            for fmt in missing:
                self.can_convert(fmt)
            log.info("Converting %s to %s", src, ", ".join(missing))
            result = self.convert(src, {fmt: root / fmt for fmt in missing}, name, placement, files)
            for fmt in missing:
                made = (result.get(fmt) or {}).get("files")
                if not isinstance(made, list) or not made or not all(
                        isinstance(f, str) and Path(f).name == f and (root / fmt / f).is_file() for f in made):
                    raise ProjectError(f"Saving {name}.{fmt} went wrong: the files are incomplete. Try again; the "
                                       f"details are in code/logs/hub.log.", 500)
                paths.write_text_atomic(root / fmt / _SOURCE_FILE, json.dumps({"source": source, "files": made}))
                ready[fmt] = (root / fmt, made)
            saved.warnings += [str(w) for w in result.get("warnings") or []]
        return ready

    def _place(self, src: Path, saved: Saved, name: str) -> None:
        self._write(saved, name, lambda tmp: shutil.copyfile(src, tmp))

    def _write(self, saved: Saved, name: str, write: Callable[[Path], Any]) -> None:
        """write(temporary file) beside name in the prop's folder (saved.into), then replace it: a
        half-written file never has the name."""
        folder = saved.into
        target = folder / name
        tmp = folder / f".{name}.{os.getpid()}.tmp"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            write(tmp)
            os.replace(tmp, target)
        except PermissionError as e:
            raise ProjectError(f'{name} is open in another program, so it could not be replaced. Close it '
                               f'there, then save again.', 409) from e
        except OSError as e:
            raise ProjectError(f"Could not save {name} in {folder} ({e.strerror or e}). Check that the "
                               f"disk is not full.", 500) from e
        finally:
            tmp.unlink(missing_ok=True)
        saved.files.append(str(target.relative_to(saved.folder)))


def _cached(folder: Path, source: dict[str, Any]) -> list[str] | None:
    """The files of a cache folder made from `source`, or None when it was made from something else."""
    try:
        meta = json.loads((folder / _SOURCE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    files = meta.get("files") if isinstance(meta, dict) else None
    if meta.get("source") != source or not isinstance(files, list) or not files:
        return None
    if not all(isinstance(f, str) and Path(f).name == f and (folder / f).is_file() for f in files):
        return None
    return files


def _flat_maps(baked: dict[str, Any], name: str) -> list[tuple[Path, str]]:
    """Each baked map (projection_files) and its name flat beside the bake's files saved as `name`:
    <name>_<map>.png - the one rule for the maps the bake's MTL and FBX name."""
    return [(path, f"{name}_{map_id}{path.suffix.lower()}") for map_id, path in baked["maps"]]


def _flat_mtl(text: str, folder: Path, flat: dict[str, str]) -> str:
    """An MTL with every map it names (relative to `folder`) renamed as `flat` says (normcased paths)."""
    lines = []
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) >= 2 and tokens[0].lower() in _MTL_MAP_KEYWORDS:
            name = flat.get(os.path.normcase(str((folder / tokens[-1]).resolve())))
            if name is not None:
                line = line[:line.rstrip().rfind(tokens[-1])] + name
        lines.append(line)
    return "\n".join(lines) + "\n"


def _copy_obj(src: Path, dst: Path, mtllib: str | None, placement: dict[str, Any] | None = None) -> None:
    """Copy an OBJ with its mtllib line (at the top, before any geometry) naming `mtllib` instead (None: as it is).
    With `placement`, its points and normals are moved and turned by it; its faces, UVs and groups stay as they
    are (a clean mesh keeps its quads)."""
    place = _obj_placer(placement) if placement is not None else None
    with open(src, "rb") as reader, open(dst, "wb") as writer:
        for line in reader:
            if line.startswith(b"mtllib") and mtllib is not None:
                writer.write(f"mtllib {mtllib}\n".encode("utf-8"))
                break
            if line[:2] in (b"v ", b"vt", b"vn", b"f "):
                writer.write(place(line) if place else line)
                break
            writer.write(line)
        if place is None:
            shutil.copyfileobj(reader, writer, 1 << 20)
        else:
            writer.writelines(place(line) for line in reader)


def _obj_placer(placement: dict[str, Any]) -> Callable[[bytes], bytes]:
    """line -> the OBJ line with `placement` done to it: a "v" line's point turned and moved (what follows its
    three numbers - a weight, a vertex colour - kept), a "vn" line's normal turned, any other line as it is."""
    x, y, z, w = placement["turn"]
    rows = ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))
    moves = {b"v": placement["move"], b"vn": (0.0, 0.0, 0.0)}

    def place(line: bytes) -> bytes:
        if line[:1] != b"v":
            return line
        parts = line.split()
        move = moves.get(parts[0]) if parts else None
        if move is None:
            return line
        try:
            a, b, c = float(parts[1]), float(parts[2]), float(parts[3])
        except (IndexError, ValueError):
            return line
        point = [f"{row[0] * a + row[1] * b + row[2] * c + shift:.9g}".encode("ascii") for row, shift in zip(rows, move)]
        ending = b"\r\n" if line.endswith(b"\r\n") else b"\n" if line.endswith(b"\n") else b""
        return b" ".join([parts[0], *point, *parts[4:]]) + ending

    return place
