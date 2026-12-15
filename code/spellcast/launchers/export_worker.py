"""One model saved as FBX and/or OBJ for the artist's export folder, or the artist's painting saved
into a bake, in a child process of the hub.

    <imesh venv>\\Scripts\\python.exe export_worker.py <request.json>

The hub (spellcast/exports.py) starts it in the imesh venv, which has numpy, trimesh, Pillow and
instant_meshes_brush; the hub's own venv stays light. It imports only its sibling package spellbake
and instant_meshes_brush, never the hub. The request is one of

    {"cmd": "convert", "src": <model file (.glb)>, "name": <file name without extension>,
     "outputs": {"fbx": <folder>, "obj": <folder>}}          (either or both formats)
     ... or "src": a bake's FBX with "outputs": {"fbx": <folder>} alone and "files": {<a map file it names>: <its
     new name>}: the same file under that name, naming its maps so (spellbake.fbx.renamed)
     ... and optionally "placement": {"move": [x, y, z], "turn": [x, y, z, w]}, where the artist put the
     prop (spellbake.convert.placement_of): every file holds the model moved and turned so, and "outputs"
     may then ask for "glb" too - the model's own GLB with the placement in it
    {"cmd": "repaint", "dir": <bake folder>, "rgba": <raw file>, "width": W, "height": H,
     "map": "basecolor" (default) | "orm" | "normal" | "emissive", "unpainted": <file> (optional)}
    {"cmd": "repaint_model", "models": [<glb>, ...], "rgba", "width", "height", "map"}

convert: each output folder is written as <folder>.tmp and renamed to <folder> once every file of it
is written (an older <folder> is replaced), so a folder with that name is always complete.

repaint: the raw file holds W x H RGBA8 pixels, row 0 first as in maps/basecolor.png, which must be
that size. Their colour becomes the bake's base colour; its alpha is not touched (the painting never
changes alpha, so the opacity map stays) and neither is its mode (RGB stays RGB). The painting's alpha
must therefore be the map's own as the page holds it (255 for an RGB map): any other is no painting of
this bake's colours - a page whose copy of them was lost (a reset graphics card hands back transparent
black) - and is refused. With "unpainted", the map as it is now is kept in that file first, unless one
is there already (the hub asks for it before the bake's first painting). The one new PNG goes into
maps/basecolor.png, projection.glb and projection.fbx (when that embeds its maps): every file is
written beside itself first, then they are replaced one right after the other. The result is
{"files": [the files changed, relative to the bake folder]}.
Another "map" goes the same way into maps/<map>.png, the GLB and the FBX (PAINTED_MAPS): "orm" also into
maps/ao.png, roughness.png and metallic.png (its channels, grey) and the GLB's occlusion where it shows the same
image; "normal" also into maps/normal_directx.png (G turned over) where the bake wrote one.
repaint_model: the same painting into GLB models alone (Omni-Texture's step models), {"files": [...]}.

It prints JSON lines on stdout, as bake_worker.py does: {"progress": 0..1, "message": str} while it
works, then {"result": {...}} (convert: spellbake.convert.convert's answer) and exit code 0, or
{"error": "<message for an artist>", "kind": "user" | "internal"} and exit code 1 (the traceback of an
internal error goes to stderr, which the hub logs).
"""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from PIL import Image

from spellbake import BakeError, fbx, glb, replace_files
from spellbake.bake import PNG_COMPRESS_LEVEL
from spellbake.convert import FORMATS, PLACED_FORMATS, convert, placement_of

PROGRESS_INTERVAL = 0.25
# A just-written folder can be held briefly by a virus scanner or the search indexer.
RENAME_ATTEMPTS = 40


class RequestError(Exception):
    """The request itself is malformed: a bug in whoever wrote it."""


class Output:
    """The JSON-lines channel to the hub (thread-safe, progress throttled)."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._lock = threading.Lock()
        self._last = 0.0

    def send(self, message: dict[str, Any]) -> None:
        with self._lock:
            self._stream.write(json.dumps(message) + "\n")
            self._stream.flush()

    def progress(self, fraction: float, message: str) -> None:
        now = time.monotonic()
        if now - self._last >= PROGRESS_INTERVAL or fraction >= 1.0:
            self._last = now
            self.send({"progress": round(fraction, 4), "message": message})


def _replace_folder(source: Path, target: Path) -> None:
    for attempt in range(RENAME_ATTEMPTS):
        try:
            if target.exists():
                shutil.rmtree(target)
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == RENAME_ATTEMPTS - 1:
                raise
            time.sleep(0.05)


def run_convert(request: dict[str, Any], out: Output) -> dict[str, Any]:
    src, name, outputs = request.get("src"), request.get("name"), request.get("outputs")
    if not isinstance(src, str) or not src:
        raise RequestError("the request has no 'src' path")
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise RequestError("'name' must be a file name")
    try:
        placement = placement_of(request.get("placement"))
    except ValueError as exc:
        raise RequestError(str(exc)) from None
    formats = FORMATS if placement is None else FORMATS + PLACED_FORMATS
    if not isinstance(outputs, dict) or not outputs or set(outputs) - set(formats) \
            or not all(isinstance(v, str) and v for v in outputs.values()):
        raise RequestError(f"'outputs' must map some of {', '.join(formats)} to folders")
    files = request.get("files", {})
    if not isinstance(files, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and v and Path(v).name == v for k, v in files.items()):
        raise RequestError("'files' must map the file names an FBX holds to file names")
    finals = {fmt: Path(folder) for fmt, folder in outputs.items()}
    temporary = {fmt: folder.with_name(folder.name + ".tmp") for fmt, folder in finals.items()}
    try:
        for folder in temporary.values():
            shutil.rmtree(folder, ignore_errors=True)
        result = convert(Path(src), temporary, name=name, progress=out.progress, placement=placement, files=files)
        for fmt, folder in temporary.items():
            _replace_folder(folder, finals[fmt])
    finally:
        for folder in temporary.values():
            shutil.rmtree(folder, ignore_errors=True)
    return result


# The maps a painting is saved into (the request's "map"): how the messages name each, the GLB slots that show it
# (the first names its image; the others follow where they show the same), the bake's grey maps taken from its
# channels, and the FBX maps it gives (the FBX has no AO slot).
PAINTED_MAPS: dict[str, dict[str, Any]] = {
    "basecolor": {"words": "base colour", "slots": ("baseColorTexture",), "greys": {}, "fbx": ("basecolor",)},
    "orm": {"words": "roughness, metallic and AO", "slots": ("metallicRoughnessTexture", "occlusionTexture"),
            "greys": {"ao": 0, "roughness": 1, "metallic": 2}, "fbx": ("roughness", "metallic")},
    "normal": {"words": "normal", "slots": ("normalTexture",), "greys": {}, "fbx": ("normal",)},
    "emissive": {"words": "emissive", "slots": ("emissiveTexture",), "greys": {}, "fbx": ("emissive",)},
}


def _painting_request(request: dict[str, Any]) -> tuple[str, Path, int, int, Any]:
    """A repaint request's map, raw file, width and height, and "unpainted", checked (RequestError)."""
    raw, width, height = request.get("rgba"), request.get("width"), request.get("height")
    kind, unpainted = request.get("map", "basecolor"), request.get("unpainted")
    if not isinstance(raw, str) or not raw:
        raise RequestError("the request needs the 'rgba' path")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (width, height)):
        raise RequestError("'width' and 'height' must be positive whole numbers")
    if unpainted is not None and (not isinstance(unpainted, str) or not unpainted):
        raise RequestError("'unpainted' must be a path")
    if kind not in PAINTED_MAPS:
        raise RequestError(f"'map' must be one of {', '.join(PAINTED_MAPS)}")
    return kind, Path(raw), width, height, unpainted


def _painted(old: Image.Image, raw: Path, width: int, height: int, whose: str, kind: str) -> np.ndarray:
    """The map `old` (read whole) as painted: the colour of the raw RGBA in `raw`, its own alpha and mode kept. The
    painting's alpha must be the map's as the page holds it (its own, an RGB map's colour key, or opaque): any other
    is no painting of these maps - a page whose copy was lost (a reset graphics card hands back transparent black).
    `whose` ("bake", "model") and the map `kind` name it in the messages."""
    words = PAINTED_MAPS[kind]["words"]
    mode, size = old.mode, old.size
    if size != (width, height):
        raise BakeError(f"The painting is {width} x {height} pixels, but the {whose}'s {words} map is {size[0]} x {size[1]}. "
                        f"Reload the page and paint again.")
    if mode not in ("RGB", "RGBA"):
        raise BakeError(f"The {whose}'s {words} map is not an RGB picture, so it cannot be painted.")
    alpha = np.asarray(old.getchannel("A")) if mode == "RGBA" else None
    keyed = mode == "RGB" and "transparency" in old.info
    shown = alpha if alpha is not None else np.asarray(old.convert("RGBA").getchannel("A")) if keyed else 255
    pixels = np.fromfile(raw, np.uint8)
    if pixels.size != width * height * 4:
        raise BakeError("The painting arrived incomplete, so it was not saved. Save it again.")
    painting = pixels.reshape(height, width, 4)
    if not np.all(painting[..., 3] == shown):
        raise BakeError(f"The painting was not saved: it was not painted on this {whose}'s "
                        f"{'colours' if kind == 'basecolor' else 'maps'} (the page lost its copy of them, as when the "
                        f"graphics card is reset), and saving it would have overwritten them. Reload the page (F5) and "
                        f"paint again.")
    return painting[..., :3] if alpha is None else np.concatenate([painting[..., :3], alpha[..., None]], axis=-1)


def run_repaint(request: dict[str, Any], out: Output) -> dict[str, Any]:
    folder = request.get("dir")
    if not isinstance(folder, str) or not folder:
        raise RequestError("the request needs the 'dir' path")
    kind, raw, width, height, unpainted = _painting_request(request)
    spec = PAINTED_MAPS[kind]
    bake_dir = Path(folder)
    maps = bake_dir / "maps"
    source, model, fbx_file = maps / f"{kind}.png", bake_dir / "projection.glb", bake_dir / "projection.fbx"
    out.progress(0.0, "Saving the painting…")
    try:
        with Image.open(source) as old:
            old.load()
            image = _painted(old, raw, width, height, "bake", kind)
    except FileNotFoundError:
        raise BakeError(f"The bake's {spec['words']} map is missing, so the painting could not be saved. Bake the "
                        f"prop again.") from None
    except OSError as e:
        raise BakeError(f"The bake's {spec['words']} map could not be read ({e}). Bake the prop again.") from e
    png = _png(image)

    out.progress(0.4, "Saving the painting…")
    files: dict[Path, bytes] = {}
    if unpainted and not Path(unpainted).exists():
        files[Path(unpainted)] = source.read_bytes()      # put in place before the map it keeps is replaced
    map_files, pictures = _bake_maps(maps, kind, image, png)
    files |= map_files
    slot, *also = spec["slots"]
    files[model] = glb.set_texture_image(model.read_bytes(), png, slot, also=tuple(also))
    if fbx_file.is_file():
        out.progress(0.6, "Saving the painting…")
        embedded = _fbx_with_maps(fbx_file.read_bytes(), spec["fbx"], pictures)
        if embedded is not None:
            files[fbx_file] = embedded
    out.progress(0.9, "Saving the painting…")
    replace_files(files)
    out.progress(1.0, "Saved.")
    return {"files": [path.relative_to(bake_dir).as_posix() for path in files]}


def _bake_maps(maps: Path, kind: str, image: np.ndarray, png: bytes) -> tuple[dict[Path, bytes], dict[str, bytes]]:
    """The painting of the map `kind` (`image`, encoded as `png`) as the bake's map files keep it -> (the files to
    write: maps/<kind>.png, and those of the bake's grey maps of its channels and of its DirectX normal map that the
    bake wrote; the pictures by the names of the FBX's maps)."""
    pictures = {kind: png} | {name: _png(image[..., c]) for name, c in PAINTED_MAPS[kind]["greys"].items()}
    files = {maps / f"{kind}.png": png}
    files |= {maps / f"{name}.png": data for name, data in pictures.items() if (maps / f"{name}.png").is_file()}
    if kind == "normal" and (maps / "normal_directx.png").is_file():     # the bake's FBX and OBJ take this one
        directx = image.copy()
        directx[..., 1] = 255 - directx[..., 1]
        pictures["normal"] = files[maps / "normal_directx.png"] = _png(directx)
    return files, pictures


def _fbx_with_maps(data: bytes, keys: tuple[str, ...], pictures: dict[str, bytes]) -> bytes | None:
    """The FBX `data` with its embedded maps `keys` swapped for those `pictures`, or None when its maps are files
    beside it, not embedded."""
    for key in keys:
        swapped = fbx.set_embedded_map(data, pictures[key], key)
        if swapped is None:
            return None
        data = swapped
    return data


def run_repaint_model(request: dict[str, Any], out: Output) -> dict[str, Any]:
    """A painting of a map other than the base colour saved into GLB models alone (Omni-Texture's step): each of
    "models" gets the image of that map painted, encoded as its own was (PNG, or lossless WebP)."""
    models = request.get("models")
    if not isinstance(models, list) or not models or not all(isinstance(m, str) and m for m in models):
        raise RequestError("the request needs the 'models' paths")
    kind, raw, width, height, _unpainted = _painting_request(request)
    spec = PAINTED_MAPS[kind]
    slot, *also = spec["slots"]
    out.progress(0.0, "Saving the painting…")
    first = Path(models[0]).read_bytes()
    stored = glb.texture_image(first, slot)
    if stored is None:
        raise BakeError(f"This model has no {spec['words']} map, so the painting could not be saved.")
    with Image.open(io.BytesIO(stored)) as old:
        old.load()
        image = _painted(old, raw, width, height, "model", kind)
        encoded = _webp(image) if old.format == "WEBP" else _png(image)
    files: dict[Path, bytes] = {}
    for path in map(Path, models):
        data = first if path == Path(models[0]) else path.read_bytes()
        files[path] = glb.set_texture_image(data, encoded, slot, also=tuple(also))
    out.progress(0.9, "Saving the painting…")
    replace_files(files)
    out.progress(1.0, "Saved.")
    return {"files": [str(path) for path in files]}


def _png(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(pixels)).save(buffer, "PNG", compress_level=PNG_COMPRESS_LEVEL)
    return buffer.getvalue()


def _webp(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(pixels)).save(buffer, "WEBP", lossless=True)
    return buffer.getvalue()


COMMANDS = {"convert": run_convert, "repaint": run_repaint, "repaint_model": run_repaint_model}
WHAT = {"convert": "model", "repaint": "painting", "repaint_model": "painting"}


def main(argv: list[str], stdout: TextIO = sys.stdout) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s: [%(name)s] %(message)s")
    out = Output(stdout)
    command = "convert"
    try:
        if len(argv) != 1:
            raise RequestError("usage: python export_worker.py <request.json>")
        request = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
        if not isinstance(request, dict) or request.get("cmd") not in COMMANDS:
            raise RequestError(f"'cmd' must be one of {', '.join(COMMANDS)}")
        command = request["cmd"]
        result = COMMANDS[command](request, out)
    except BakeError as exc:
        out.send({"error": str(exc), "kind": "user"})
        return 1
    except MemoryError:
        out.send({"error": f"The computer ran out of memory while saving the {WHAT[command]}. Close other "
                           f"programs and try again.", "kind": "user"})
        return 1
    except Exception as exc:  # a bug: the artist gets one line, the log the traceback
        traceback.print_exc(file=sys.stderr)
        out.send({"error": f"Saving the {WHAT[command]} failed ({type(exc).__name__}: {exc}). The details are in "
                           f"code/logs/hub.log.", "kind": "internal"})
        return 1
    out.send({"result": result})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
