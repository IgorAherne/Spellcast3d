"""The staged engine (pixal3d/staged: parts, runner, engine): its logic on fakes, and its results on the golden cases.

    python check_engine.py --repo <fork worktree> --fake                   the logic alone: CPU, no card, no lock
    python check_engine.py --repo <fork worktree> --fake --only ladder     the tests whose name has "ladder" in it
    python check_engine.py --repo <fork worktree> --fake --real-store --real-loader
                                                                           the same tests on the worktree's own
                                                                           PropStore and NetworkLoader (still CPU)
    python check_engine.py --repo <fork worktree> --case sv1024            the engine on one golden case (GPU, lock)
    python check_engine.py --repo <fork worktree> --batch mv1024,sv1024,mv1024b,sv1536 --wave-size 2 --reverse
                           --cap-mib 7168                                  a mixed batch, as on a 7 GiB card

--fake runs the REAL engine, runner and part functions (engine.py, runner.py, parts.py) with everything below them
replaced: a loader and a store that keep a log and can be told to fail, networks and samplers that are a few
lines of arithmetic, stand-ins for pipelines/proj_cond.py and pipelines/decode.py, and hooks that make their
pictures from the request. The arithmetic is chosen so that a tensor handed to the wrong prop, a wrong network, a
changed order of the random draws or a lost setting changes that prop's result; a prop's result in any batch must
equal, bit for bit, its result when it is made alone, and what passes between the store and the samplers is
compared with the reference's formulas written out again in the test. What the tests cover: the order (every part
for all props, multi-view first), waves, the ladder normal / tight / cap lifted and the failure classifier, the
swallowed out-of-memory rule, cancel at every check point, failure isolation, resume from checkpoints, the random
generator's hand-over between parts, the events, the networks' time on the card, the two caps of `finish`, the
paired texture and finish (its prop order, what it keeps on the card, its decoders read ahead first), the
proj_linear answers kept per block.
--real-store and --real-loader put the worktree's own PropStore (its files in <repo>/tmp) and NetworkLoader (with
the stand-in networks) under the same tests; they need a worktree that has store.py, stfile.py and loader.py.

The golden mode runs the engine as the launcher will (the worktree's own loader, store, conditioning and decoding
code) with hooks that hand it the golden prepared pictures, cameras and view bundles, and compares what the engine
stores for each prop - DINOv3's tokens, conditionings (cast as the engine stores them), coords, generator states,
latents, the noise of every draw of the sparse structure - and the decoded mesh with the golden tensors
(specification 4.3 rule 5). It prints PyTorch's allocated and reserved peak of every prop-part, every cap and what
was allocated when it was set, and the prop-parts that needed the cap lifted. For the injected failures of the
acceptance list:

    --inject hr:sv1024:3:oom           an out-of-memory error at step 3 of `hr` (":2" twice: the cap is lifted;
                                       ":3": the prop fails); the retried prop must still equal the golden
    --inject hr:sv1024:5:error         any other error: that prop fails, the others must equal the golden
    --inject hr:sv1024:5:cuda          a "CUDA error": one prop fails; with --probe-fails the batch must break
    --inject tex:sv1024:5:cancel       a cancel at that step;  --cancel-at-load hr_flow.sv  while a network loads
    --inject hr:redraw:1:cancel        with --case redraw: stop where its capture stopped (after `lr`)
    --bump-ooms cond_hr:sv1024         PyTorch counts a failed allocation nobody raised: the attempt is repeated
    --die-in sv1024 --work <folder>    the process exits inside that prop's finish hook; run the same batch again
                                       with --resume --work <folder>: props whose `tex` was done only decode

The golden mode needs the merged branch (loader.py, store.py, stfile.py, proj_cond.py, decode.py, the samplers'
step_callback), GOLD (the golden cases, code/logs/profiling/pixal3d-lowmem/golden) and the worktree's MODELS
junction; it runs on the card, under the GPU lock. --fake needs none of them: the fork's code and torch only
(code/tests/test_pixal3d_engine.py runs the same tests under pytest).
"""

from __future__ import annotations

import contextlib
import copy
import functools
import gc
import os
import shutil
import sys
import threading
import time
import traceback
import types
import weakref
import zlib
from pathlib import Path
from typing import Any, Callable, Iterator

import common

TESTS: dict[str, Callable[[], None]] = {}
SCRATCH: Path = Path()
CURRENT: Any = None                     # the fake world whose engine is running
REAL_STORE = False                      # --real-store: the worktree's own PropStore under the fake world
REAL_LOADER = False                     # --real-loader: the worktree's own NetworkLoader, with stand-in networks



def pixal3d_parts() -> tuple:
    """The parts a Pixal3D prop goes through, in order: the engine's PARTS without the refiners' geometries."""
    from pixal3d.staged import PARTS

    return tuple(part for part in PARTS if not part.startswith(("hi3d_", "d3d_")) and part != "mesh_encode")

def test(fn: Callable[[], None]) -> Callable[[], None]:
    TESTS[fn.__name__] = fn
    return fn


# =====================================================================================================================
# The fake world
# =====================================================================================================================

FEATURES = 16                           # channels of the stand-in DINOv3
PIPELINE = {
    "models": {
        "sparse_structure_decoder": "ckpts/ss_dec", "sparse_structure_flow_model": "ckpts/ss_flow",
        "shape_slat_decoder": "ckpts/shape_dec", "shape_slat_flow_model_512": "ckpts/lr_flow",
        "shape_slat_flow_model_1024": "ckpts/hr_flow", "tex_slat_decoder": "ckpts/tex_dec",
        "tex_slat_flow_model_1024": "ckpts/tex_flow",
    },
    "sparse_structure_sampler": {"name": "FlowEulerGuidanceIntervalSampler", "args": {"sigma_min": 1e-5},
                                 "params": {"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.7,
                                            "guidance_interval": [0.6, 1.0], "rescale_t": 5.0}},
    "shape_slat_sampler": {"name": "FlowEulerGuidanceIntervalSampler", "args": {"sigma_min": 1e-5},
                           "params": {"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.5,
                                      "guidance_interval": [0.6, 1.0], "rescale_t": 3.0}},
    "tex_slat_sampler": {"name": "FlowEulerGuidanceIntervalSampler", "args": {"sigma_min": 1e-5},
                         "params": {"steps": 12, "guidance_strength": 1.0, "guidance_rescale": 0.0,
                                    "guidance_interval": [0.6, 0.9], "rescale_t": 3.0}},
    "shape_slat_normalization": {"mean": [0.1 * i - 1.0 for i in range(32)],
                                 "std": [2.0 + 0.05 * i for i in range(32)]},
    "tex_slat_normalization": {"mean": [0.5 - 0.02 * i for i in range(32)], "std": [1.5 + 0.03 * i for i in range(32)]},
}
SMALL_MODELS = ("rembg", "moge", "dino", "naf")
STORED = ("dino512", "dino1024", "cond_ss", "coords_ss", "rng_ss", "cond_lr", "lr_slat", "rng_lr", "coords_hr",
          "cond_hr", "cond_tex", "shape_slat", "rng_hr", "tex_slat")


def multiview_pipeline() -> dict:
    """The multi-view pipeline file: its own flow checkpoints, and (unlike the real one) its own numbers, so that
    a multi-view prop made with the single-view file's settings shows."""
    multi = copy.deepcopy(PIPELINE)
    for key, value in multi["models"].items():
        if "flow" in key:
            multi["models"][key] = value + "_mv"
    multi["sparse_structure_sampler"]["params"]["guidance_rescale"] = 0.6
    multi["shape_slat_sampler"]["params"]["rescale_t"] = 3.5
    multi["tex_slat_sampler"]["params"]["rescale_t"] = 2.5
    multi["shape_slat_normalization"]["mean"] = [value + 0.25 for value in PIPELINE["shape_slat_normalization"]["mean"]]
    multi["tex_slat_normalization"]["std"] = [value * 1.5 for value in PIPELINE["tex_slat_normalization"]["std"]]
    return multi


def pipeline_dir(folder: Path, multiview: bool) -> Path:
    """A snapshot folder as the engine reads it: the two pipeline files and (empty) checkpoint files."""
    import json

    (folder / "ckpts").mkdir(parents=True, exist_ok=True)
    multi = multiview_pipeline()
    (folder / "pipeline.json").write_text(json.dumps({"name": "x", "args": PIPELINE}), encoding="utf-8")
    (folder / "pipeline_mv.json").write_text(json.dumps({"name": "x", "args": multi}), encoding="utf-8")
    names = set(PIPELINE["models"].values()) | (set(multi["models"].values()) if multiview else set())
    for name in names:
        for extension in (".json", ".safetensors"):
            (folder / (name + extension)).write_bytes(b"")
    return folder


def fake_modules() -> dict[str, types.ModuleType]:
    """Stand-ins for pipelines/proj_cond.py and pipelines/decode.py with the signatures of the specification."""
    import numpy as np
    import torch

    offsets = {"ss": 0.0, "shape_512": 0.125, "shape_1024": 0.25, "tex_1024": 0.5}
    proj_cond = types.ModuleType("pixal3d.pipelines.proj_cond")
    proj_cond.SPECS = {name: types.SimpleNamespace(name=name) for name in offsets}

    class Camera:
        def __init__(self, values: Any, views: int):
            self.values, self.views = values, views

        @staticmethod
        def single(camera: dict, device: Any) -> "Camera":
            assert all(isinstance(camera[name], float) for name in ("camera_angle_x", "distance", "mesh_scale"))
            return Camera(torch.tensor([camera["camera_angle_x"], camera["distance"], camera["mesh_scale"]],
                                       dtype=torch.float32, device=device), 1)

        @staticmethod
        def from_bundle(views: dict, device: Any) -> "Camera":
            values = torch.cat([views["camera_angle_x"].flatten(), views["camera_distance"].flatten(),
                                views["transform_matrix"].flatten(), torch.tensor([views["mesh_scale"]])])
            return Camera(values.to(device), views["camera_angle_x"].shape[1])

    def image_tensor(images: Any, size: int, device: Any) -> Any:
        if isinstance(images, dict):
            return images["images"][size][0].to(device)
        assert all(image.mode == "RGB" for image in images), "a single-view prop's picture is RGB"
        small = [np.array(image.resize((size // 64, size // 64))).astype(np.float32) / 255 for image in images]
        return torch.stack([torch.from_numpy(array).permute(2, 0, 1) for array in small]).to(device)

    def encode(dino: Any, image: Any) -> Any:
        CURRENT.tap("encode", size=image.shape[-1] * 64, views=image.shape[0])
        assert dino.name == "dino"
        tokens = 5 + image.shape[-1]
        ramp = torch.arange(tokens * FEATURES, dtype=torch.float32).reshape(1, tokens, FEATURES) / (tokens * FEATURES)
        return ramp * image.mean(dim=(1, 2, 3)).reshape(-1, 1, 1) + dino.weight + image.shape[-1] * 0.001

    def cond_dense(spec: Any, z: Any, camera: Any) -> dict:
        CURRENT.tap("cond_dense", spec=spec.name, z=z)
        cell = torch.arange(4096, dtype=torch.float32).reshape(1, 4096, 1)
        proj = torch.sin(cell * (1.0 + z.mean() + 0.01 * camera.values.sum()))
        proj = proj + torch.arange(FEATURES, dtype=torch.float32).reshape(1, 1, FEATURES) * 0.01
        return {"global": z.mean(0, keepdim=True)[:, :5].clone(), "proj": proj}

    def cond_tokens(spec: Any, z: Any, image: Any, naf: Any, camera: Any, coords: Any, grid: int) -> dict:
        CURRENT.tap("cond_tokens", spec=spec.name, grid=grid, tokens=coords.shape[0], size=image.shape[-1] * 64,
                    z=z, coords=coords)
        assert naf.name == "naf" and coords.dtype == torch.int32 and coords.shape[1] == 4
        where = (coords[:, 1:].float() * torch.tensor([1.0, 0.5, 0.25])).sum(1, keepdim=True) / grid
        proj = torch.sin(where * (3.0 + z.mean())) + torch.arange(2 * FEATURES, dtype=torch.float32)[None] * 0.01
        proj = proj + image.mean() + 0.01 * camera.values.sum() + naf.weight + offsets[spec.name]
        return {"global": z.mean(0, keepdim=True)[:, :5].clone(), "proj": proj}

    def cond_tokens_pair(spec_a: Any, spec_b: Any, z: Any, image: Any, naf: Any, camera: Any, coords: Any,
                         grid: int, first_dtype: Any = None) -> tuple:
        """The real one makes both conditionings with NAF's encoder run once; here the two calls, so that the
        taps and the arithmetic are the specification's."""
        CURRENT.tap("cond_tokens_pair", specs=(spec_a.name, spec_b.name))
        a = cond_tokens(spec_a, z, image, naf, camera, coords, grid)
        b = cond_tokens(spec_b, z, image, naf, camera, coords, grid)
        if first_dtype is not None:
            a["proj"] = a["proj"].type(first_dtype)
        return a, b

    def negative(cond: dict) -> dict:
        return {name: torch.zeros_like(value) for name, value in cond.items()}

    proj_cond.Camera, proj_cond.image_tensor, proj_cond.encode = Camera, image_tensor, encode
    proj_cond.cond_dense, proj_cond.cond_tokens, proj_cond.negative = cond_dense, cond_tokens, negative
    proj_cond.cond_tokens_pair = cond_tokens_pair
    proj_cond.clear_grids = lambda: None            # the real one frees the projection grids off the card

    decode = types.ModuleType("pixal3d.pipelines.decode")

    def on_card() -> list[str]:
        return sorted(CURRENT.loader.modules)

    def upsample(decoder: Any, feats: Any, coords: Any) -> Any:
        CURRENT.tap("upsample", lean=getattr(decoder, "lean", False), tokens=coords.shape[0])
        assert decoder.name == "shape_dec" and feats.shape == (coords.shape[0], 32)
        base = coords[:, 1:] * 16 + (feats[:, :3] > 0).int()
        children = torch.cat([base + offset for offset in (0, 5, 9, 12, 14)])      # merge more on a coarser grid
        return torch.cat([torch.zeros(children.shape[0], 1, dtype=torch.int32), children.int()], dim=1)

    def decode_shape(decoder: Any, feats: Any, coords: Any, res: int) -> tuple:
        CURRENT.tap("decode_shape", res=res, on_card=on_card(), lean=getattr(decoder, "lean", False),
                    chunk=getattr(decoder, "chunk_voxels", None))
        assert decoder.name == "shape_dec" and coords.dtype == torch.int32
        vertices = torch.cat([coords[:, 1:].float() / (res // 16) - 0.5 + decoder.weight, feats[:, :3] * 0.01])
        faces = torch.arange(coords.shape[0] // 3 * 3, dtype=torch.int32).reshape(-1, 3)
        return types.SimpleNamespace(vertices=vertices, faces=faces), [feats[:, i:i + 8] > 0 for i in range(4)]

    def decode_texture(decoder: Any, feats: Any, coords: Any, subs: list) -> tuple:
        CURRENT.tap("decode_texture", on_card=on_card(), chunk=getattr(decoder, "chunk_voxels", None),
                    lean=getattr(decoder, "lean", False))
        assert decoder.name == "tex_dec" and len(subs) == 4 and subs[0].dtype == torch.bool
        attrs = torch.sigmoid(feats[:, :6]) * (0.5 + 0.5 * subs[0][:, :6].float()) + decoder.weight * 0.001
        return coords[:, 1:].contiguous(), attrs

    def fill_holes(mesh: Any) -> None:
        CURRENT.tap("fill_holes", on_card=on_card())
        mesh.vertices = torch.cat([mesh.vertices, mesh.vertices.mean(0, keepdim=True)])

    decode.upsample, decode.decode_shape, decode.decode_texture = upsample, decode_shape, decode_texture
    decode.fill_holes = fill_holes
    return {"proj_cond": proj_cond, "decode": decode}


def install_fakes() -> None:
    """Put the stand-in modules where the parts import them from; refuse to hide real ones."""
    import importlib.util

    import pixal3d.pipelines as pipelines

    for name, module in fake_modules().items():
        if importlib.util.find_spec(f"pixal3d.pipelines.{name}") is not None:
            print(f"[fake] note: this worktree has its own pipelines/{name}.py; the stand-in is used all the same")
        sys.modules[f"pixal3d.pipelines.{name}"] = module
        setattr(pipelines, name, module)
    install_hi3d_fakes()
    install_direct3d_fakes()


HI3D_NETWORKS = ("hi3d_dino", "hi3d_clip", "hi3d_t512", "hi3d_t1024", "hi3d_vae", "shape_enc")


def install_hi3d_fakes() -> None:
    """Stand-ins for Hi3D's model calls (staged/hi3d.py: its registration, conditioning, voxelizer, sampler, decoder
    and TRELLIS.2's encoder), with the arithmetic chosen as the other fakes': the wrong prop's tensor, network or
    generator state gives other numbers. The coarse mesh, the frames and the guide tables stay the real ones."""
    import numpy as np
    import torch
    from pixal3d.staged import hi3d, refine

    def register(loader: Any, paths: Any) -> None:
        for name in HI3D_NETWORKS:
            loader.register_builder(name, lambda device, name=name: make_net(name))

    def condition(dino: Any, clip: Any, picture: Any) -> Any:
        CURRENT.tap("hi3d_condition", mode=picture.mode)
        assert dino.name == "hi3d_dino" and clip.name == "hi3d_clip" and picture.mode == "RGBA"
        return torch.full((1, 5, 4), float(np.asarray(picture)[..., :3].mean()) / 255) + dino.weight + clip.weight

    def voxelize(vertices: Any, faces: Any, structure: int, budget: int, device: Any) -> tuple:
        v = torch.as_tensor(vertices, dtype=torch.float64)
        low, high = v.min(0).values, v.max(0).values
        center, scale = (low + high) / 2, (structure - 6) / float((high - low).max())
        grid = ((v - center) * scale + structure / 2).floor().clamp(0, structure - 1).int()
        return torch.unique(grid, dim=0), {"center": center, "scale": scale, "res": structure}

    def sample(transformer: Any, steps: Any, tokens: Any, coords: Any, index: int, total: int, generator: Any,
               device: Any, tick: Any, kv_cache: bool = False, count: int = 0) -> tuple:
        CURRENT.tap("hi3d_sample", index=index, total=total, tokens=coords.shape[0], kv_cache=kv_cache, count=count)
        assert transformer.name == hi3d.TRANSFORMERS[index] and steps == "fake hi3d scheduler"
        feats = torch.randn(coords.shape[0], 32, generator=generator) * 0.1 + tokens.float().mean() \
            + transformer.weight + index
        for step in range(3):
            tick(step + 1, 3)
        rows = torch.cat([torch.zeros(coords.shape[0], 1, dtype=torch.int32), coords.int()], dim=1)
        return rows, feats.float()

    def decode(vae: Any, coords: Any, feats: Any, index: int, device: Any, budget_mib: float) -> tuple:
        CURRENT.tap("hi3d_decode", index=index, budget_mib=budget_mib)
        assert vae.name == "hi3d_vae" and budget_mib > 0
        corners = coords[:, 1:].double() * 8 + feats[:, :3].double().clamp(-1, 1)
        faces = np.arange(corners.shape[0] // 3 * 3, dtype=np.int64).reshape(-1, 3)
        return (corners / 100).numpy(), faces, torch.diag(torch.tensor([0.01, 0.01, 0.01, 1.0], dtype=torch.float64))

    def dual_grid(vertices: Any, faces: Any, resolution: int) -> tuple:
        # o_voxel and cumesh read the buffers as rows: a strided mesh reaches them as garbage
        assert vertices.is_contiguous() and faces.is_contiguous(), "the mesh is not laid out in rows"
        fine = torch.unique(((vertices.float().clamp(-0.5, 0.4999) + 0.5) * resolution).floor().int(), dim=0)
        return fine, (fine.float() + 0.5) / resolution, torch.zeros(fine.shape[0], 3, dtype=torch.bool)

    def surface_count(vertices: Any, faces: Any, resolution: int, device: Any) -> tuple:
        # the GPU count stands in for the dual grid's figures: here exactly the fake grid's
        CURRENT.tap("hi3d_surface_count", resolution=resolution)
        fine = dual_grid(torch.as_tensor(np.ascontiguousarray(vertices)), torch.as_tensor(np.ascontiguousarray(faces)),
                         resolution)[0]
        return int(fine.shape[0]), refine._tokens(fine, resolution)

    def encode_mesh(encoder: Any, fine: Any, dual: Any, intersected: Any, resolution: int, device: Any) -> Any:
        from pixal3d.modules.sparse import SparseTensor

        CURRENT.tap("encode_mesh", resolution=resolution, voxels=fine.shape[0])
        assert encoder.name == "shape_enc"
        coarse, inverse = torch.unique(fine.long() >> 4, dim=0, return_inverse=True)
        offsets = (dual * resolution - fine).float().repeat(1, 11)[:, :32]
        feats = torch.zeros(coarse.shape[0], 32).index_add_(0, inverse, offsets) + encoder.weight
        rows = torch.cat([torch.zeros(coarse.shape[0], 1, dtype=torch.int32), coarse.int()], dim=1)
        return SparseTensor(feats=feats, coords=rows)

    hi3d.register, hi3d.scheduler = register, lambda paths: "fake hi3d scheduler"
    hi3d.condition, hi3d.voxelize, hi3d.sample, hi3d.decode = condition, voxelize, sample, decode
    refine.dual_grid, refine.encode_mesh, refine.surface_count = dual_grid, encode_mesh, surface_count


D3D_NETWORKS = ("d3d_dino", "d3d_t512", "d3d_t1024", "d3d_t1536", "shape_enc")


def install_direct3d_fakes() -> None:
    """Stand-ins for Direct3D-V3's model calls (staged/direct3d.py: its registration, voxelizer, picture encoder,
    sampler and marching cubes), with the arithmetic chosen as the other fakes': the wrong prop's tensor, network,
    picture size or generator state gives other numbers. The plan, the frames and the hand-over stay the real ones."""
    import numpy as np
    import torch
    from pixal3d.staged import direct3d, direct3d_memory as memory

    def register(loader: Any, paths: Any) -> dict:
        on_disk = CURRENT.d3d_on_disk
        for name in D3D_NETWORKS:
            if not name.startswith("d3d_t") or int(name[5:]) in on_disk:
                loader.register_builder(name, lambda device, name=name: make_net(name))
        return {stage: {"resolution": stage, "image_size": stage, "mc_threshold": 0.0,
                        "denoiser": {"patch_size": 8}, "sampling": {"steps": 3}} for stage in on_disk}

    def tokens(vertices: Any, faces: Any, stage: int, config: dict) -> tuple:
        low, high = vertices.min(0).values, vertices.max(0).values
        center, factor = (low + high) / 2, torch.as_tensor(0.95 / float((high - low).max()))
        cells = torch.unique((((vertices - center) * factor + 0.5) * (stage // 64)).floor().long(), dim=0)
        cells = torch.cat([cells + torch.tensor([0, 0, 64 * copy]) for copy in range(stage // 512)])
        CURRENT.tap("d3d_tokens", stage=stage, count=cells.shape[0])
        return torch.cat([torch.zeros(cells.shape[0], 1, dtype=torch.long), cells], dim=1), center, factor

    def condition(encoder: Any, picture: Any, sizes: list) -> dict:
        CURRENT.tap("d3d_condition", sizes=tuple(sizes), mode=picture.mode)
        assert encoder.name == "d3d_dino" and picture.mode == "RGBA"
        mean = float(np.asarray(picture)[..., :3].mean()) / 255
        return {f"c{size}": torch.full((1, 3, 4), mean + size / 1000) + encoder.weight for size in sizes}

    def sample(denoiser: Any, coords: Any, context: Any, generator: Any, stage: int, config: dict,
               tick: Any, *, exact: bool) -> Any:
        CURRENT.tap("d3d_sample", stage=stage, tokens=coords.shape[0], rows=denoiser.lean_rows,
                    sampling=dict(config["sampling"]))
        CURRENT.tap("d3d_exact", exact=exact)
        assert denoiser.name == direct3d.NETWORKS[stage] and config["image_size"] == stage
        sdf = torch.randn(coords.shape[0], 8, generator=generator) * 0.1 + float(context.mean()) + denoiser.weight
        for step in range(3):
            tick(step + 1, 3)
        return sdf

    def extract(sdf: Any, coords: Any, stage: int, config: dict, tables: str | None = None) -> tuple:
        CURRENT.tap("d3d_extract", stage=stage, tables=tables,
                    beside=direct3d.NETWORKS[stage] in CURRENT.loader.loaded())
        if CURRENT.surface_ooms.get(stage):
            CURRENT.surface_ooms[stage] -= 1
            raise torch.OutOfMemoryError("out of memory (injected into the surface)")
        points = (coords[:, 1:].double() % 64 + sdf[:, :3].double().clamp(-0.4, 0.4) + 0.5) / (stage // 64) - 0.5
        return points.float(), torch.arange(points.shape[0] // 3 * 3).reshape(-1, 3)

    direct3d.register, direct3d.tokens, direct3d.condition = register, tokens, condition
    direct3d.sample, direct3d.extract = sample, extract
    memory.largest_window = lambda coords, config: coords.shape[0] // 2
    memory.host_bytes = lambda config, count: count * 24 * 1024


def make_net(name: str) -> Any:
    """A stand-in network: one weight derived from its name, so that the wrong network gives other numbers."""
    import torch

    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.name = name
            self.weight = torch.nn.Parameter(torch.full((1,), (zlib.crc32(name.encode()) % 1000) / 1000.0),
                                             requires_grad=False)
            if name.startswith("ss_flow"):
                self.resolution, self.in_channels = 16, 8
            elif "_flow" in name:
                self.in_channels = 64 if name.startswith("tex_flow") else 32

        def forward(self, x: Any) -> Any:
            if name == "ss_dec":            # logits at 64^3 with exactly 40 of the 16^3 cells above zero
                plane = x[:, :1].float()
                threshold = plane.flatten().kthvalue(plane.numel() - 40).values
                return torch.nn.functional.interpolate(plane - threshold, scale_factor=4, mode="nearest")
            if name == "rembg":
                CURRENT.tap("matte")
                assert x.mode == "RGB"
                image = x.convert("RGBA")
                image.putalpha(200)
                return image
            raise AssertionError(f"the network {name} is not called directly")

    return Net()


class FakeSampler:
    """A dozen steps of arithmetic in place of a denoiser. The result depends on the noise, the conditioning,
    the network and the settings."""

    def __init__(self, stage: str):
        self.stage = stage

    def sample(self, model: Any, noise: Any, cond: Any = None, neg_cond: Any = None, steps: int = 50,
               rescale_t: float = 1.0, guidance_strength: float = 3.0, guidance_rescale: float = 0.0,
               guidance_interval: tuple = (0.0, 1.0), verbose: bool = True, tqdm_desc: str = "Sampling",
               keep_trajectory: bool = True, step_callback: Any = None, **kwargs: Any) -> Any:
        import torch

        concat = kwargs.pop("concat_cond", None)
        assert not kwargs, f"arguments that would reach the model: {sorted(kwargs)}"
        sparse = not torch.is_tensor(noise)
        proj = cond["proj"].feats if sparse else cond["proj"]
        CURRENT.log.append(("sample", self.stage, model.name, CURRENT.now, {
            "steps": steps, "guidance_strength": guidance_strength, "guidance_rescale": guidance_rescale,
            "rescale_t": rescale_t, "guidance_interval": tuple(guidance_interval), "negative": neg_cond is not None,
            "verbose": verbose, "keep_trajectory": keep_trajectory, "dtype": str(proj.dtype),
            "global_dtype": str(cond["global"].dtype), "tokens": proj.shape[0] if sparse else proj.shape[1],
            "noise": (noise.feats if sparse else noise).clone(), "coords": noise.coords.clone() if sparse else None,
            "concat": None if concat is None else concat.feats.clone()}))
        made = CURRENT.log[-1][4]
        if neg_cond is not None:
            zero = neg_cond["proj"].feats if sparse else neg_cond["proj"]
            assert zero.shape == proj.shape and zero.dtype == proj.dtype and not zero.any()
        gain = float(model.weight) + 0.01 * guidance_strength + 0.001 * rescale_t + 0.0001 * guidance_rescale
        x = noise
        for index in range(steps):
            if sparse:
                assert cond["proj"].coords.shape == x.coords.shape
                width = x.feats.shape[1]
                push = proj.float()[:, :width] * 0.05 + cond["global"].float().mean() * 0.01
                if concat is not None:
                    push = push + concat.feats[:, :width] * 0.02
                x = x.replace(feats=x.feats * 0.9 + push + gain * 0.01)
            else:
                field = proj.float().reshape(1, 1, 16, 16, 16, -1)[..., 0]
                x = x * 0.9 + field * 0.5 + cond["global"].float().mean() * 0.01 + gain * 0.01
            if step_callback is not None:
                step_callback(index + 1, steps)
        made["samples"] = (x.feats if sparse else x).clone()
        return types.SimpleNamespace(samples=x, pred_x_t=[], pred_x_0=[])


class FakeLoader:
    """NetworkLoader's contract (specification 1.2) with nothing behind it. Refuses what the real one could not
    do or what would waste the card: a load or a drop while an exception is being handled, a network dropped
    while somebody else still refers to it, two flow networks at once."""

    def __init__(self, world: "World", device: str = "cuda", *, prefetch: str = "cache",
                 max_vram_mib: int | None = None, safety_mib: int = 300, on_event: Any = None):
        self.world, self.device, self.on_event = world, device, on_event
        self.made = {"device": device, "prefetch": prefetch, "max_vram_mib": max_vram_mib}
        self.checkpoints: dict[str, Path] = {}
        self.builders: dict[str, tuple] = {}
        self.modules: dict[str, Any] = {}
        self.cap: tuple | None = None
        self.closed = False
        world.loader = self

    def _log(self, *entry: Any) -> None:
        self.world.log.append((*entry, self.world.now))

    def register_checkpoint(self, name: str, ckpt: Path, convert=None) -> None:
        self.checkpoints[name] = Path(ckpt)

    def register_builder(self, name: str, build: Any, file: Path | None = None) -> None:
        self.builders[name] = (build, file)

    def load(self, name: str, cancelled: Any = None) -> Any:
        from pixal3d.staged.types import Cancelled

        assert sys.exc_info()[0] is None, "a network is loaded while an exception is being handled"
        assert name in self.checkpoints or name in self.builders, f"{name} was never registered"
        assert name not in self.modules, f"{name} is loaded twice"
        self._log("load", name)
        if cancelled is not None and cancelled():
            raise Cancelled()
        pending = self.world.fail_load.get(name)
        if pending:
            raise pending.pop(0)
        if self.on_event is not None:
            self.on_event({"kind": "net_load", "name": name, "bytes_read": 0, "bytes": 1})
        module = self.builders[name][0](self.device) if name in self.builders else make_net(name)
        self.modules[name] = module
        self.world.ram_room -= self.world.load_ram.get(name, 0)
        flows = [loaded for loaded in self.modules if "_flow." in loaded]
        assert len(flows) <= 1, f"two flow networks on the card: {flows}"
        if self.on_event is not None:
            self.on_event({"kind": "net_ready", "name": name, "seconds": 0.0, "bytes": 1})
        return module

    def get(self, name: str) -> Any:
        return self.modules.get(name)

    def drop(self, *names: str) -> None:
        assert sys.exc_info()[0] is None, "a network is dropped while an exception is being handled"
        for name in names:
            assert name in self.modules, f"{name} is dropped but not loaded"
            module = self.modules.pop(name)
            gc.collect()
            assert sys.getrefcount(module) <= 2, f"{name} is dropped while something else still refers to it"
            self.world.ram_room += self.world.load_ram.get(name, 0)
            self._log("drop", name)
            if self.on_event is not None:
                self.on_event({"kind": "net_drop", "name": name})

    def drop_all(self) -> None:
        self._log("drop_all")
        self.drop(*list(self.modules))

    def trim(self) -> None:
        assert sys.exc_info()[0] is None, "the cache is trimmed while an exception is being handled"
        self._log("trim")

    def set_cap(self, native_reserve_mib: int = 200, safety_mib: int | None = None) -> int:
        self.cap = (native_reserve_mib, safety_mib)
        self._log("set_cap", native_reserve_mib, safety_mib)
        return self.world.limit

    def clear_cap(self) -> None:
        self.cap = None
        self._log("clear_cap")

    def capped(self) -> bool:
        return self.cap is not None

    def headroom_mib(self) -> int | None:
        return self.world.headroom

    def loaded(self) -> list[str]:
        return list(self.modules)

    def size_mib(self, name: str) -> int | None:
        return self.world.sizes.get(name.split(".")[0], 1) if name in self.modules else None

    def stats(self) -> dict:
        return {"pinned_bytes": 0, "cap_mib": self.world.limit if self.cap else None, "loads": []}

    def prefetch(self, name: str | None, *more: str) -> None:
        for each in (name, *more):
            assert each is None or each in self.checkpoints or each in self.builders, f"{each} was never registered"
            self._log("prefetch", each)

    def close(self) -> None:
        self.closed = True


class RecordedLoader:
    """--real-loader: the worktree's own NetworkLoader (loader.py, on the CPU) behind the fake world's log. Its
    bookkeeping, events and read-ahead are the real ones; the networks are the stand-ins (a checkpoint is
    registered as a builder of one), and the cap is the fake world's, since a CPU has none."""

    def __init__(self, world: "World", device: str = "cuda", **options: Any):
        from pixal3d.staged.loader import NetworkLoader

        self.world, self.device = world, device
        self.made = {"device": device, "prefetch": options.get("prefetch"), "max_vram_mib": options.get("max_vram_mib")}
        self.real = NetworkLoader(device, **options)
        self.checkpoints: dict[str, Path] = {}
        self.builders: dict[str, tuple] = {}
        self.cap: tuple | None = None
        self.closed = False
        world.loader = self

    def _log(self, *entry: Any) -> None:
        self.world.log.append((*entry, self.world.now))

    @property
    def modules(self) -> dict[str, Any]:
        return {name: self.real.get(name) for name in self.real.loaded()}

    def register_checkpoint(self, name: str, ckpt: Path, convert=None) -> None:
        self.checkpoints[name] = Path(ckpt)
        self.real.register_builder(name, lambda device, name=name: make_net(name))

    def register_builder(self, name: str, build: Any, file: Path | None = None) -> None:
        self.builders[name] = (build, file)
        self.real.register_builder(name, build, file)

    def load(self, name: str, cancelled: Any = None) -> Any:
        assert sys.exc_info()[0] is None, "a network is loaded while an exception is being handled"
        assert self.real.get(name) is None, f"{name} is loaded twice"
        self._log("load", name)
        pending = self.world.fail_load.get(name)
        if pending and not (cancelled is not None and cancelled()):
            raise pending.pop(0)
        module = self.real.load(name, cancelled)
        self.world.ram_room -= self.world.load_ram.get(name, 0)
        flows = [loaded for loaded in self.real.loaded() if "_flow." in loaded]
        assert len(flows) <= 1, f"two flow networks on the card: {flows}"
        return module

    def get(self, name: str) -> Any:
        return self.real.get(name)

    def drop(self, *names: str) -> None:
        assert sys.exc_info()[0] is None, "a network is dropped while an exception is being handled"
        for name in names:
            assert self.real.get(name) is not None, f"{name} is dropped but not loaded"
            self._log("drop", name)
        self.real.drop(*names)
        self.world.ram_room += sum(self.world.load_ram.get(name, 0) for name in names)

    def drop_all(self) -> None:
        self._log("drop_all")
        self.drop(*self.real.loaded())

    def trim(self) -> None:
        assert sys.exc_info()[0] is None, "the cache is trimmed while an exception is being handled"
        self._log("trim")
        self.real.trim()

    def set_cap(self, native_reserve_mib: int = 200, safety_mib: int | None = None) -> int:
        self.cap = (native_reserve_mib, safety_mib)
        self._log("set_cap", native_reserve_mib, safety_mib)
        self.real.set_cap(native_reserve_mib, safety_mib)
        return self.world.limit

    def clear_cap(self) -> None:
        self.cap = None
        self._log("clear_cap")
        self.real.clear_cap()

    def capped(self) -> bool:
        return self.cap is not None

    def loaded(self) -> list[str]:
        return self.real.loaded()

    def size_mib(self, name: str) -> int | None:
        return self.real.size_mib(name)

    def stats(self) -> dict:
        return self.real.stats()

    def prefetch(self, name: str | None, *more: str) -> None:
        self._log("prefetch", name)
        for each in more:
            self._log("prefetch", each)
        self.real.prefetch(name, *more)

    def close(self) -> None:
        self.closed = True
        self.real.close()


class FakeStore:
    """PropStore's contract (specification 1.3) in a dict. Stricter than the real one may be: a key that is not
    there cannot be read, wanted or discarded, a large item cannot be put twice, a closed prop cannot be touched.
    Checkpoints lie in world.disk, which outlives the engine as the work folder outlives a process."""

    def __init__(self, world: "World", work_dir: Path, device: str = "cuda", *, ram_mib: int | None = 768,
                 slots: int = 2, slot_mib: int | None = 256, on_event: Any = None):
        self.world, self.device = world, device
        self.made = {"work_dir": Path(work_dir), "device": device, "ram_mib": ram_mib, "slots": slots,
                     "slot_mib": slot_mib}
        self.props: dict[str, dict] = {}
        self.begun = self.closed = False
        world.store = self

    def _log(self, *entry: Any) -> None:
        self.world.log.append(("store", *entry, self.world.now))

    def _prop(self, prop_id: str) -> dict:
        assert self.begun and not self.closed, "the store is used before begin() or after close()"
        assert prop_id in self.props, f"prop {prop_id} is not open"
        return self.props[prop_id]

    def begin(self, keep: dict[str, str]) -> dict[str, dict]:
        assert not self.begun
        self.begun = True
        disk = self.world.disk
        for prop_id in list(disk):
            if keep.get(prop_id) != disk[prop_id]["request_hash"]:
                del disk[prop_id]
        self._log("begin", dict(keep))
        return {prop_id: {"tensors": dict(entry["tensors"]), "notes": copy.deepcopy(entry["notes"])}
                for prop_id, entry in disk.items()}

    def open_prop(self, prop_id: str) -> None:
        assert self.begun and prop_id not in self.props
        self.props[prop_id] = {}

    def put_small(self, prop_id: str, key: str, value: Any) -> None:
        self._prop(prop_id)[key] = value
        self.world.puts.setdefault(prop_id, {})[key] = copy.deepcopy(value)
        self._log("put_small", prop_id, key)

    def get_small(self, prop_id: str, key: str) -> Any:
        return self._prop(prop_id)[key]

    def put_device(self, prop_id: str, key: str, tensors: dict) -> None:
        assert key not in self._prop(prop_id), f"{key} of {prop_id} is put twice without a discard"
        held = {name: value.detach().cpu().clone() for name, value in tensors.items()}
        self.props[prop_id][key] = held
        self.world.puts.setdefault(prop_id, {})[key] = held
        self._log("put_device", prop_id, key)

    def want(self, prop_id: str, key: str) -> None:
        assert key in self._prop(prop_id), f"{key} of {prop_id} is wanted but not there"
        self._log("want", prop_id, key)

    def pump(self, upload: bool = True) -> None:
        self._log("pump", upload)

    def take(self, prop_id: str, key: str) -> dict:
        self._log("take", prop_id, key)
        taken = {name: value.to(self.device).clone() for name, value in self._prop(prop_id)[key].items()}
        self.world.taken.append((self.world.now, key, [weakref.ref(value) for value in taken.values()]))
        return taken

    def get_large(self, prop_id: str, key: str) -> dict:
        self._log("get_large", prop_id, key)
        return dict(self._prop(prop_id)[key])          # the store's own tensors, as the real one hands them out

    def discard(self, prop_id: str, *keys: str) -> None:
        for key in keys:
            assert key in self._prop(prop_id), f"{key} of {prop_id} is discarded but not there"
            del self.props[prop_id][key]
            self._log("discard", prop_id, key)

    def checkpoint(self, prop_id: str, request_hash: str, tensors: dict, notes: dict) -> None:
        self._prop(prop_id)
        assert request_hash and all(value.device.type == "cpu" for value in tensors.values())
        self.world.disk[prop_id] = {"request_hash": request_hash, "notes": copy.deepcopy(notes),
                                    "tensors": {name: value.clone() for name, value in tensors.items()}}
        self._log("checkpoint", prop_id, sorted(tensors))

    def close_prop(self, prop_id: str) -> None:
        assert sys.exc_info()[0] is None, "a prop is closed while an exception is being handled"
        self._prop(prop_id)
        del self.props[prop_id]
        self.world.disk.pop(prop_id, None)
        self._log("close_prop", prop_id)

    def flush(self) -> None:
        self._log("flush")

    def close(self) -> None:
        self.closed = True

    def stats(self) -> dict:
        return {}

    def pinned_room(self) -> int:
        return self.world.ram_room

    def pinned_limit(self, aside: int = 0, beside: int = 0) -> tuple[int, bool]:
        return self.world.ram_room - aside - beside, self.world.ram_own

    def slots_due(self) -> int:
        return self.world.slots_due

    def lend_pinned(self, nbytes: int) -> Any:
        import torch

        assert 0 < nbytes, nbytes
        if nbytes > self.world.ram_room:            # as PropStore.lend_pinned: the part's ladder takes it
            raise torch.OutOfMemoryError(f"out of memory: {nbytes} bytes of page-locked RAM asked for, "
                                         f"{self.world.ram_room} to spare")
        self._log("lend_pinned", nbytes)
        return torch.empty(min(nbytes, 64), dtype=torch.uint8).as_strided((nbytes,), (0,))

    def give_back(self, buffer: Any) -> None:
        self._log("give_back", buffer.numel())


class RecordedStore:
    """--real-store: the worktree's own PropStore (store.py; on the CPU, its files in the scratch folder) behind
    the fake world's log, so that the same tests run against it. Checkpoints are then real files, and a "process"
    that died leaves them in the work folder."""

    def __init__(self, world: "World", work_dir: Path, device: str = "cuda", **options: Any):
        from pixal3d.staged.store import PropStore

        self.world, self.device = world, device
        self.made = {"work_dir": Path(work_dir), "device": device,
                     **{name: options.get(name) for name in ("ram_mib", "slots", "slot_mib")}}
        self.real = PropStore(work_dir, device, **options)
        self.props: dict[str, dict] = {}        # prop id -> the keys it holds (a shadow of the store's own)
        self.closed = False
        world.store = self

    def _log(self, *entry: Any) -> None:
        self.world.log.append(("store", *entry, self.world.now))

    def begin(self, keep: dict[str, str]) -> dict[str, dict]:
        found = self.real.begin(keep)
        self._log("begin", dict(keep))
        return found

    def open_prop(self, prop_id: str) -> None:
        self.real.open_prop(prop_id)
        self.props[prop_id] = {}

    def put_small(self, prop_id: str, key: str, value: Any) -> None:
        self.real.put_small(prop_id, key, value)
        self.props[prop_id][key] = value
        self.world.puts.setdefault(prop_id, {})[key] = copy.deepcopy(value)
        self._log("put_small", prop_id, key)

    def get_small(self, prop_id: str, key: str) -> Any:
        return self.real.get_small(prop_id, key)

    def put_device(self, prop_id: str, key: str, tensors: dict) -> None:
        self.real.put_device(prop_id, key, tensors)
        held = {name: value.detach().cpu().clone() for name, value in tensors.items()}
        self.props[prop_id][key] = held
        self.world.puts.setdefault(prop_id, {})[key] = held
        self._log("put_device", prop_id, key)

    def want(self, prop_id: str, key: str) -> None:
        self.real.want(prop_id, key)
        self._log("want", prop_id, key)

    def pump(self, upload: bool = True) -> None:
        self.real.pump(upload)
        self._log("pump", upload)

    def take(self, prop_id: str, key: str) -> dict:
        self._log("take", prop_id, key)
        taken = self.real.take(prop_id, key)
        self.world.taken.append((self.world.now, key, [weakref.ref(value) for value in taken.values()]))
        return taken

    def get_large(self, prop_id: str, key: str) -> dict:
        self._log("get_large", prop_id, key)
        return self.real.get_large(prop_id, key)

    def discard(self, prop_id: str, *keys: str) -> None:
        self.real.discard(prop_id, *keys)
        for key in keys:
            self.props[prop_id].pop(key)
            self._log("discard", prop_id, key)

    def checkpoint(self, prop_id: str, request_hash: str, tensors: dict, notes: dict) -> None:
        self.real.checkpoint(prop_id, request_hash, tensors, notes)
        self._log("checkpoint", prop_id, sorted(tensors))

    def close_prop(self, prop_id: str) -> None:
        self.real.close_prop(prop_id)
        self.props.pop(prop_id)
        self._log("close_prop", prop_id)

    def flush(self) -> None:
        self.real.flush()
        self._log("flush")

    def close(self) -> None:
        self.real.close()
        self.closed = True

    def stats(self) -> dict:
        return self.real.stats()

    def pinned_room(self) -> int:
        return self.pinned_limit()[0]

    def pinned_limit(self, aside: int = 0, beside: int = 0) -> tuple[int, bool]:
        room, own = self.real.pinned_limit(aside, beside)
        world_room = self.world.ram_room - aside - beside
        return (room, own) if room < world_room else (world_room, self.world.ram_own)

    def slots_due(self) -> int:
        return self.world.slots_due

    def lend_pinned(self, nbytes: int) -> Any:
        self._log("lend_pinned", nbytes)
        return self.real.lend_pinned(nbytes)

    def give_back(self, buffer: Any) -> None:
        self._log("give_back", buffer.numel())
        self.real.give_back(buffer)


class FakeHooks:
    """The caller's side: pictures made from the request's payload, a camera read off the picture, a bundle of
    small tensors, and a `finish` that keeps the decoded mesh."""

    def __init__(self, world: "World"):
        self.world = world
        self.retries = 0

    def prepare(self, req: Any, matte: Callable[[Any], Any]) -> Any:
        from PIL import Image
        from pixal3d.staged.types import Prepared, PropFailed

        self.world.tap("prepare", prop=req.id)
        spec = req.payload
        if spec.get("bad"):
            raise PropFailed("This slice is empty.", "input")
        images = []
        for view in range(spec["views"]):
            red, green, blue = spec["color"]
            image = Image.new("RGB", (64, 64), (red, green, (blue + 40 * view) % 256))
            image.putpixel((view, view), (255, 255, 255))
            image = image.convert("RGBA") if spec.get("own_alpha") else matte(image)
            images.append(image if req.multi else image.convert("RGB"))
            if view == 0:
                cutout = image
        refined = getattr(req, "refine_passes", 0) or getattr(req, "geometry", "pixal3d") == "direct3d"
        mesh = (spec.get("mesh") or given_mesh(req)) if refined else None
        if getattr(req, "geometry", "pixal3d") != "pixal3d" and not req.multi:
            return Prepared(images, {}, cutout=cutout, mesh=mesh)
        return Prepared(images, {"azimuths": [0, 90, 180, 270][:spec["views"]]} if req.multi else {}, cutout=cutout,
                        mesh=mesh)

    def camera(self, req: Any, image: Any, moge: Any) -> dict:
        self.world.tap("camera", prop=req.id)
        assert moge.name == "moge" and not req.multi
        red, green, _ = image.getpixel((5, 5))
        return {"camera_angle_x": 0.5 + red / 1000, "distance": 1.25 + green / 1000, "mesh_scale": 1.0}

    def bundle(self, req: Any, images: list, meta: dict) -> dict:
        import numpy as np
        import torch

        self.world.tap("bundle", prop=req.id)
        assert req.multi and len(images) == len(meta["azimuths"]) and all(i.mode == "RGBA" for i in images)

        def cond(image: Any, size: int) -> Any:
            array = np.array(image.convert("RGB").resize((size // 64, size // 64))).astype(np.float32) / 255
            return torch.from_numpy(array).permute(2, 0, 1)

        count = len(images)
        angles = torch.tensor(meta["azimuths"], dtype=torch.float32)
        return {"images": {size: torch.stack([cond(image, size) for image in images])[None] for size in (512, 1024)},
                "camera_angle_x": torch.full((1, count), 0.349), "camera_distance": torch.full((1, count), 3.119),
                "transform_matrix": (torch.eye(4)[None, None] * (1 + angles / 360).reshape(1, count, 1, 1)),
                "mesh_scale": 1.0}

    @contextlib.contextmanager
    def prop_scope(self, req: Any, part: str) -> Iterator[dict]:
        assert part == "ss"
        self.retries = 0
        notes: dict = {}
        yield notes
        notes.update(ss_retries=self.retries, ss_blocked=False)

    def finish(self, req: Any, mesh: Any, notes: dict) -> dict:
        self.world.tap("finish", prop=req.id, mesh=mesh)
        assert all(getattr(mesh, name).is_contiguous() for name in ("vertices", "faces", "coords", "attrs")
                   if getattr(mesh, name) is not None), "the decoded mesh reaches the hook's native code laid out other than in rows"
        self.world.finished[req.id] = (mesh, copy.deepcopy(notes))
        return {"mode": "multi" if req.multi else "single", "views": req.payload["views"], "warning": None,
                "ss_retries": notes.get("ss_retries", 0)}


class World:
    """One fake installation and what happened in it. `run` builds a new engine each time (a new "process");
    `disk` (the checkpoints) and the tables that make things fail stay."""

    count = 0

    def __init__(self, *, multiview: bool = True):
        World.count += 1
        self.work = SCRATCH / f"work-{World.count}"         # the batch's work folder: one per world
        self.pipeline_dir = pipeline_dir(SCRATCH / ("pipeline" if multiview else "pipeline-sv"), multiview)
        self.log: list[tuple] = []
        self.fail_step: dict[tuple, list] = {}      # (part, prop id, step) -> what the next such step events raise
        self.fail_load: dict[str, list] = {}        # network -> what its next loads raise
        self.taps: dict[str, list] = {}             # name -> functions the fakes call (with keyword arguments)
        self.redraws: dict[str, int] = {}           # prop id -> draws of the sparse structure the guard rejects
        self.cancel_at: tuple | None = None         # (part, prop id, step): ask for a cancel at that step event
        self.cancel = False
        self.limit = 6068                           # what the loader's set_cap answers (MiB)
        self.ram_room = 1 << 40                     # what the store's pinned_room answers (bytes)
        self.ram_own = False                        # pinned_limit: the process's own share bound ram_room
        self.slots_due = 0                          # the store's slots still to be made (bytes)
        self.load_ram: dict[str, int] = {}          # network -> bytes of ram_room its load takes (its drop gives back)
        self.surface_ooms: dict[int, int] = {}      # Direct3D-V3 surfaces (extract) of a stage that run out of memory
        self.d3d_on_disk = (512, 1024, 1536)        # the Direct3D-V3 stages whose files are there (register)
        self.headroom: int | None = None            # what the loader's headroom_mib answers (None: cannot say)
        self.sizes: dict[str, int] = {}             # the fake loader's size_mib of a loaded network, by its name
        #                                             without the kind (".sv" / ".mv"); 1 when not given
        self.disk: dict[str, dict] = {}
        self.puts: dict[str, dict] = {}             # prop id -> {key: the last value put into the store}
        self.finished: dict[str, tuple] = {}        # prop id -> (DecodedMesh, notes) as hooks.finish got them
        self.now: tuple = ("", None)                # (part, prop id) of the running prop-part
        self.taken: list[tuple] = []                # (prop-part, key, weak references) of what store.take handed out
        self.held: list[tuple] = []                 # taken tensors still alive when another prop-part started
        self.loader: Any = None
        self.store: Any = None
        self.engine: Any = None
        self.hooks: Any = None
        self.results: dict[str, dict] = {}

    def tap(self, name: str, **info: Any) -> None:
        for fn in self.taps.get(name, ()):
            fn(**info)

    def on_event(self, event: Any) -> None:
        self.log.append(("event", event.kind, event.part, event.prop_id, event.step, event.total, event.detail))
        if event.kind in ("prop_start", "prop_rest", "prop_done", "prop_failed"):
            self._released()
        if event.kind == "prop_start":
            self.now = (event.part, event.prop_id)
        if event.kind == "step":
            where = (event.part, event.prop_id, event.step)
            self.tap("step", where=where)
            if self.cancel_at == where:
                self.cancel = True
            if self.fail_step.get(where):
                raise self.fail_step[where].pop(0)

    def _released(self) -> None:
        """What a part took from the store lives until its prop-part is over, and not longer: when a prop-part
        starts or has ended, nothing taken before may still be referenced."""
        def alive() -> list[tuple]:
            return [(where, key) for where, key, references in self.taken
                    if any(reference() is not None for reference in references)]

        if alive():
            gc.collect()
        self.held += alive()
        self.taken = []

    def build(self, *, check_rng: bool = False, option_waves: int | None = None, guard: bool = True,
              store_ram_mib: int | None = None, spill: bool = False, hooks: type | None = None,
              paired: bool | None = None, hi3d: bool = False, direct3d: bool = False) -> Any:
        """`paired`: EngineOptions.paired_finish (each prop's finish right after its texture); None: the engine's
        own default. The tests of the parts' order pass False, since they spell out every part for all props."""
        from pixal3d.staged import EngineOptions, StagedEngine

        global CURRENT
        CURRENT = self
        self.hooks = (hooks or FakeHooks)(self)
        chosen = {} if paired is None else {"paired_finish": paired}
        if hi3d:
            chosen["hi3d"] = "fake Hi3D paths"
        if direct3d:
            chosen["direct3d"] = "fake Direct3D-V3 paths"
        options = EngineOptions(pipeline_dir=self.pipeline_dir, device="cpu", wave_size=option_waves,
                                check_rng=check_rng, store_ram_mib=store_ram_mib, spill=spill,
                                builders={name: (lambda device, name=name: make_net(name)) for name in SMALL_MODELS},
                                **chosen)
        engine = StagedEngine(options, self.hooks,
                              loader_factory=functools.partial(RecordedLoader if REAL_LOADER else FakeLoader, self),
                              store_factory=functools.partial(RecordedStore if REAL_STORE else FakeStore, self))
        for args in engine.pipeline_args.values():
            args.samplers = {stage: FakeSampler(stage) for stage in args.samplers}
        if guard:
            self._guard(engine)
        self.engine = engine
        return engine

    def _guard(self, engine: Any) -> None:
        """What the launcher's guard does: a wrapper under the engine's own attribute that calls the draw again,
        the third time with other sampler settings."""
        fn = engine.sample_sparse_structure

        def wrapper(cond: Any, resolution: int, num_samples: int = 1, sampler_params: dict | None = None) -> Any:
            base = sampler_params if sampler_params is not None else {}
            rejected = self.redraws.get(self.now[1], 0)
            for attempt in range(1, rejected + 2):
                params = {**base, "steps": 25, "guidance_strength": 5.0} if attempt == 3 else base
                coords = fn(cond, resolution, num_samples, params)
                if attempt <= rejected:
                    self.hooks.retries += 1
            return coords

        engine.sample_sparse_structure = wrapper

    def run(self, requests: list, *, wave_size: int | None = None, resume: bool = False, **build: Any) -> dict:
        engine = self.build(**build)
        self.now = ("", None)
        self.results = engine.run(requests, self.work, on_event=self.on_event,
                                  cancelled=lambda: self.cancel, wave_size=wave_size, resume=resume)
        assert not self.held, f"inputs taken from the store outlived their prop-part: {self.held}"
        left = sorted(path.name for path in self.work.iterdir()) if self.work.is_dir() else []
        assert not left, f"the work folder is not empty after the batch: {left}"
        return self.results

    def checkpoints(self) -> list[str]:
        """The props whose checkpoint lies in the work folder."""
        if REAL_STORE:
            return sorted(path.parent.name for path in self.work.glob("*/final.json"))
        return sorted(self.disk)

    # ---- reading the log ------------------------------------------------------------------------------------------

    def events(self, *kinds: str) -> list[tuple]:
        """(kind, part, prop id, step, total, detail) of the engine's events, all or of the kinds given."""
        return [entry[1:] for entry in self.log if entry[0] == "event" and (not kinds or entry[1] in kinds)]

    def starts(self) -> list[tuple[str, str]]:
        return [(part, prop) for _, part, prop, *_ in self.events("prop_start")]

    def entries(self, *head: Any) -> list[tuple]:
        """The log entries that begin with `head`, e.g. entries("store", "discard") or entries("load")."""
        return [entry for entry in self.log if entry[:len(head)] == head]

    def states(self) -> dict[str, str]:
        return {prop_id: result["state"] for prop_id, result in self.results.items()}

    def signature(self, prop_id: str) -> dict[str, Any]:
        """Every tensor the prop left behind: what the parts stored for it and the decoded mesh."""
        puts = self.puts[prop_id]
        tensors = {f"{key}/{name}": value for key in STORED for name, value in puts[key].items()}
        mesh, _ = self.finished[prop_id]
        tensors.update({f"mesh/{name}": getattr(mesh, name) for name in ("vertices", "faces", "coords", "attrs")})
        return tensors


REQUESTS = {
    "A": dict(seed=11, resolution=1024, multi=False, payload={"color": (200, 30, 40), "views": 1}),
    "B": dict(seed=22, resolution=1536, multi=False, payload={"color": (20, 130, 240), "views": 1, "own_alpha": True}),
    "C": dict(seed=33, resolution=1024, multi=True, payload={"color": (90, 200, 10), "views": 4}),
    "D": dict(seed=44, resolution=1024, multi=True, payload={"color": (250, 250, 100), "views": 2}),
    "E": dict(seed=55, resolution=1024, multi=False, payload={"color": (5, 5, 90), "views": 1}),
    "H": dict(seed=66, resolution=1536, multi=False, geometry="hi3d", payload={"color": (180, 90, 60), "views": 1}),
    "I": dict(seed=77, resolution=1024, multi=False, geometry="hi3d", payload={"color": (60, 180, 90), "views": 1}),
    "M": dict(seed=88, resolution=1024, multi=True, geometry="hi3d", payload={"color": (90, 60, 180), "views": 3}),
    "R": dict(seed=99, resolution=1536, multi=False, geometry="direct3d", refine_stages=(1536,),
              payload={"color": (120, 40, 200), "views": 1}),
    "S": dict(seed=111, resolution=1024, multi=True, geometry="direct3d", refine_stages=(1536,),
              payload={"color": (40, 200, 120), "views": 2}),
}
_alone: dict[str, dict] = {}


def given_mesh(req: Any) -> tuple:
    """The model a refining request is given: a few triangles inside the cube, the request's own (its seed)."""
    import numpy as np

    points = np.random.default_rng(int(req.seed)).uniform(-0.45, 0.45, size=(36, 3)).astype(np.float32)
    return points, np.arange(36, dtype=np.int32).reshape(-1, 3)


def request(name: str, **changes: Any) -> Any:
    from pixal3d.staged import PropRequest

    fields = {"sampler_params": {"ss": {}, "shape": {}, "tex": {}}, **REQUESTS[name[0]], **changes}
    return PropRequest(id=name, **fields)


def requests(names: str, **changes: Any) -> list:
    return [request(name, **changes) for name in names]


def alone(name: str) -> dict[str, Any]:
    """The tensors of prop `name` made by itself in a fresh world: what any batch must reproduce."""
    if name not in _alone:
        world = World()
        world.run([request(name)])
        assert world.states() == {name: "done"}, world.results
        _alone[name] = world.signature(name)
    return _alone[name]


def differing(got: dict[str, Any], want: dict[str, Any]) -> list[str]:
    import torch

    if got.keys() != want.keys():
        return sorted(set(got) ^ set(want))
    return [name for name in want
            if got[name].dtype != want[name].dtype or got[name].shape != want[name].shape
            or not torch.equal(got[name], want[name])]


def expect_alone(world: World, names: str) -> None:
    for name in names:
        different = differing(world.signature(name), alone(name))
        assert not different, f"prop {name} differs from the same prop made alone in: {different}"


def oom() -> BaseException:
    import torch

    return torch.OutOfMemoryError("CUDA out of memory (injected)")


# =====================================================================================================================
# The tests (--fake)
# =====================================================================================================================

@test
def a_batch_gives_the_ram_it_freed_back_at_its_end() -> None:
    """The heap a batch freed is handed back to the system once, after its last part (store.release_freed_ram), so
    that it does not count against the next batch's share of the RAM - a cancelled batch too."""
    from pixal3d.staged import runner

    kept = runner.release_freed_ram
    try:
        for cancel_at in (None, ("hr", "A", 2)):
            world, calls = World(), []
            world.cancel_at = cancel_at
            runner.release_freed_ram = lambda: calls.append(len(world.starts())) or 0
            world.run(requests("AB"), paired=False)
            assert calls == [len(world.starts())], (cancel_at, calls, world.starts())
    finally:
        runner.release_freed_ram = kept


@test
def order_every_part_for_all_props_multi_view_first() -> None:
    PARTS = pixal3d_parts()

    world = World()
    world.run(requests("ACBD"), paired=False)
    assert world.states() == dict.fromkeys("ACBD", "done"), world.results
    want = [(part, prop) for part in PARTS for prop in "CDAB" if part != "camera" or prop in "AB"]
    assert world.starts() == want, world.starts()
    brackets = [(kind, part) for kind, part, *_ in world.events("part_start", "part_end")]
    assert brackets == [(kind, part) for part in PARTS for kind in ("part_start", "part_end")], brackets
    for kind, part, _, _, _, detail in world.events("part_start"):
        assert detail["props"] == [prop for prop in "CDAB" if part != "camera" or prop in "AB"], (part, detail)
    assert list(world.results) == list("ACBD")          # the answer keeps the request's order
    for index, entry in enumerate(world.log):
        if entry[:2] == ("event", "part_end"):
            before = [earlier for earlier in world.log[:index] if earlier[0] in ("store", "event")][-1]
            assert before[:2] == ("store", "flush"), (entry[2], before)
    places = [(part, prop, detail["position"], detail["of"]) for _, part, prop, _, _, detail
              in world.events("prop_start") if part in ("camera", "hr")]
    assert places == [("camera", "A", 1, 2), ("camera", "B", 2, 2), ("hr", "C", 1, 4), ("hr", "D", 2, 4),
                      ("hr", "A", 3, 4), ("hr", "B", 4, 4)], places
    expect_alone(world, "ABCD")


@test
def paired_finish_decodes_each_prop_right_after_its_texture() -> None:
    """With EngineOptions.paired_finish (the default) the two last parts go prop by prop: a prop is decoded and
    handed to its finish as soon as its texture is sampled, the texture network leaving the card for the decode
    and read again for the next prop; the brackets of the two parts overlap; props resumed from a checkpoint go
    first; the results are those of the props made alone; a process that dies in a prop's finish leaves that
    prop's checkpoint alone, since the props after it have not sampled their texture yet."""
    PARTS = pixal3d_parts()

    world = World()
    world.run(requests("ACBD"))
    assert world.states() == dict.fromkeys("ACBD", "done"), world.results
    earlier = [(part, prop) for part in PARTS[:-2] for prop in "CDAB" if part != "camera" or prop in "AB"]
    # the pair's groups go biggest shape first (parts.pair_order): the 1536 prop B before A
    assert world.starts() == earlier + [(part, prop) for prop in "CDBA" for part in ("tex", "finish")], world.starts()
    brackets = [(kind, part) for kind, part, *_ in world.events("part_start", "part_end")]
    assert brackets[:-4] == [(kind, part) for part in PARTS[:-2] for kind in ("part_start", "part_end")], brackets
    assert brackets[-4:] == [("part_start", "tex"), ("part_start", "finish"), ("part_end", "tex"),
                             ("part_end", "finish")], brackets
    for kind, part, _, _, _, detail in world.events("part_start"):
        assert detail["props"] == [prop for prop in "CDAB" if part != "camera" or prop in "AB"], (part, detail)
    places = [(part, prop, detail["position"], detail["of"]) for _, part, prop, _, _, detail
              in world.events("prop_start") if part in ("tex", "finish")]
    assert places == [("tex", "C", 1, 4), ("finish", "C", 1, 4), ("tex", "D", 2, 4), ("finish", "D", 2, 4),
                      ("tex", "B", 3, 4), ("finish", "B", 3, 4), ("tex", "A", 4, 4), ("finish", "A", 4, 4)], places
    for index, entry in enumerate(world.log):
        if entry[:2] == ("event", "part_end"):
            before = [earlier for earlier in world.log[:index] if earlier[0] in ("store", "event")][-1]
            assert before[:2] == ("store", "flush"), (entry[2], before)
    # the texture network leaves the card before each decode (read again for the next prop of its kind) and
    # nothing of the texture part is on the card when a decode starts
    loads = [name for _, name, _ in world.entries("load")]
    assert loads[loads.index("tex_flow.mv"):] == ["tex_flow.mv", "shape_dec", "tex_dec", "tex_flow.mv", "shape_dec",
                                                  "tex_dec", "tex_flow.sv", "shape_dec", "tex_dec", "tex_flow.sv",
                                                  "shape_dec", "tex_dec"], loads
    held: set[str] = set()
    for entry in world.log:
        if entry[0] == "load":
            held.add(entry[1])
        elif entry[0] == "drop":
            held.discard(entry[1])
        elif entry[0] == "event" and entry[1] == "prop_start" and entry[2] == "finish":
            assert not held, (entry[3], held)
    # read ahead: the finish's decoders and then the next kind's texture network as the group begins (round P: the
    # decoders first, every prop's finish loads them before that network), the group's own again between its pairs
    # (for the next prop), the decoders and the next kind's again after its last pair; in the last group the
    # decoders (asked already: not again as it begins), its own between its pairs, the decoders after its last
    # pair; then the first network of the next batch (background removal), whose read is left to go on when the
    # batch ends; and that one first of all when the engine was made
    ahead = [name for _, name, _ in world.entries("prefetch")]
    assert ahead[0] == "rembg" and ahead[ahead.index("tex_flow.mv"):] == [
        "tex_flow.mv", "shape_dec", "tex_dec", "tex_flow.sv", "tex_flow.mv", "shape_dec", "tex_dec", "tex_flow.sv",
        "tex_flow.sv", "shape_dec", "tex_dec", "rembg"], ahead      # a group's networks are read ahead in turn
    assert not world.loader.modules and not world.loader.capped()
    expect_alone(world, "ABCD")

    # a death in a prop's finish: its own checkpoint stays, the props after it have no texture yet; resumed, it
    # goes first, before the props that still sample their texture
    class Died(SystemExit):
        pass

    def die(prop: str, mesh: Any) -> None:
        if prop == "B":
            raise Died()

    world = World()
    world.taps["finish"] = [die]
    try:
        world.run([request(name, request_hash=f"hash-{name}") for name in "ABC"])     # C, then B (dies), A never
    except Died:
        pass
    else:
        raise AssertionError("the simulated process death was swallowed")
    assert sorted(world.finished) == ["C"] and world.checkpoints() == ["B"], (world.finished, world.checkpoints())
    world.taps.clear()
    world.log.clear()
    world.finished.clear()
    world.run([request("A", request_hash="hash-A"), request("B", request_hash="hash-B")], resume=True)
    assert world.states() == {"A": "done", "B": "done"}, world.results
    assert [prop for _, _, prop, *_ in world.events("prop_resumed")] == ["B"]
    assert [(part, prop) for part, prop in world.starts() if part in ("tex", "finish")] == \
        [("finish", "B"), ("tex", "A"), ("finish", "A")], world.starts()
    assert world.results["B"]["result"]["resumed"] is True and world.results["A"]["result"]["resumed"] is False
    want = {name: value for name, value in alone("B").items() if name.startswith("mesh/")}
    got = {f"mesh/{name}": getattr(world.finished["B"][0], name) for name in ("vertices", "faces", "coords", "attrs")}
    assert not differing(got, want), differing(got, want)      # the resumed prop: its mesh (its coords lack the
    expect_alone(world, "A")                                    # voxel figure a checkpoint never carries)
    assert not world.checkpoints() and not world.store.props


CARD_SIZES = {"tex_flow": 2680, "shape_dec": 905, "tex_dec": 905}   # MiB the networks take on the card (RTX 3060)


@test
def the_pair_keeps_the_texture_network_and_the_decoders_on_the_card_where_there_is_room() -> None:
    """parts.pair_keep: where the caps leave room for everything that runs beside them, the texture network stays
    on the card through a prop's finish (it is not read again for the next prop of the group) and both decoders
    from one prop's finish to the next; where they do not - a card of 7.2 GiB - nothing stays, as before. What is
    kept counts against the finish's cap, against the room a finish step is offered, and goes at any failure."""
    import torch
    from pixal3d.staged import parts
    from pixal3d.staged.runner import PropState

    def batch(limit: int, **build: Any) -> tuple[World, dict[tuple, list[str]]]:
        world = World()
        world.headroom, world.limit, world.sizes = 12_000, limit, dict(CARD_SIZES)
        seen: dict[tuple, list[str]] = {}
        world.taps["decode_shape"] = [lambda on_card, **info: seen.setdefault(("decode", CURRENT.now[1]), on_card)]
        world.taps["fill_holes"] = [lambda on_card: seen.setdefault(("fill", CURRENT.now[1]), on_card)]
        world.run(requests("ACBD"), **build)
        assert world.states() == dict.fromkeys("ACBD", "done"), world.results
        expect_alone(world, "ACBD")
        assert not world.loader.modules and not world.loader.capped()
        return world, seen

    def loads(world: World) -> list[str]:
        names = [name for _, name, _ in world.entries("load")]
        return names[names.index("tex_flow.mv"):]

    both = ["shape_dec", "tex_dec"]
    if REAL_LOADER:
        # the worktree's own loader on the CPU has no card to judge: nothing is kept, as before
        world, seen = batch(20_000)
        assert loads(world) == ["tex_flow.mv", *both] * 2 + ["tex_flow.sv", *both] * 2, loads(world)
        return
    # room for all: each group's texture network read once, the decoders loaded once per group (the last prop of a
    # group keeps nothing: the next group's networks come)
    world, seen = batch(20_000)
    assert loads(world) == ["tex_flow.mv", *both, "tex_flow.sv", *both], loads(world)
    assert seen == {("decode", "C"): [*both, "tex_flow.mv"], ("fill", "C"): [*both, "tex_flow.mv"],
                    ("decode", "D"): both, ("fill", "D"): [],
                    ("decode", "B"): [*both, "tex_flow.sv"], ("fill", "B"): [*both, "tex_flow.sv"],
                    ("decode", "A"): both, ("fill", "A"): []}, seen
    log = world.log
    turn = [index for index, entry in enumerate(log) if entry[:3] == ("event", "prop_start", "tex")]
    assert not [entry for entry in log[turn[0]:turn[1]] if entry[:2] == ("prefetch", "tex_flow.mv")], \
        "the texture network kept on the card is not read ahead again"

    # the caps of a card of 7.2 GiB (the cap of `tex` 6,368 MiB, of the decode 6,068): the texture network stays
    # through the first prop's finish of each group (its steps fit beside it since round M's reserve figures), the
    # decoders are loaded for every prop
    world, seen = batch(6_368)
    assert loads(world) == ["tex_flow.mv", *both, *both, "tex_flow.sv", *both, *both], loads(world)
    assert seen == {("decode", "C"): [*both, "tex_flow.mv"], ("fill", "C"): ["tex_flow.mv"],
                    ("decode", "D"): both, ("fill", "D"): [],
                    ("decode", "B"): [*both, "tex_flow.sv"], ("fill", "B"): ["tex_flow.sv"],
                    ("decode", "A"): both, ("fill", "A"): []}, seen
    # a card of 6 GB (the cap of `tex` 4,664 MiB): nothing is kept
    world, seen = batch(4_664)
    assert loads(world) == ["tex_flow.mv", *both] * 2 + ["tex_flow.sv", *both] * 2, loads(world)
    assert all(on_card == (both if what == "decode" else []) for (what, _), on_card in seen.items()), seen

    # room for the texture network beside the finish, not for the decoders as well
    world, seen = batch(7_500)
    assert loads(world) == ["tex_flow.mv", *both, *both, "tex_flow.sv", *both, *both], loads(world)
    assert seen[("decode", "C")] == [*both, "tex_flow.mv"] and seen[("fill", "C")] == ["tex_flow.mv"], seen

    # no room for the next prop's texture sampler beside the decoders (as the pair judges it, after a texture):
    # the texture network alone stays
    kept = parts.sampler_mib
    parts.sampler_mib = lambda tokens, *rest: 1e9 if CURRENT.now[0] == "tex" else kept(tokens, *rest)
    try:
        world, seen = batch(20_000)
        assert loads(world) == ["tex_flow.mv", *both, *both, "tex_flow.sv", *both, *both], loads(world)
    finally:
        parts.sampler_mib = kept

    # a failure lets go of what was kept: the retry finds the card as it would without it. An out-of-memory in D's
    # texture (the decoders kept beside it) and in C's finish (the texture network kept beside it)
    for where, gone in ((("tex", "D", 3), both), (("finish", "C", 1), ["tex_flow.mv"])):
        world = World()
        world.headroom, world.limit, world.sizes = 12_000, 20_000, dict(CARD_SIZES)
        world.fail_step[where] = [oom()]
        world.run(requests("ACBD"))
        assert world.states() == dict.fromkeys("ACBD", "done"), (where, world.results)
        expect_alone(world, "ACBD")
        log = world.log
        failed = next(index for index, entry in enumerate(log) if entry[:5] == ("event", "step", *where))
        retry = next(index for index, entry in enumerate(log) if index > failed and entry[0] == "set_cap")
        dropped = sorted(entry[1] for entry in log[failed:retry] if entry[0] == "drop")
        assert dropped == sorted(gone), (where, dropped)

    # what is kept is counted out of the room a finish step is offered (parts.tail_room)
    ram = parts.ram_available_mib
    parts.ram_available_mib = lambda: 60_000
    try:
        world = World()
        world.headroom, world.limit, world.sizes = 12_000, 20_000, dict(CARD_SIZES)
        world.run(requests("AEB"), hooks=RoomHooks)
        assert world.states() == dict.fromkeys("AEB", "done"), world.results
        rooms = {(prop, step): room for prop, step, room in world.hooks.rooms}
        first = 12_000 - (parts.NATIVE_RESERVE["finish"] + parts.FINISH_SAFETY_MIB) - parts.HOLD_BESIDE_MIB \
            - parts.HOLD_SLACK_MIB
        # B (1536) first; its first step runs right after its finish, with the texture network and both decoders
        # kept for A; E is the last prop: nothing is kept beside its finish
        assert rooms[("B", "gpu1")] == first - sum(CARD_SIZES.values()), (rooms, first)
        assert rooms[("E", "gpu2")] == first, rooms
        expect_alone(world, "AEB")
    finally:
        parts.ram_available_mib = ram

    # the rule itself, with the figures of the test set and a bf16 texture network: a 1536 prop (9 M voxels; the
    # next one 31 k tokens) on the full RTX 3060 (the cap of `tex` 10,666 MiB) keeps everything, the bulkiest
    # (12.3 M voxels) the texture network alone; under the caps of a card of 7.2 GiB
    # (6,624 / 6,368) nothing, nor a 1024 prop (3 M voxels); a prop in its steps with a large native reserve, or
    # a CPU run, keeps nothing
    class Loader:
        safety_mib = 300

        def __init__(self, cap: int, headroom: int | None = 12_000):
            self.cap, self.room = cap, headroom

        def stats(self) -> dict:
            return {"cap_mib": self.cap}

        def headroom_mib(self) -> int | None:
            return self.room

        def get(self, name: str) -> Any:
            return object() if name == "tex_flow.sv" else None

        def size_mib(self, name: str) -> int | None:
            return CARD_SIZES.get(name.split(".")[0])

    class Store:
        def __init__(self, voxels: int, tokens: int):
            self.voxels, self.tokens = voxels, tokens

        def get_small(self, prop_id: str, key: str) -> dict:
            assert key == "coords_hr"
            return {"coords": torch.zeros(self.tokens, 4, dtype=torch.int32), "res": torch.tensor([1536]),
                    "voxels": torch.tensor([self.voxels])}

    def rule(cap: int, voxels: int, natives: tuple = (), headroom: int | None = 12_000) -> frozenset:
        ctx = types.SimpleNamespace(loader=Loader(cap, headroom), store=Store(voxels, 31_000), part="tex")
        return parts.pair_keep(ctx, PropState(req=request("A")), PropState(req=request("E")), list(natives))

    everything = frozenset({"tex_flow.sv", "shape_dec", "tex_dec"})
    # (the steps of a prop foreseen at 35 M faces reserve ~3.3 GB through PyTorch, steps_torch_mib, beside their
    # native reserve of 3.7 GB, so a bf16 texture network of 2,680 MiB leaves no room for the decoders as well; at
    # 27 M faces everything fits since round M's reserve figures; see also
    # the_pair_counts_what_the_steps_of_a_bulky_prop_reserve_through_pytorch)
    assert rule(10_666, 16_000_000) == frozenset({"tex_flow.sv"})
    assert rule(10_666, 12_300_000) == everything
    assert rule(10_666, 9_000_000) == everything
    assert rule(6_624, 12_300_000) == rule(6_368, 12_300_000) == rule(6_624, 3_000_000) == frozenset()
    assert rule(10_666, 12_300_000, natives=(9_000,)) == frozenset()
    assert rule(10_666, 12_300_000, headroom=None) == frozenset()


@test
def background_removal_is_read_ahead_when_the_engine_is_made_and_after_the_last_network() -> None:
    """The first network a batch loads (parts.FIRST_NETWORK, background removal) is read into the file cache when
    the engine is made, and again after the batch's last network has been read (its last wave), for the next
    batch: that read is left to go on when the batch ends. A cancelled batch stops reading; release() too."""
    world = World()
    engine = world.build()
    assert [entry[1] for entry in world.entries("prefetch")] == ["rembg"] and not world.loader.modules
    world.log.clear()
    world.now = ("", None)
    world.results = engine.run(requests("AC"), world.work, on_event=world.on_event, cancelled=lambda: False)
    ahead = [entry[1] for entry in world.entries("prefetch")]
    assert ahead[-1] == "rembg" and ahead.count("rembg") == 1 and None not in ahead, ahead
    log = world.log
    asked = next(index for index, entry in enumerate(log) if entry[:2] == ("prefetch", "rembg"))
    decoded = [index for index, entry in enumerate(log) if entry[:2] == ("load", "tex_dec")]
    assert decoded[-1] < asked, "asked for once the batch's last network was loaded"
    engine.release()
    assert world.entries("prefetch")[-1][1] is None

    world = World()
    world.run(requests("ABCDE"), wave_size=2)
    ahead = [entry[1] for entry in world.entries("prefetch")]
    assert ahead.count("rembg") == 2 and ahead[-1] == "rembg", ahead       # when made, and after the last wave

    world = World()
    world.cancel_at = ("tex", "C", 5)
    world.run(requests("AC"))
    ahead = [entry[1] for entry in world.entries("prefetch")]
    assert ahead[-1] is None and ahead.count("rembg") == 1, ahead


@test
def the_flows_kernel_libraries_are_imported_ahead_on_a_thread_for_a_card() -> None:
    """An engine for the card imports the libraries the flows' first pass would import on the GPU thread (triton,
    flash_attn, and SageAttention when its switch is on) on a thread of its own when it is made; a library that
    fails is left to the first pass. An engine for the CPU starts no such thread."""
    from pixal3d.modules.attention import config
    from pixal3d.staged import engine as engine_module

    before = {thread.ident for thread in threading.enumerate()}
    World().build()
    assert not [thread for thread in threading.enumerate()
                if thread.name == "p3d-import-ahead" and thread.ident not in before]
    asked: list[str] = []

    def imported(name: str) -> None:
        asked.append(name)
        if name == "flash_attn":
            raise ImportError("not built for this card")

    real, sage = engine_module.importlib.import_module, config.SAGE
    engine_module.importlib.import_module = imported
    try:
        for switch in (True, False):
            config.SAGE = switch
            asked.clear()
            engine_module._import_ahead()
            assert asked == ["triton", "flash_attn", *(["sageattention"] if switch else [])], asked
    finally:
        engine_module.importlib.import_module, config.SAGE = real, sage


@test
def the_decoders_give_their_cache_back_only_where_the_decode_needs_it() -> None:
    """decoder.lean (each level's cache given back, the results moved through RAM) is set for a decode only where
    the decode would not fit the room under the cap without it (parts.lean_needed), and on the ladder's tight rung;
    the up-sampling keeps it. The values are the same either way."""
    from pixal3d.staged import parts

    def leans(**build: Any) -> tuple[World, list[tuple]]:
        seen: list[tuple] = []
        world = World()
        for name in ("upsample", "decode_shape", "decode_texture"):
            world.taps[name] = [lambda name=name, **info: seen.append((name, CURRENT.now[1], info["lean"]))]
        return world, seen

    world, seen = leans()
    world.run(requests("AE"))
    assert seen == [("upsample", "A", True), ("upsample", "E", True), ("decode_shape", "A", False),
                    ("decode_texture", "A", False), ("decode_shape", "E", False), ("decode_texture", "E", False)], seen
    expect_alone(world, "AE")

    kept = parts.UNLEAN_WHOLE, parts.UNLEAN_BOXES
    parts.UNLEAN_WHOLE = parts.UNLEAN_BOXES = 1e6       # no room for a decode without the trims
    try:
        world, seen = leans()
        world.run(requests("AE"))
        assert all(lean for _, _, lean in seen), seen
        expect_alone(world, "AE")
    finally:
        parts.UNLEAN_WHOLE, parts.UNLEAN_BOXES = kept

    world, seen = leans()
    world.fail_step[("finish", "A", 1)] = [oom()]
    world.run(requests("AE"))
    assert [entry for entry in seen if entry[0] == "decode_shape"] == [
        ("decode_shape", "A", False), ("decode_shape", "A", True), ("decode_shape", "E", False)], seen
    expect_alone(world, "AE")

    # the figures: in boxes, a 1536 prop of the test set (12.3 M voxels) needs the trims under the decode cap of a
    # card of 7.2 GiB (6,324 MiB), not under the full RTX 3060's (10,366), nor with the texture network beside it
    # there (2,708 MiB); a shape on whole tables (3 M voxels) needs them on the small card
    assert parts.lean_needed(12_300_000, 2, parts.CHUNK_VOXELS, 6_324)
    assert not parts.lean_needed(12_300_000, 2, parts.CHUNK_VOXELS, 10_366)
    assert not parts.lean_needed(12_300_000, 2, parts.CHUNK_VOXELS, 10_366 - 2_708)
    assert parts.lean_needed(3_000_000, 2, 0, 6_324) and not parts.lean_needed(3_000_000, 2, 0, 10_366)
    assert not parts.lean_needed(12_300_000, 2, parts.CHUNK_VOXELS, 0)       # a CPU run: nothing to judge


@test
def results_do_not_depend_on_the_batch_its_order_or_its_waves() -> None:
    for names in ("CABD", "DBAC", "BEA", "AEB"):
        for wave_size in (None, 1, 2):
            world = World()
            world.run(requests(names), wave_size=wave_size)
            assert world.states() == dict.fromkeys(names, "done"), (names, wave_size, world.results)
            expect_alone(world, names)
            assert not world.store.props and world.store.closed and not world.loader.modules


@test
def waves_finish_their_props_before_the_next_wave_starts() -> None:
    world = World()
    world.run(requests("ABCDE"), wave_size=2)           # run order C D | A B | E
    order = [prop for part, prop in world.starts() if part == "finish"]
    assert order == list("CDBAE"), order           # within a wave the pair goes biggest shape first: B before A
    kinds = [(kind, prop) for kind, _, prop, *_ in world.events("prop_start", "prop_done")]
    assert kinds.index(("prop_done", "D")) < kinds.index(("prop_start", "A"))
    assert kinds.index(("prop_done", "B")) < kinds.index(("prop_start", "E"))
    waves = [(detail["wave"], detail["waves"]) for *_, detail in world.events("part_start")]
    assert waves[0] == (1, 3) and waves[-1] == (3, 3) and waves == sorted(waves), waves
    # the engine's own default applies when run() names no wave size; 0 means "no waves" either way
    for run_waves, option_waves, count in ((None, 2, 3), (0, 2, 1), (None, None, 1), (None, 0, 1), (1, None, 5)):
        world = World()
        world.run(requests("ABCDE"), wave_size=run_waves, option_waves=option_waves)
        assert len({detail["wave"] for *_, detail in world.events("part_start")}) == count, (run_waves, option_waves)
        # waves of one prop have nothing to order; otherwise the sv group's pair goes B (1536) first
        assert [prop for part, prop in world.starts() if part == "finish"] == list("CDABE" if run_waves == 1 else "CDBAE")
        expect_alone(world, "ABCDE")


@test
def networks_are_on_the_card_only_for_their_part() -> None:
    world = World()
    world.run(requests("ACBD"), paired=False)
    loads = [name for _, name, _ in world.entries("load")]
    assert loads == ["rembg", "moge", "dino", "ss_flow.mv", "ss_dec", "ss_flow.sv", "naf", "lr_flow.mv",
                     "lr_flow.sv", "shape_dec", "naf", "hr_flow.mv", "hr_flow.sv", "tex_flow.mv", "tex_flow.sv",
                     *["shape_dec", "tex_dec"] * 4], loads
    # what is on the card when each prop-part starts: the part's own networks, nothing of an earlier part
    held: set[str] = set()
    allowed = {"cutout": {"rembg"}, "camera": {"moge"}, "features": {"dino"}, "ss": {"ss_flow", "ss_dec"},
               "cond_lr": {"naf"}, "lr": {"lr_flow"}, "upsample": {"shape_dec"}, "cond_hr": {"naf"},
               "hr": {"hr_flow"}, "tex": {"tex_flow"}, "finish": {"shape_dec", "tex_dec"}}
    for entry in world.log:
        if entry[0] == "load":
            held.add(entry[1])
        elif entry[0] == "drop":
            held.discard(entry[1])
        elif entry[0] == "event" and entry[1] == "prop_start":
            part, prop = entry[2], entry[3]
            kind = "mv" if prop in "CD" else "sv"
            assert {name.split(".")[0] for name in held} <= allowed[part], (part, prop, held)
            assert all(name.endswith(kind) for name in held if "." in name), (part, prop, held)
    assert not world.loader.modules and not world.loader.capped()
    for index, entry in enumerate(world.log):
        if entry[:2] == ("event", "prop_rest"):
            before = [earlier for earlier in world.log[:index] if earlier[0] != "store"][-1]
            assert (before[0] == "trim") == (entry[2] in ("features", "cond_lr", "upsample", "cond_hr")), entry[:4]
    ahead = [name for _, name, _ in world.entries("prefetch")]
    assert ahead == ["rembg", "moge", "dino", "ss_flow.mv", "ss_dec", "ss_flow.sv", "lr_flow.mv", "lr_flow.sv",
                     "shape_dec", "hr_flow.mv", "hr_flow.sv", "tex_flow.mv", "tex_flow.sv", "shape_dec", "tex_dec",
                     "rembg"], ahead
    # a batch whose pictures carry their own transparency never loads background removal
    world = World()
    world.run([request("B"), request("E", payload={"color": (5, 5, 90), "views": 1, "own_alpha": True})])
    assert "rembg" not in [name for _, name, _ in world.entries("load")]


@test
def ladder_tight_then_cap_lifted_then_failed() -> None:
    # one out-of-memory failure: the second attempt (tight) succeeds, same result, not slow
    world = World()
    world.fail_step[("hr", "A", 3)] = [oom()]
    world.run(requests("AE"))
    assert world.states() == {"A": "done", "E": "done"}
    assert world.results["A"]["result"]["slow"] == [] and not world.events("prop_spilled")
    expect_alone(world, "AE")
    caps = [entry for entry in world.entries("set_cap") if entry[-1] == ("hr", "A")]
    assert [entry[1:3] for entry in caps] == [(200, None), (200, None)], caps
    samples = [entry for entry in world.entries("sample", "shape") if entry[3] == ("hr", "A")]
    assert len(samples) == 2
    assert len(world.entries("store", "take", "A", "cond_hr")) == 1, "the second attempt reuses what the first took"
    # the tight attempt does not bring the next prop's inputs to the card ahead of time
    log = world.log
    second = max(index for index, entry in enumerate(log) if entry[:2] == ("sample", "shape")
                 and entry[3] == ("hr", "A"))
    done = next(index for index, entry in enumerate(log) if entry[:4] == ("event", "prop_rest", "hr", "A"))
    assert [entry[2] for entry in log[second:done] if entry[:2] == ("store", "pump")] == [False] * 12
    first = min(index for index, entry in enumerate(log) if entry[:2] == ("sample", "shape")
                and entry[3] == ("hr", "A"))
    assert [entry[2] for entry in log[first:second] if entry[:2] == ("store", "pump")] == [True, True, False], \
        "the failed attempt gives back what was sent ahead for the next prop"
    assert [entry for entry in log[first:second] if entry[0] == "trim"], "no trim between the attempts"

    # two failures: the prop fails with "oom" after the tight attempt, the cap is never lifted (the default: nothing
    # spills into shared memory), the other prop is untouched
    world = World()
    world.fail_step[("hr", "A", 3)] = [oom(), oom()]
    world.run(requests("AE"))
    assert world.states() == {"A": "failed", "E": "done"}
    assert world.results["A"]["error"]["kind"] == "oom", world.results["A"]
    assert not world.events("prop_spilled") and not world.entries("clear_cap")[:-1], world.entries("clear_cap")
    assert not world.fail_step[("hr", "A", 3)], "both attempts ran"
    expect_alone(world, "E")

    # two failures with a spill allowed: the cap is lifted for this prop-part, the prop is done and marked slow;
    # the cap comes back
    world = World()
    world.fail_step[("hr", "A", 3)] = [oom(), oom()]
    world.run(requests("AE"), spill=True)
    assert world.states() == {"A": "done", "E": "done"}
    assert world.results["A"]["result"]["slow"] == ["hr"] and world.results["E"]["result"]["slow"] == []
    assert [(part, prop) for _, part, prop, *_ in world.events("prop_spilled")] == [("hr", "A")]
    expect_alone(world, "AE")
    lifted = next(index for index, entry in enumerate(world.log) if entry[0] == "clear_cap")
    after = next(entry for entry in world.log[lifted + 1:] if entry[0] in ("set_cap", "clear_cap"))
    assert after[0] == "set_cap" and after[-1] == ("hr", "E"), after
    assert world.finished["A"][1]["slow"] == ["hr"]         # the hook is told as well

    # three failures with a spill allowed: this prop failed, the other is untouched
    world = World()
    world.fail_step[("lr", "A", 12)] = [oom(), oom(), oom()]
    world.run(requests("AE"), spill=True)
    assert world.states() == {"A": "failed", "E": "done"}
    assert world.results["A"]["error"]["kind"] == "oom", world.results["A"]
    expect_alone(world, "E")

    # anything but out of memory is not tried again
    world = World()
    world.fail_step[("tex", "E", 1)] = [ValueError("no"), ValueError("never raised")]
    world.run(requests("AE"))
    assert world.states() == {"A": "done", "E": "failed"}
    assert world.results["E"]["error"] == {"kind": "error", "detail": "ValueError: no"}
    assert len(world.fail_step[("tex", "E", 1)]) == 1


@test
def ladder_of_finish_one_decoder_at_a_time_then_no_cap() -> None:
    from pixal3d.staged.parts import glb_reserve

    from pixal3d.staged.parts import GLB_RESERVE_BASE_MIB as base, GLB_RESERVE_MIB_PER_MFACE as slope

    assert glb_reserve(8_700_000) == base + slope * 87 // 10 and glb_reserve(0) == base
    both = ["shape_dec", "tex_dec"]
    normal = [("decode_shape", both), ("decode_texture", both), ("fill_holes", []), ("hook", [])]
    tight = [("decode_shape", ["shape_dec"]), ("decode_texture", ["tex_dec"]), ("fill_holes", []), ("hook", [])]
    decode_cap = (300, 500)
    hook_cap = {prop: (glb_reserve(alone(prop)["mesh/faces"].shape[0]), 500) for prop in "AE"}

    for failures in (0, 1, 2, 3):
        world = World()
        world.limit = 20000                         # roomy: both decoders may share the card in the normal mode
        seen: list[tuple] = []                      # (what, networks on the card, the loader's cap) in A's finish
        left = [oom() for _ in range(failures)]

        def record(what: str, world: World = world, seen: list = seen) -> Callable[..., None]:
            def tap(**info: Any) -> None:
                if world.now == ("finish", "A"):
                    seen.append((what, sorted(world.loader.modules), world.loader.cap))
            return tap

        def fail(prop: str, mesh: Any, left: list = left) -> None:
            if prop == "A" and left:
                raise left.pop(0)

        for name in ("decode_shape", "decode_texture", "fill_holes"):
            world.taps[name] = [record(name)]
        world.taps["finish"] = [record("hook"), fail]
        world.run(requests("AE"), spill=True)

        attempts = [normal, tight, tight][:min(failures, 2) + 1]
        assert [entry[:2] for entry in seen] == [step for attempt in attempts for step in attempt], (failures, seen)
        caps = [entry[2] for entry in seen]
        capped = [decode_cap, decode_cap, decode_cap, hook_cap["A"]]
        assert caps == capped * min(failures + 1, 2) + [None] * (4 if failures >= 2 else 0), (failures, caps)
        if failures == 3:
            assert world.states() == {"A": "failed", "E": "done"} and world.results["A"]["error"]["kind"] == "oom"
        else:
            assert world.states() == {"A": "done", "E": "done"}
            assert world.results["A"]["result"]["slow"] == (["finish"] if failures == 2 else [])
            expect_alone(world, "A")
        # the next prop gets its caps back, whatever happened to this one
        other = [entry[1:3] for entry in world.entries("set_cap") if entry[-1] == ("finish", "E")]
        assert other == [decode_cap, hook_cap["E"]], (failures, other)
        expect_alone(world, "E")
        assert world.results["E"]["result"]["slow"] == []

    # an attempt that fails while both decoders are on the card leaves the tight attempt one at a time
    world = World()
    world.limit = 20000
    held: list[list[str]] = []
    left = [oom()]

    def shape(on_card: list[str], **info: Any) -> None:
        held.append(on_card)
        if left:
            raise left.pop(0)

    world.taps["decode_shape"] = [shape]
    world.taps["decode_texture"] = [lambda on_card, **info: held.append(on_card)]
    world.run(requests("A"))
    assert held == [both, ["shape_dec"], ["tex_dec"]], held
    assert world.results["A"]["result"]["slow"] == []
    expect_alone(world, "A")

    # a prop too large for both decoders under the cap is decoded with one at a time from the start
    world = World()
    world.limit = 1900
    on_card: list[list[str]] = []
    world.taps["decode_texture"] = [lambda **info: on_card.append(info["on_card"])]
    world.run(requests("A"))
    assert on_card == [["tex_dec"]] and world.results["A"]["result"]["slow"] == []
    expect_alone(world, "A")


@test
def a_decode_that_cannot_fit_under_the_cap_fails_at_once() -> None:
    from pixal3d.staged import parts

    # Every shape's finish needs far more than any card. The decode of a big shape runs in boxes and no longer
    # grows with it (parts.chunk_for): what bounds a finish is the closing of the holes (parts.fill_mib).
    for name in "AE":
        alone(name)                             # made alone with the real figures, whatever ran before
    kept = parts.FILL_MIB_PER_KVOXEL
    parts.FILL_MIB_PER_KVOXEL = 1e6
    try:
        decodes: list[tuple] = []
        world = World()
        world.taps["decode_shape"] = [lambda **info: decodes.append(CURRENT.now)]
        world.run(requests("AE"))
        assert world.states() == {"A": "failed", "E": "failed"}, world.results
        for name in "AE":
            error = world.results[name]["error"]
            assert error["kind"] == "oom" and "needs about" in error["detail"], error
        assert decodes == [], "nothing was decoded: the attempt would have run out of memory after a minute"
        assert not world.events("prop_spilled")

        # with a spill allowed the cap is lifted and the decode runs once, with the cap lifted
        decodes.clear()
        world = World()
        world.taps["decode_shape"] = [lambda **info: decodes.append(CURRENT.now)]
        world.run(requests("AE"), spill=True)
        assert world.states() == {"A": "done", "E": "done"}, world.results
        assert decodes == [("finish", "A"), ("finish", "E")], decodes
        assert all(world.results[name]["result"]["slow"] == ["finish"] for name in "AE")
        expect_alone(world, "AE")
    finally:
        parts.FILL_MIB_PER_KVOXEL = kept


@test
def a_big_shape_is_decoded_in_boxes() -> None:
    """Both decoders are told the box size (decoder.chunk_voxels: parts.chunk_for) when the whole-table decode of
    the shape would take more than parts.CHUNK_ABOVE_MIB, and 0 (whole tables) otherwise."""
    from pixal3d.staged import parts

    chunks: list[tuple] = []
    world = World()
    world.taps["decode_shape"] = [lambda **info: chunks.append(("shape", info["chunk"]))]
    world.taps["decode_texture"] = [lambda **info: chunks.append(("tex", info["chunk"]))]
    world.run(requests("A"))
    assert world.states() == {"A": "done"} and chunks == [("shape", 0), ("tex", 0)], chunks      # a small shape
    kept = parts.CHUNK_ABOVE_MIB
    parts.CHUNK_ABOVE_MIB = -1                  # every shape is a big one
    try:
        chunks.clear()
        world = World()
        world.taps["decode_shape"] = [lambda **info: chunks.append(("shape", info["chunk"]))]
        world.taps["decode_texture"] = [lambda **info: chunks.append(("tex", info["chunk"]))]
        world.run(requests("A"))
        assert world.states() == {"A": "done"}, world.results
        assert chunks == [("shape", parts.CHUNK_VOXELS), ("tex", parts.CHUNK_VOXELS)], chunks
        assert parts.chunk_for(1) == parts.CHUNK_VOXELS and parts.finish_mib(1) >= parts.decode_mib(1, 1, parts.CHUNK_VOXELS)
    finally:
        parts.CHUNK_ABOVE_MIB = kept
    # the figures: a 1536 prop of the test set (12.3 M voxels) in boxes, a 1024 one (3 M) whole; the finish of
    # the former bounded by its decode in boxes (the closing of its holes takes less since cumesh 0.0.1.post2),
    # inside what a 7.2 GiB card leaves it
    assert parts.chunk_for(12_300_000) == parts.CHUNK_VOXELS and parts.chunk_for(3_000_000) == 0
    assert parts.finish_mib(12_300_000) == parts.decode_mib(12_300_000, 1, parts.CHUNK_VOXELS) < 6068 / 1.1
    assert parts.fill_mib(12_300_000) < parts.finish_mib(12_300_000)
    assert parts.decode_mib(12_300_000) > 6068 > parts.decode_mib(12_300_000, 2, parts.CHUNK_VOXELS)


class _Backend:
    """parts.decode_backend stood in for ("flex_gemm" | "spconv" | "spconv_torch"), and chunked.boxes_supported
    (True / False; with `covers`, False for a shape of more fine voxels than that, as products_floor.covers_voxels
    answers for a prop beyond what the install's decode_products measurement verified), for the length of a `with`:
    the decode rules of the cards below sm_80 on the fakes' CPU, whatever record this PC has."""

    def __init__(self, backend: str, boxes: bool, covers: int | None = None):
        self.backend, self.boxes, self.covers = backend, boxes, covers

    def __enter__(self) -> "_Backend":
        from pixal3d.models.sc_vaes import chunked
        from pixal3d.staged import parts

        self.kept = parts.decode_backend, getattr(chunked, "boxes_supported", None)
        parts.decode_backend = lambda: self.backend

        def boxes_supported(voxels: int | None = None) -> bool:
            if voxels is None or self.covers is None:
                return self.boxes
            return self.boxes and voxels <= self.covers

        chunked.boxes_supported = boxes_supported
        return self

    def __exit__(self, *exc: Any) -> None:
        from pixal3d.models.sc_vaes import chunked
        from pixal3d.staged import parts

        parts.decode_backend = self.kept[0]
        if self.kept[1] is None:
            del chunked.boxes_supported
        else:
            chunked.boxes_supported = self.kept[1]


@test
def the_decode_is_counted_with_the_figures_of_the_backend_the_decoders_run_on() -> None:
    """parts.decode_backend / decode_figures (round O): flex_gemm's figures are the module's constants, as before;
    spconv's implicit GEMM (the turing profile) and spconv's products on torch.mm (pascal: no prebuilt kernels for
    sm_61) have their own, which hold the decodes measured on them (the RTX 3060 under the forced profiles, the
    finish replayed from checkpoints: code/logs/profiling/pixal3d-lowmem/round-o/memory); a backend without boxes
    is counted on whole tables (chunk_for 0), and its unlean reserve with its own factor."""
    import torch
    from pixal3d.modules import precision
    from pixal3d.modules.sparse import config as sparse_config
    from pixal3d.staged import parts
    if not hasattr(parts, "decode_figures"):
        print("  (this checkout's parts.py has no backend figures (before round O): nothing to check)")
        return

    # the fakes' profile is ampere's: flex_gemm, the figures as they always were
    assert parts.decode_backend() == "flex_gemm"
    assert parts.decode_figures() == {
        "whole": parts.DECODE_MIB_PER_KVOXEL, "chunked": parts.CHUNKED_MIB_PER_KVOXEL,
        "chunk": parts.CHUNK_MIB_PER_KVOXEL, "unlean_whole": parts.UNLEAN_WHOLE, "unlean_boxes": parts.UNLEAN_BOXES,
        "chunk_above": parts.CHUNK_ABOVE_MIB}
    assert parts.decode_mib(12_300_000, 2, parts.CHUNK_VOXELS) == \
        2 * parts.DECODER_MIB + parts.CHUNKED_MIB_PER_KVOXEL * 12_300_000 / 1000 + parts.CHUNK_MIB_PER_KVOXEL * 2_000
    assert parts.decode_mib(3_000_000, 1) == parts.DECODER_MIB + parts.DECODE_MIB_PER_KVOXEL * 3_000

    # the backend as a card below sm_80 has it: the forced profile, the convolutions on spconv (as
    # precision.conv_backend makes them when the sparse config is read), the products path as conv_spconv finds it
    from pixal3d.modules.sparse.conv import conv_spconv

    names = ("PIXAL3D_PRECISION", "PIXAL3D_CARD_SM")
    saved = {name: os.environ.get(name) for name in names}
    conv, products, indice_conv = sparse_config.CONV, conv_spconv._torch_products, conv_spconv.spconv_ops.indice_conv
    try:
        sparse_config.CONV = "spconv"
        for profile, sm, backend in (("turing", "75", "spconv"), ("pascal", "61", "spconv_torch")):
            os.environ["PIXAL3D_PRECISION"], os.environ["PIXAL3D_CARD_SM"] = profile, sm
            precision.reset()
            conv_spconv._torch_products = None
            assert parts.decode_backend() == backend, (profile, parts.decode_backend())
            assert parts.decode_figures()["whole"] == parts.SPCONV_DECODE_MIB_PER_KVOXEL[backend]
    finally:
        sparse_config.CONV, conv_spconv._torch_products = conv, products
        conv_spconv.spconv_ops.indice_conv = indice_conv
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        precision.reset()
    assert parts.decode_backend() == "flex_gemm" and not torch.cuda.is_initialized()

    # the measured peaks (PyTorch's allocated, MiB) under the figures, whole tables: (voxels, decoders on the card,
    # MiB beside them, the peak measured)
    measured = {
        "spconv": [(3_487_388, 2, 0, 3_957),            # the boy at 1536, both decoders (boy-tur; M1 3,967)
                   (3_487_388, 1, 0, 3_044),            # the same, one decoder (boy-tur one-lean)
                   (3_487_388, 1, 1_566, 4_606),        # one decoder beside the texture network (boy-tur)
                   (10_565_409, 2, 0, 8_241),           # the ork at 1536, both (M1 tur-ork; whole-tur 8,230)
                   (10_565_409, 1, 0, 7_318),           # the same, one decoder (whole-tur)
                   (10_565_409, 1, 1_557, 8_877)],      # one beside the texture network (whole-tur)
        "spconv_torch": [(3_549_866, 2, 0, 4_673),      # the boy at 1536, both decoders (boy-pas; boy-pas2 4,643,
                         #                                M1 4,654)
                         (3_549_866, 1, 0, 3_731),      # one decoder (boy-pas2 one-lean)
                         (3_549_866, 1, 1_926, 5_680),   # one beside the texture network (boy-pas; boy-pas2 5,651)
                         (10_564_282, 1, 0, 9_191)],    # the ork at 1536, one decoder, lean (whole-pas)
    }
    boxed = {"spconv": [(3_487_388, 2, 0, 3_163), (10_565_409, 2, 0, 4_345), (10_565_409, 1, 1_557, 4_992),
                        (12_240_099, 2, 0, 4_962)],
             "spconv_torch": [(3_549_866, 2, 0, 3_378), (10_564_282, 2, 0, 4_359), (10_564_282, 1, 1_918, 5_362),
                              (12_238_837, 2, 0, 4_964)]}            # (boxes-pas-a / -b)
    for backend, cases in measured.items():
        with _Backend(backend, boxes=False):
            for voxels, decoders, beside, peak in cases:
                assert parts.chunk_for(voxels) == 0, (backend, voxels)          # no boxes: whole tables
                assert beside + parts.decode_mib(voxels, decoders) >= peak, (backend, voxels, decoders)
                assert beside + parts.finish_mib(voxels, decoders) >= peak, (backend, voxels, decoders)
                # the margin is small: the figure is the measurement's, not flex_gemm's 0.52 (R3: 3,656 MiB for
                # the boy's pascal decode against 4,654 measured)
                assert beside + parts.decode_mib(voxels, decoders) <= 1.07 * peak, (backend, voxels, decoders)
            # a decode without the trims reserves the backend's factor times what it allocates: the boy with one
            # decoder reserved 5,886 MiB with no cap on spconv (boy-tur one-unlean), 7,530 on the products path
            # (boy-pas2), a room lean_needed must refuse
            unlean = {"spconv": 5_886, "spconv_torch": 7_530}[backend]
            assert parts.decode_figures()["unlean_whole"] * parts.decode_mib(3_487_388, 1) >= unlean
            assert parts.lean_needed(3_487_388, 1, 0, unlean) and not parts.lean_needed(3_487_388, 1, 0, 9_500)
        with _Backend(backend, boxes=True):
            # boxes only where the whole-table decode does not fit the finish decode's cap (parts'
            # SPCONV_BOXES_WHERE_NEEDED: no real old card has run the boxes); whole where there is no cap to judge
            assert parts.chunk_for(12_300_000) == 0 and parts.chunk_for(12_300_000, 5_761) == parts.CHUNK_VOXELS
            assert parts.chunk_for(1_000_000, 5_761) == 0
            assert parts.finish_mib(12_300_000, 1, 5_761) == parts.decode_mib(12_300_000, 1, parts.CHUNK_VOXELS)
            # what was decoded whole before round O stays whole where it fits, under the pessimistic 8 GB decode
            # cap (5,761) and the RTX 2070's (6,813): a 1024 boy (1.65 M voxels), the boy at 1536 (3.5 M), the
            # 2070's ork at 1024 (5.14 M); the ork and the tree at 1536 there go into boxes
            for voxels in (1_652_000, 3_487_388, 3_549_866, 5_136_000):
                assert parts.chunk_for(voxels, 5_761) == parts.chunk_for(voxels, 6_813) == 0, (backend, voxels)
            for voxels in (10_565_409, 12_238_927):
                assert parts.chunk_for(voxels, 5_761) == parts.CHUNK_VOXELS, (backend, voxels)
                assert parts.decoders_fit(voxels, 5_761) == parts.decoders_fit(voxels, 5_761, parts.CHUNK_VOXELS)
            # the box decodes measured (chunked.py's spconv boxes, 2 M voxels, lean: runs/boxes-tur, boxes-pas-a)
            for voxels, decoders, beside, peak in boxed[backend]:
                assert beside + parts.decode_mib(voxels, decoders, parts.CHUNK_VOXELS) >= peak, (backend, voxels)
            # a record with an output-layer boundary band: the shape decoder holds its boxes' tail rows
            # (parts._holds_tail_rows, products_floor.has_boundary); measured with both decoders on the products path
            # (boxes-REPORT 11.5): the boy at 2 M boxes 1,082 MiB above them, the ork 3,077
            holds = getattr(parts, "_holds_tail_rows", None)
            if holds is not None:
                assert not parts.decode_figures().get("hold"), "no record in the fakes: no hold"
                parts._holds_tail_rows = lambda: True
                try:
                    for voxels, peak in ((3_549_866, 1_810 + 1_082), (10_564_282, 1_810 + 3_077)):
                        assert parts.decode_mib(voxels, 2, parts.CHUNK_VOXELS) >= peak, (backend, voxels)
                    assert parts.decode_mib(10_564_282, 2, parts.CHUNK_VOXELS) > \
                        2 * parts.DECODER_MIB + 0.22 * 10_564.282 + parts.CHUNK_VOXELS * 0.42 / 1000
                    assert parts.decode_mib(3_000_000, 1) == parts.DECODER_MIB + parts.decode_figures()["whole"] * 3_000_000 / 1000
                finally:
                    parts._holds_tail_rows = holds
            # boxing every decode above the backend's threshold, once a real card has passed the gate: one switch
            kept_switch = parts.SPCONV_BOXES_WHERE_NEEDED
            parts.SPCONV_BOXES_WHERE_NEEDED = False
            try:
                assert parts.chunk_for(5_136_000) == parts.CHUNK_VOXELS and parts.chunk_for(1_652_000) == 0
            finally:
                parts.SPCONV_BOXES_WHERE_NEEDED = kept_switch
    # on flex_gemm without its masked split-K (no boxes) the whole tables are counted too; with it, as before,
    # whatever the cap (flex_gemm boxes above CHUNK_ABOVE_MIB: the Ampere cards' bits)
    with _Backend("flex_gemm", boxes=False):
        assert parts.chunk_for(12_300_000) == 0
    assert parts.chunk_for(12_300_000) == parts.chunk_for(12_300_000, 50_000) == parts.CHUNK_VOXELS
    assert parts.chunk_for(3_000_000) == parts.chunk_for(3_000_000, 1_000) == 0


@test
def on_spconv_a_shape_is_decoded_in_boxes_only_where_its_whole_tables_do_not_fit() -> None:
    """The decode itself (decoder.chunk_voxels at decode_shape / decode_texture) takes chunk_for's decision under its
    own cap: on spconv a shape whose whole-table decode fits is decoded whole, as every prop was before round O
    (parts.SPCONV_BOXES_WHERE_NEEDED: no real old card has run the boxes), and one that does not fit in boxes; with
    the switch off, the threshold decides, as on flex_gemm. Both decoders together where their decode fits."""
    from pixal3d.staged import parts
    if not hasattr(parts, "SPCONV_BOXES_WHERE_NEEDED"):
        print("  (this checkout's parts.py boxes spconv by a threshold (before round O's review): nothing to check)")
        return
    if REAL_LOADER:
        print("  (the worktree's own loader on the CPU caps nothing: no cap to decide under)")
        return

    def chunks(**figures: Any) -> list:
        seen: list = []
        world = World()
        world.taps["decode_shape"] = [lambda on_card, **info: seen.append(("shape", info["chunk"], len(on_card)))]
        world.taps["decode_texture"] = [lambda on_card, **info: seen.append(("tex", info["chunk"], len(on_card)))]
        kept = dict(parts.SPCONV_DECODE_MIB_PER_KVOXEL)
        parts.SPCONV_DECODE_MIB_PER_KVOXEL.update(figures)
        try:
            world.run([request("A")])
        finally:
            parts.SPCONV_DECODE_MIB_PER_KVOXEL.clear()
            parts.SPCONV_DECODE_MIB_PER_KVOXEL.update(kept)
        assert world.states() == {"A": "done"}, world.results
        expect_alone(world, "A")
        return seen

    with _Backend("spconv", boxes=True):
        assert chunks() == [("shape", 0, 2), ("tex", 0, 2)], chunks()          # fits whole: whole, both decoders
        # a whole-table decode that would not fit the decode cap (the fake world's 5,768 MiB): boxes
        huge = chunks(spconv=1e6)
        assert [chunk for _, chunk, _ in huge] == [parts.CHUNK_VOXELS] * 2, huge
        kept_switch = parts.SPCONV_BOXES_WHERE_NEEDED
        parts.SPCONV_BOXES_WHERE_NEEDED = False                               # boxing by the threshold later
        try:
            assert [chunk for _, chunk, _ in chunks(spconv=1e3)] == [parts.CHUNK_VOXELS] * 2
            assert [chunk for _, chunk, _ in chunks()] == [0, 0]
        finally:
            parts.SPCONV_BOXES_WHERE_NEEDED = kept_switch


@test
def on_an_8_gb_card_without_boxes_a_1536_prop_is_made_at_1024_and_with_them_at_1536() -> None:
    """parts.resolution_fits on an emulated 8 GB card (the pessimistic Windows caps: 6,061 MiB for the parts, 5,761
    for the finish's decode, R3): where the decoders cannot cut their levels into boxes (spconv before round O), a
    1536 prop is made at 1024 whatever its size (WHOLE_LEVEL_1536_MIB, the safety net of round L) and the memory
    note says so; once boxes are supported (chunked.boxes_supported) it is made at 1536 - on spconv and on
    flex_gemm alike - and the finish test counts the decode itself: the ork at 1536 (10.6 M voxels) fits in boxes,
    not on whole tables, and the boy (3.5 M) fits even whole."""
    from pixal3d.staged import parts
    if not hasattr(parts, "decode_figures"):
        print("  (this checkout's parts.py has no backend figures (before round O): nothing to check)")
        return

    kept = parts._card_total_mib
    parts._card_total_mib = lambda ctx: 8_192
    try:
        # (the worktree's own loader on the CPU caps nothing, so the card is not judged there: the rule alone below)
        for backend in (() if REAL_LOADER else ("spconv", "spconv_torch", "flex_gemm")):
            for boxes, made in ((False, 1024), (True, 1536)):
                with _Backend(backend, boxes):
                    world = World()
                    world.limit = 6_061
                    world.run([request("B")])
                    assert world.states() == {"B": "done"}, (backend, boxes, world.results)
                    res = int(world.puts["B"]["coords_hr"]["res"][0])
                    assert res == made, (backend, boxes, res)
                    note = world.finished["B"][1].get("memory_cap")
                    if made == 1024:
                        assert note is not None and note["by"] == "card" and note["without"] == 1536, note
                    else:
                        assert note is None, note
    finally:
        parts._card_total_mib = kept

    # the rule itself with the 8 GB card's figures (the finish test alone: a 12 GB card, which the safety net
    # leaves to it): the ork's whole-table decode would not fit the pessimistic decode cap, the boy's would
    class Loader:
        safety_mib = 300

        def stats(self) -> dict:
            return {"cap_mib": 6_061}

    ctx = types.SimpleNamespace(loader=Loader(), part="upsample", hooks=None, device="cpu")
    weights, ram = parts.flow_weights_mib, parts.ram_available_mib
    parts.flow_weights_mib = lambda ctx, kind: 1_572                     # the turing int8 hr flow (R3)
    parts.ram_available_mib = lambda: 60_000
    parts._card_total_mib = lambda ctx: 12_288
    try:
        for backend in ("spconv", "spconv_torch"):
            with _Backend(backend, boxes=False):
                assert parts.resolution_fits(ctx, 0, 30_500, 1536, voxels=10_565_409) == "card", backend
                assert parts.resolution_fits(ctx, 0, 12_110, 1536, voxels=3_487_388) is None, backend
            with _Backend(backend, boxes=True):
                assert parts.resolution_fits(ctx, 0, 30_500, 1536, voxels=10_565_409) is None, backend
        parts._card_total_mib = lambda ctx: 8_192
        for backend in ("spconv", "spconv_torch"):
            # a shape beyond what the card's decode_products measurement covers (chunked.boxes_supported(voxels)):
            # planned whole, so on an 8 GB card made at 1024 like a card without boxes, and not boxed in finish
            with _Backend(backend, boxes=True, covers=11_000_000):
                assert parts.resolution_fits(ctx, 0, 43_500, 1536, voxels=12_238_927) == "card", backend
                assert parts.resolution_fits(ctx, 0, 30_500, 1536, voxels=10_565_409) is None, backend
                assert parts.chunk_for(12_238_927, 5_761) == 0 and parts.chunk_for(10_565_409, 5_761) > 0
        for backend in ("spconv", "spconv_torch"):
            with _Backend(backend, boxes=False):     # the safety net: the boy as well
                assert parts.resolution_fits(ctx, 0, 12_110, 1536, voxels=3_487_388) == "card", backend
            with _Backend(backend, boxes=True):
                assert parts.resolution_fits(ctx, 0, 12_110, 1536, voxels=3_487_388) is None, backend
                assert parts.resolution_fits(ctx, 0, 12_110, 1024, voxels=1_652_000) is None, backend
    finally:
        parts.flow_weights_mib, parts.ram_available_mib, parts._card_total_mib = weights, ram, kept


@test
def a_resumed_prop_counts_the_voxels_its_checkpoint_noted() -> None:
    """parts.tex notes the voxels upsample foresaw with the checkpoint (parts.CHECKPOINT_VOXELS, in its notes: the
    tensors stay coords, res, shape_slat, tex_slat), and runner._restore puts them back into coords_hr, so a resumed
    prop's finish counts them (parts.decode_voxels) instead of VOXELS_PER_TOKEN a token (round O: on spconv's whole
    tables a resumed 1536 tree, 17.4 M voxels counted for 12.2 M, was refused at once on a 12 GB card). The notes the
    hook is handed do not carry it; a checkpoint without it (before round O) resumes as before."""
    from pixal3d.staged import parts
    if not hasattr(parts, "CHECKPOINT_VOXELS"):
        print("  (this checkout's parts.py notes no voxels with a checkpoint (before round O): nothing to check)")
        return

    class Died(SystemExit):
        pass

    def die(prop: str, mesh: Any) -> None:
        raise Died()

    for old in (False, True):
        world = World()
        world.taps["finish"] = [die]
        try:
            world.run([request("A", request_hash="hash-A")], paired=False)
        except Died:
            pass
        foreseen = int(world.puts["A"]["coords_hr"]["voxels"][0])
        assert foreseen > 0 and world.checkpoints() == ["A"]
        if not REAL_STORE:
            notes = world.disk["A"]["notes"]
            assert notes[parts.CHECKPOINT_VOXELS] == foreseen, notes
            assert sorted(world.disk["A"]["tensors"]) == ["coords", "res", "shape_slat", "tex_slat"]
            if old:
                del notes[parts.CHECKPOINT_VOXELS]
        elif old:
            continue
        world.taps.clear()
        world.finished.clear()
        world.run([request("A", request_hash="hash-A")], resume=True, paired=False)
        assert world.states() == {"A": "done"} and world.results["A"]["result"]["resumed"], world.results
        stored = world.puts["A"]["coords_hr"]
        tokens = stored["coords"].shape[0]
        assert parts.decode_voxels(stored) == (parts.VOXELS_PER_TOKEN * tokens if old else foreseen), stored
        assert parts.CHECKPOINT_VOXELS not in world.finished["A"][1], world.finished["A"][1]
        want = {name: value for name, value in alone("A").items() if name.startswith("mesh/")}
        got = {f"mesh/{name}": getattr(world.finished["A"][0], name) for name in ("vertices", "faces", "coords",
                                                                                 "attrs")}
        assert not differing(got, want), differing(got, want)       # the same mesh either way


@test
def the_samplers_count_an_fp32_torsos_tokens_at_its_own_rate() -> None:
    """parts.sampler_mib (round O): a bf16 or fp16 torso as before, 50 MiB a thousand tokens with the slack; an fp32
    torso (the pascal profile) SAMPLER_FP32_MIB_PER_KTOKEN, above the hr samplings measured on it beyond the weights
    (the boy at 1536, 12.1k tokens: 5,114 - 2,129 MiB of proj tables = 2,985 allocated, M1's pas-a; the tree at
    ~30k tokens under the pessimistic 8 GB cap: 4,482, runs/tree-pas-hr), and above bf16's figure, which let them
    through ~0.6 GB short. Where the old cards' int8 MLP runs in row slabs (parts._mlp_slab_rows: 8,192 rows in fp32)
    the tokens beyond the slab count SAMPLER_FP32_SLABBED_MIB_PER_KTOKEN: the boy at 1536 then allocated 2,863 MiB
    beyond the weights and tables (finish/runs/pas1536-slab), the tree at 43.5k tokens is foreseen to fit a GTX 10xx's
    6,061 MiB cap; without the slabs it is not."""
    import torch
    from pixal3d.modules import precision
    from pixal3d.staged import parts
    if not hasattr(parts, "SAMPLER_FP32_MIB_PER_KTOKEN"):
        print("  (this checkout's parts.py has no fp32 sampler figure (before round O): nothing to check)")
        return

    torso = precision.torso
    try:
        precision.torso = lambda: torch.bfloat16
        bf16 = parts.sampler_mib(30_500, 1557)
        assert bf16 == parts.SAMPLER_SLACK * (1557 + parts.SAMPLER_MIB_PER_KTOKEN * 30.5)
        precision.torso = lambda: torch.float16
        assert parts.sampler_mib(30_500, 1557) == bf16
        assert parts.sampler_mib(30_500, 1572) >= 1572 + 58.2 * 30.5      # turing's measured 57.4-58.2 a thousand
        precision.torso = lambda: torch.float32
        slab_rows = getattr(parts, "_mlp_slab_rows", None)
        if slab_rows is not None:
            parts._mlp_slab_rows = lambda tokens: tokens                    # no slabs: the whole figure
        for tokens, peak in ((12_110, 2_985), (30_200, 4_482)):
            assert parts.sampler_mib(tokens, 1929) >= 1.2 * peak, (tokens, parts.sampler_mib(tokens, 1929))
        assert parts.sampler_mib(43_500, 1929) > 6_061 > parts.sampler_mib(30_200, 1929)
        assert parts.sampler_mib(43_500, 1929) > parts.SAMPLER_SLACK * (1929 + parts.SAMPLER_MIB_PER_KTOKEN * 43.5)
        if slab_rows is not None:
            parts._mlp_slab_rows = lambda tokens: min(tokens, 8_192)        # the fp32 slabs of int8mm
            assert parts.sampler_mib(5_100, 1929) == parts.SAMPLER_SLACK * (1929 + 90 * 5_100 / 1000)   # below: whole
            assert parts.sampler_mib(12_110, 1929) >= 1.2 * 2_863           # the boy at 1536, slabbed
            assert parts.sampler_mib(12_110, 1929) >= 1929 + 76.5 * 12.11 * 1.2
            assert parts.sampler_mib(43_500, 1993) < 6_061                  # the tree, the weights before their load
            tree = parts.SAMPLER_SLACK * (1993 + (90 * 8_192 + 52 * (43_500 - 8_192)) / 1000)
            assert parts.sampler_mib(43_500, 1993) == tree, parts.sampler_mib(43_500, 1993)
            assert parts.sampler_mib(43_500, 1929) >= 1.2 * (1936 + 44 * 43.5 + 578 - 1929) + 1929
    finally:
        precision.torso = torso
        if slab_rows is not None:
            parts._mlp_slab_rows = slab_rows


@test
def the_pair_keeps_nothing_where_the_whole_table_decode_would_not_fit_beside_the_texture_network() -> None:
    """parts.pair_keep with spconv's figures: the RTX 2070's ork at 1024 (5.14 M voxels; the caps 6,813 for the
    decode, 7,113 for the parts; its int8 texture network 1,572 MiB) kept the texture network beside both decoders
    under flex_gemm's box figures and its first decode ran out of memory (round N, 2070-u6: 1,572 + 1,810 + 0.61 a
    thousand voxels = 6,515 MiB of a 6,813 cap). Counted on spconv's whole tables, nothing stays; where the decode
    runs in boxes the texture network may stay again: on spconv that is a shape whose whole-table decode does not
    fit (8.6 M voxels under the 2070's caps; the 2070's ork at 1024 fits whole and is decoded whole, as before round
    O). On the pessimistic 8 GB caps a boy-sized prop keeps nothing either (5,579 MiB counted against 5,237: the
    replay fitted it with 127 MiB to spare, lean). tail_room counts the same decisions: exactly, with the RAM put
    at 60,000 MiB so that this PC's own does not clamp both sides."""
    import torch
    from pixal3d.staged import parts
    from pixal3d.staged.runner import PropState
    if not hasattr(parts, "decode_figures"):
        print("  (this checkout's parts.py has no backend figures (before round O): nothing to check)")
        return

    class Loader:
        safety_mib = 300

        def __init__(self, cap: int, headroom: int = 12_000):
            self.cap, self.room = cap, headroom

        def stats(self) -> dict:
            return {"cap_mib": self.cap}

        def headroom_mib(self) -> int:
            return self.room

        def get(self, name: str) -> Any:
            return object() if name == "tex_flow.sv" else None

        def size_mib(self, name: str) -> int | None:
            return {"tex_flow.sv": 1_572, "shape_dec": 905, "tex_dec": 905}.get(name)

    class Store:
        def __init__(self, voxels: int, tokens: int):
            self.voxels, self.tokens = voxels, tokens

        def get_small(self, prop_id: str, key: str) -> dict:
            return {"coords": torch.zeros(self.tokens, 4, dtype=torch.int32), "res": torch.tensor([1024]),
                    "voxels": torch.tensor([self.voxels])}

    def rule(cap: int, voxels: int, tokens: int = 12_500) -> frozenset:
        ctx = types.SimpleNamespace(loader=Loader(cap), store=Store(voxels, tokens), part="tex", hooks=None)
        return parts.pair_keep(ctx, PropState(req=request("A")), PropState(req=request("E")), [])

    def tail(voxels: int) -> int:
        """The room a finish step may keep with one prop of `voxels` voxels still to decode, on a card that leaves
        the 2070's finish decode cap (headroom 7,613 less the finish's 800 of reserves = 6,813)."""
        ctx = types.SimpleNamespace(loader=Loader(linux_2070, headroom=7_613), store=Store(voxels, 12_500))
        return parts.tail_room(ctx, [PropState(req=request("A"))], 0)

    linux_2070, pessimistic = 7_113, 6_061          # the parts' caps; the decode's are 300 MiB less (card_limits)
    ram = parts.ram_available_mib
    parts.ram_available_mib = lambda: 60_000
    try:
        with _Backend("flex_gemm", boxes=True):     # the figures the 2070 ran with in round N
            assert "tex_flow.sv" in rule(linux_2070, 5_136_000)
        # tail_room, exactly: 7,613 - 800 - 1.1 x finish_mib(8.6 M voxels, both decoders) - 512 (HOLD_SLACK_MIB):
        # in boxes 1,810 + 0.22 x 8,600 + a 2 M box's 660 (spconv) / 840 (the products path); on whole tables nothing
        boxed_room = {"spconv": 1_502, "spconv_torch": 1_304}
        for backend in ("spconv", "spconv_torch"):
            with _Backend(backend, boxes=False):
                assert rule(linux_2070, 5_136_000) == frozenset(), backend
                assert rule(pessimistic, 3_487_388) == frozenset(), backend
                assert rule(linux_2070, 8_600_000) == frozenset(), backend
                assert tail(8_600_000) == 0, (backend, tail(8_600_000))
            with _Backend(backend, boxes=True):
                # the 2070's ork at 1024 fits whole: decoded whole as before, both decoders on the card, nothing
                # kept beside it
                assert parts.chunk_for(5_136_000, 6_813) == 0 and parts.decoders_fit(5_136_000, 6_813), backend
                assert rule(linux_2070, 5_136_000) == frozenset(), backend
                # 8.6 M voxels do not fit whole: in boxes, and the texture network stays beside them
                assert parts.chunk_for(8_600_000, 6_813) == parts.CHUNK_VOXELS, backend
                assert rule(linux_2070, 8_600_000) == frozenset({"tex_flow.sv"}), (backend, rule(linux_2070,
                                                                                                8_600_000))
                assert tail(8_600_000) == boxed_room[backend] > 0, (backend, tail(8_600_000))
    finally:
        parts.ram_available_mib = ram


@test
def the_memory_of_the_card_and_of_the_ram_lower_the_resolution_of_a_1536_prop() -> None:
    from pixal3d.staged import parts

    full = World()
    full.run([request("B")])
    assert full.states() == {"B": "done"}
    stored = full.puts["B"]["coords_hr"]
    assert int(stored["res"][0]) == 1536
    voxels, tokens_1536 = int(stored["voxels"][0]), stored["coords"].shape[0]
    assert voxels > 0 and "memory_cap" not in full.finished["B"][1]

    # the card: the decode phase of `finish` gets 300 MiB less than the cap in force (the real loader on the CPU
    # caps nothing, so the limits are stood in for); make the closing of this shape's holes - what bounds a big
    # shape's finish, its decode running in boxes - need a little more than that at 1536, so that 1408 (0.84 of
    # the voxels) is the first resolution that fits
    limit = 6068
    finish_limit = limit - 300
    kept, kept_limits = parts.FILL_MIB_PER_KVOXEL, parts.card_limits
    parts.FILL_MIB_PER_KVOXEL = finish_limit / 1.1 * 1000 / voxels * 1.01
    parts.card_limits = lambda ctx: (finish_limit, limit)
    try:
        world = World()
        world.run([request("B")])
        assert world.states() == {"B": "done"}, world.results
        stored = world.puts["B"]["coords_hr"]
        assert int(stored["res"][0]) == 1408, stored["res"]
        note = world.finished["B"][1]["memory_cap"]
        assert note == {"by": "card", "resolution": 1408, "without": 1536, "tokens": stored["coords"].shape[0]}, note
        assert world.results["B"]["result"]["resolution"] == 1408
        # the same prop made at that resolution by the token cap alone is the same prop
        same = World()
        same.run([request("B", max_num_tokens=tokens_1536)])
        assert int(same.puts["B"]["coords_hr"]["res"][0]) == 1408
        assert "memory_cap" not in same.finished["B"][1]
        assert not differing(world.signature("B"), same.signature("B"))
    finally:
        parts.FILL_MIB_PER_KVOXEL, parts.card_limits = kept, kept_limits
    if not REAL_LOADER:         # the fake loader answers the cap it was given: the limits come from it
        seen: list = []
        world = World()
        world.taps["upsample"] = [lambda **info: seen.append(parts.card_limits(CURRENT.engine._ctx))]
        world.run([request("A")])
        assert seen == [(world.limit - 300, world.limit)], seen

    # the RAM: the finish hook would leave less than the floor at 1536 (the fake meshes are tiny: the hook's need
    # per voxel is made large so that the resolutions are told apart), not at 1408
    kept_ram, kept_slope = parts.ram_available_mib, parts.HOOK_RAM_MIB_PER_MVOXEL
    parts.HOOK_RAM_MIB_PER_MVOXEL = 1e9
    parts.ram_available_mib = lambda: int(parts.RAM_FLOOR_MIB + parts.hook_ram_mib(int(voxels * 0.9)))
    try:
        world = World()
        world.run([request("B")])
        assert world.states() == {"B": "done"}, world.results
        note = world.finished["B"][1]["memory_cap"]
        assert note["by"] == "ram" and note["resolution"] == 1408 and note["without"] == 1536, note
        # a 1024 prop is never lowered, whatever the memory says: it is made and the note is not written
        world = World()
        world.run([request("A")])
        assert world.states() == {"A": "done"} and "memory_cap" not in world.finished["A"][1]
        assert int(world.puts["A"]["coords_hr"]["res"][0]) == 1024
    finally:
        parts.ram_available_mib, parts.HOOK_RAM_MIB_PER_MVOXEL = kept_ram, kept_slope


class StepHooks(FakeHooks):
    """FakeHooks whose finish hands the rest back as steps - two on the GPU thread, two on the worker - each
    recording where and when it ran; the result and the finished mesh are FakeHooks.finish's."""

    sleep = 0.0                 # seconds a CPU step takes
    cancel_in_cpu1 = False      # the first CPU step asks for a cancel
    gates: dict = {}            # (prop id, CPU step) -> threading.Event the step waits for before it ends: a test
                                # holds a step open until the GPU thread got somewhere, whatever the machine's load
    GATE_WAIT_S = 30.0          # an Event never set fails the step (the runner waited for it: no hang)

    def __init__(self, world: "World"):
        super().__init__(world)
        self.trace: list[tuple] = []        # (prop id, step, thread name, started, ended)
        self.fail_in: dict[tuple, list] = {}    # (prop id, step) -> what its next runs raise
        self.alive = 0
        self.most_alive = 0

    def finish(self, req: Any, mesh: Any, notes: dict) -> Any:
        from pixal3d.staged.types import FinishSteps

        self.world.tap("finish", prop=req.id, mesh=mesh)
        self.alive += 1
        self.most_alive = max(self.most_alive, self.alive)
        state = {"mesh": mesh, "notes": copy.deepcopy(notes)}

        def step(name: str) -> Callable[[dict], None]:
            def run(state: dict) -> None:
                started = time.perf_counter()
                self.world.tap("hook_step", prop=req.id, step=name)
                pending = self.fail_in.get((req.id, name))
                if pending:
                    raise pending.pop(0)
                if name.startswith("cpu"):
                    if name == "cpu1" and self.cancel_in_cpu1:
                        self.world.cancel = True
                    gate = self.gates.get((req.id, name))
                    if gate is not None and not gate.wait(self.GATE_WAIT_S):
                        raise AssertionError(f"{req.id} {name}: the GPU thread never got where this step waits for")
                    time.sleep(self.sleep)
                state[name] = True
                self.trace.append((req.id, name, threading.current_thread().name, started, time.perf_counter()))
            return run

        def result(state: dict) -> dict:
            assert all(state.get(name) for name in ("gpu1", "cpu1", "gpu2", "cpu2")), sorted(state)
            self.alive -= 1
            self.world.finished[req.id] = (state["mesh"], state["notes"])
            return {"mode": "multi" if req.multi else "single", "views": req.payload["views"], "warning": None,
                    "ss_retries": state["notes"].get("ss_retries", 0)}

        return FinishSteps(steps=[("gpu", step("gpu1")), ("cpu", step("cpu1")), ("gpu", step("gpu2")),
                                  ("cpu", step("cpu2"))], state=state, result=result)


class RoomHooks(StepHooks):
    """StepHooks whose first GPU step keeps `hold` MiB on the card when the room the runner wrote allows it
    (state["card_mib"]) and whose second lets go; the room written before every step and every release are kept."""
    hold = 0

    def __init__(self, world: "World"):
        super().__init__(world)
        self.rooms: list[tuple] = []        # (prop id, step, state["room_mib"] as the step found it)
        self.released: list[str] = []

    def finish(self, req: Any, mesh: Any, notes: dict) -> Any:
        steps = super().finish(req, mesh, notes)
        names = ("gpu1", "cpu1", "gpu2", "cpu2")
        wrapped = []
        for name, (kind, fn) in zip(names, steps.steps):
            def around(state: dict, fn: Any = fn, name: str = name) -> None:
                self.rooms.append((req.id, name, state.get("room_mib")))
                fn(state)
                if name == "gpu1" and self.hold and int(state.get("room_mib") or 0) >= self.hold:
                    state["card_mib"] = self.hold
                if name == "gpu2":
                    state.pop("card_mib", None)
            wrapped.append((kind, around))
        steps.steps = wrapped

        def release(state: dict) -> None:
            self.released.append(req.id)
            state.pop("card_mib", None)

        steps.release = release
        return steps


class CpuFirstHooks(FakeHooks):
    """FakeHooks whose finish hands back steps that begin on the worker, as the hub's do (the cuBVH build), then
    one on the card, then the worker again: cpu1, gpu1, cpu2. `wait_for_previous` makes finish (called on the
    GPU thread at the decode) wait until the prop before has run its first step, so that the boundary that
    follows finds that prop's GPU step ready to run."""
    wait_for_previous = False
    first_sleep = 0.0           # seconds the first step takes
    last_waits_for = 0          # the last step waits (LAST_WAIT_S at most) until this many props had their finish
    gpu_sleep = 0.0             # seconds the GPU step takes
    LAST_WAIT_S = 10.0

    def __init__(self, world: "World"):
        super().__init__(world)
        self.trace: list[tuple] = []        # (prop id, step, thread name, started, ended)
        self.order: list[str] = []          # props as their finish was called
        self.first_done: dict[str, threading.Event] = {}
        self.alive = 0
        self.most_alive = 0

    def finish(self, req: Any, mesh: Any, notes: dict) -> Any:
        from pixal3d.staged.types import FinishSteps

        self.world.tap("finish", prop=req.id, mesh=mesh)
        if self.wait_for_previous and self.order:
            assert self.first_done[self.order[-1]].wait(5.0), self.order
        self.order.append(req.id)
        self.first_done[req.id] = threading.Event()
        self.alive += 1
        self.most_alive = max(self.most_alive, self.alive)
        state = {"mesh": mesh, "notes": copy.deepcopy(notes)}

        def step(name: str) -> Callable[[dict], None]:
            def run(state: dict) -> None:
                started = time.perf_counter()
                if name == "cpu1":
                    time.sleep(self.first_sleep)
                if name == "cpu2":
                    deadline = time.monotonic() + self.LAST_WAIT_S
                    while len(self.order) < self.last_waits_for and time.monotonic() < deadline:
                        time.sleep(0.005)
                if name == "gpu1":
                    time.sleep(self.gpu_sleep)
                state[name] = True
                self.trace.append((req.id, name, threading.current_thread().name, started, time.perf_counter()))
                if name == "cpu1":
                    self.first_done[req.id].set()
            return run

        def result(state: dict) -> dict:
            assert all(state.get(name) for name in ("cpu1", "gpu1", "cpu2")), sorted(state)
            self.alive -= 1
            self.world.finished[req.id] = (state["mesh"], state["notes"])
            return {"mode": "multi" if req.multi else "single", "views": req.payload["views"], "warning": None,
                    "ss_retries": state["notes"].get("ss_retries", 0)}

        return FinishSteps(steps=[("cpu", step("cpu1")), ("gpu", step("gpu1")), ("cpu", step("cpu2"))],
                           state=state, result=result)


@test
def a_fresh_tails_first_cpu_step_waits_for_the_boundarys_gpu_steps_while_props_remain() -> None:
    """A tail that has run no step yet and begins on the worker is handed over after the GPU steps of the other
    tails at that boundary, not before them (what its first step makes - the hub's cuBVH tree - is needed one
    texture later, while those GPU steps let go of an older prop's: two trees in RAM, not three). The last
    prop's tail, with nothing to wait for, is handed over at once. The first step sleeps so that it is still
    running at the pump before the next prop's texture, and the GPU step after it runs at the next boundary."""
    CpuFirstHooks.wait_for_previous, CpuFirstHooks.gpu_sleep, CpuFirstHooks.first_sleep = True, 0.2, 0.3
    try:
        world = World()
        world.run(requests("AEB"), hooks=CpuFirstHooks)
        assert world.states() == dict.fromkeys("AEB", "done"), world.results
        expect_alone(world, "AEB")
        first, second, third = world.hooks.order
        when = {(prop, name): (started, ended) for prop, name, _, started, ended in world.hooks.trace}
        assert all((prop, name) in when for prop in "AEB" for name in ("cpu1", "gpu1", "cpu2")), sorted(when)
        # the second prop's first step started after the first prop's GPU step had run at that boundary
        assert when[(second, "cpu1")][0] > when[(first, "gpu1")][1], (first, second, when)
        # the last prop's first step was handed over before the second prop's GPU step ran at its boundary (the
        # worker starts it while that step sleeps)
        assert when[(third, "cpu1")][0] < when[(second, "gpu1")][1], (second, third, when)
        main = threading.current_thread().name
        for prop, name, thread, *_ in world.hooks.trace:
            assert (thread == main) == name.startswith("gpu"), (prop, name, thread)
    finally:
        CpuFirstHooks.wait_for_previous, CpuFirstHooks.gpu_sleep, CpuFirstHooks.first_sleep = False, 0.0, 0.0


@test
def a_prop_in_its_last_step_no_longer_counts_as_in_flight() -> None:
    """IN_FLIGHT bounds the props whose steps hold their mesh and textures in RAM; a prop in its last step (the
    hub's export) is not one of them, so a fourth prop is decoded while three write their files. The last steps
    wait for the fourth prop's decode rather than for a fixed time: with the real loader (a garbage collection at
    every load, drop and trim) props came ~0.25 s apart, and a 0.5 s last step ended about when the third was
    decoded, so the count depended on the PC's pace; an engine that counted those props would hold the fourth
    decode until the wait gives up, and find 3."""
    from pixal3d.staged import runner

    assert runner.IN_FLIGHT == 3, runner.IN_FLIGHT
    CpuFirstHooks.last_waits_for = 4
    try:
        world = World()
        world.run(requests("CAEB"), hooks=CpuFirstHooks)
        assert world.states() == dict.fromkeys("CAEB", "done"), world.results
        expect_alone(world, "CAEB")
        assert world.hooks.most_alive == 4, world.hooks.most_alive
    finally:
        CpuFirstHooks.last_waits_for = 0


def _bare_runner(alive: list) -> Any:
    """A StagedRunner on stand-ins with nothing but tails to move: `alive` the props of its wave."""
    import types as pytypes
    from pixal3d.staged import parts
    from pixal3d.staged.runner import PartContext, StagedRunner

    class Loader:
        def set_cap(self, *args: Any, **kwargs: Any) -> int:
            return 0

        def trim(self) -> None:
            pass

    class Store:
        def close_prop(self, prop_id: str) -> None:
            pass

    events: list = []
    ctx = PartContext(engine=None, loader=Loader(), store=Store(), hooks=None,
                      options=pytypes.SimpleNamespace(spill=False), emit=events.append, cancelled=lambda: False,
                      pipeline_args={}, device="cpu")
    runner = StagedRunner(ctx, parts)
    runner._wave_now = alive
    return runner


@test
def after_the_last_decode_the_tail_with_the_most_steps_left_runs_its_gpu_step_first() -> None:
    """Once no prop of the wave is left to decode, the GPU steps run one at a time, the tail with the most steps
    left first (a geometry before a bake: it hands the worker the longer chain), the CPU steps collected and handed
    over between two GPU steps; while props remain to be decoded the tails keep their own order."""
    from pixal3d.staged.runner import PropState, _Tail
    from pixal3d.staged.types import FinishSteps

    def tails(runner: Any, order: list) -> None:
        for name, index in (("X", 3), ("Y", 1), ("Z", 1)):      # X at its bake, Y and Z at their geometry
            def step(label: str, name: str = name) -> Callable[[dict], None]:
                return lambda state: order.append((name, label, threading.current_thread().name))
            steps = FinishSteps(steps=[("cpu", step("bvh")), ("gpu", step("geometry")), ("cpu", step("unwrap")),
                                       ("gpu", step("bake")), ("cpu", step("export"))],
                                state={}, result=lambda state: {})
            prop = PropState(req=request("A" + name))
            prop.part, prop.state = "finish", "working"
            runner._tails.append(_Tail(prop, steps, index=index))

    main = threading.current_thread().name
    order: list = []
    runner = _bare_runner([])
    tails(runner, order)
    runner._pump_tails(until=lambda: not runner._tails)
    runner._worker.shutdown(wait=True)
    gpu = [(name, label) for name, label, thread in order if thread == main]
    assert gpu[:3] == [("Y", "geometry"), ("Z", "geometry"), ("X", "bake")], gpu
    assert sorted(gpu) == sorted([("X", "bake"), ("Y", "geometry"), ("Y", "bake"), ("Z", "geometry"),
                                  ("Z", "bake")]), gpu
    assert not runner._tails

    order = []
    waiting = PropState(req=request("A"))
    waiting.part = "tex"                                        # still to be decoded: the tails' own order
    runner = _bare_runner([waiting])
    tails(runner, order)
    runner._pump_tails(until=lambda: True)
    runner._worker.shutdown(wait=True)
    gpu = [(name, label) for name, label, thread in order if thread == main]
    assert gpu == [("X", "bake"), ("Y", "geometry"), ("Z", "geometry")], gpu


@test
def a_network_kept_for_the_next_prop_and_dropped_at_a_failure_is_read_ahead_again() -> None:
    """runner._drop_extra (a failure: the retry must find the card as it would without what was kept) reads the
    largest network it lets go of into the file cache again, as _set_aside does: the next prop of the group loads
    it soon, and from the disk a flow takes 1.1-1.8 s against 0.4 s from the cache."""
    world = World()
    world.headroom, world.limit, world.sizes = 12_000, 20_000, dict(CARD_SIZES)
    world.fail_step[("finish", "C", 1)] = [oom()]
    world.run(requests("ACBD"))
    assert world.states() == dict.fromkeys("ACBD", "done"), world.results
    expect_alone(world, "ACBD")
    log = world.log
    failed = next(index for index, entry in enumerate(log) if entry[:5] == ("event", "step", "finish", "C", 1))
    retry = next(index for index, entry in enumerate(log) if index > failed and entry[0] == "set_cap")
    between = log[failed:retry]
    dropped = [entry[1] for entry in between if entry[0] == "drop"]
    ahead = [entry[1] for entry in between if entry[0] == "prefetch"]
    if REAL_LOADER:
        return              # the worktree's own loader on the CPU keeps nothing: nothing is dropped
    assert dropped == ["tex_flow.mv"] and ahead == ["tex_flow.mv"], (dropped, ahead)


@test
def the_paired_finish_reads_its_decoders_ahead_before_the_next_kinds_texture_network() -> None:
    """runner._pair: the files read ahead as a texture group begins are the finish's decoders first (every prop of
    the group loads them before the next kind's texture network: in round N's six-prop batch the first finish read
    them from the disk, 1.77 + 1.74 s, while the read ahead had gone to the single-view texture network), then the
    next group's (the order of the whole batch: paired_finish_decodes_each_prop_right_after_its_texture)."""
    world = World()
    world.run(requests("ACBD"))
    assert world.states() == dict.fromkeys("ACBD", "done"), world.results
    ahead = [entry[1] for entry in world.entries("prefetch")]
    begins = ahead.index("tex_flow.mv") + 1                 # hr's last group asked for the multi-view texture flow
    assert ahead[begins:begins + 3] == ["shape_dec", "tex_dec", "tex_flow.sv"], ahead
    log = world.log
    asked = next(index for index, entry in enumerate(log) if entry[:2] == ("prefetch", "shape_dec"))
    first_finish = next(index for index, entry in enumerate(log) if entry[:3] == ("event", "prop_start", "finish"))
    assert asked < first_finish, "the decoders are asked for before the first finish loads them"
    expect_alone(world, "ACBD")


@test
def the_pair_counts_what_the_steps_of_a_bulky_prop_reserve_through_pytorch() -> None:
    """parts.pair_keep counts, for this prop and for each prop in its steps, the native reserve and what the
    GLB steps reserve through PyTorch (steps_torch_mib: the hook's figure up to 15 M faces, more beyond): on a card
    that leaves 7.2 GiB, an int8 texture network (1,557 MiB) stays beside the decode of a 1536 prop only when the
    bake of the 21.5 M-face prop in its steps fits beside it as well - in round I's run it did not, the step ran
    out of memory and ran again with the network gone (re-read from the disk)."""
    import torch
    from pixal3d.staged import parts
    from pixal3d.staged.runner import PropState

    sizes = {"tex_flow": 1557, "shape_dec": 905, "tex_dec": 905}

    class Loader:
        safety_mib = 300

        def __init__(self, cap: int):
            self.cap = cap

        def stats(self) -> dict:
            return {"cap_mib": self.cap}

        def headroom_mib(self) -> int:
            return 12_000

        def get(self, name: str) -> Any:
            return object() if name == "tex_flow.sv" else None

        def size_mib(self, name: str) -> int | None:
            return sizes.get(name.split(".")[0])

    class Store:
        def get_small(self, prop_id: str, key: str) -> dict:
            return {"coords": torch.zeros(31_000, 4, dtype=torch.int32), "res": torch.tensor([1536]),
                    "voxels": torch.tensor([5_000_000])}    # this prop's own steps: 11 M faces foreseen

    def rule(cap: int, natives: tuple) -> frozenset:
        ctx = types.SimpleNamespace(loader=Loader(cap), store=Store(), part="tex", hooks=None)
        return parts.pair_keep(ctx, PropState(req=request("A")), PropState(req=request("E")), list(natives))

    ork, dragon, knight = parts.glb_reserve(21_500_000), parts.glb_reserve(18_300_000), parts.glb_reserve(14_000_000)
    assert parts.reserve_faces(ork) // 100_000 == 215
    assert parts.steps_torch_mib(None, None, 14_000_000) == parts.HOOK_TORCH_MIB
    assert parts.steps_torch_mib(None, None, 21_500_000) > parts.HOOK_TORCH_MIB
    # a card whose cap for `tex` is 5,700 MiB: the steps of round I's two bulkiest props do not fit beside the
    # texture network (the ork's 2,890 + 1,680, the dragon's 2,698 + 1,500, with the network's 1,557), the knight's do
    assert rule(5_700, (ork,)) == frozenset() and rule(5_700, (dragon, knight)) == frozenset()
    assert rule(5_700, (knight,)) == frozenset({"tex_flow.sv"})
    # the full RTX 3060 keeps everything, beside the bulkiest prop's steps too
    assert rule(10_666, (ork, dragon)) == frozenset({"tex_flow.sv", "shape_dec", "tex_dec"})


@test
def the_pair_leaves_the_next_samplings_proj_cache_its_room() -> None:
    """parts.pair_keep keeps the decoders for the next prop's finish only when they fit beside that prop's texture
    sampling as it will run: its sampler and the kept proj_linear answers (one [tokens, 1536] bf16 table a block)
    of the blocks the cap in force has room for beside it (the rule of parts.proj_cache_blocks). On the full RTX
    3060 a next prop of 44 k tokens keeps its cache (4.2 GB with the margin) and the decoders give way; so they do
    to a flow of 60 blocks, which keeps the answers of the 31 that fit; a prop whose sampler leaves no room for a
    single table keeps none and leaves the decoders their room, as before; 36 k tokens fit all three with the int8
    network (the dragon's texture at 29 k: 7,045 MiB allocated with the cache and both decoders beside it)."""
    import torch
    from pixal3d.staged import parts
    from pixal3d.staged.runner import PropState

    sizes = {"tex_flow": 1557, "shape_dec": 905, "tex_dec": 905}

    class Projecting(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._proj_cache = None
            self.proj_linear = torch.nn.Linear(4, 1536, dtype=torch.bfloat16, device="meta")

    def flow(blocks: int) -> torch.nn.Module:
        return torch.nn.Sequential(*[Projecting() for _ in range(blocks)])

    class Loader:
        safety_mib = 300

        def __init__(self, network: Any):
            self.network = network

        def stats(self) -> dict:
            return {"cap_mib": 10_666}

        def headroom_mib(self) -> int:
            return 12_000

        def get(self, name: str) -> Any:
            return self.network if name == "tex_flow.sv" else None

        def size_mib(self, name: str) -> int | None:
            return sizes.get(name.split(".")[0])

    class Store:
        def __init__(self, tokens: int):
            self.tokens = tokens

        def get_small(self, prop_id: str, key: str) -> dict:
            return {"coords": torch.zeros(self.tokens, 4, dtype=torch.int32), "res": torch.tensor([1536]),
                    "voxels": torch.tensor([5_000_000])}

    def rule(network: Any, tokens: int) -> frozenset:
        ctx = types.SimpleNamespace(loader=Loader(network), store=Store(tokens), part="tex", hooks=None)
        return parts.pair_keep(ctx, PropState(req=request("A")), PropState(req=request("E")), [])

    everything = frozenset({"tex_flow.sv", "shape_dec", "tex_dec"})
    margin, parts.PROJ_CACHE_MARGIN_MIB = parts.PROJ_CACHE_MARGIN_MIB, 1_536     # the figures below are for this one
    try:
        assert parts.proj_cache_mib(flow(30), 36_000) > 3_000
        assert rule(object(), 36_000) == everything                     # no proj cache: as before
        assert rule(flow(30), 36_000) == everything                     # the cache, the sampler and the decoders fit
        assert rule(flow(30), 44_000) == frozenset({"tex_flow.sv"})     # the cache is kept; the decoders give way
        assert rule(flow(60), 44_000) == frozenset({"tex_flow.sv"})     # 31 of 60 blocks keep theirs
        assert parts.proj_cache_count(parts.sampler_mib(110_000, 1557),
                                      parts.proj_cache_tables_mib(flow(30), 110_000), 10_666) == 0
        assert rule(flow(30), 110_000) == everything                    # no room for a table: none is kept
        assert parts.next_sampler_mib(None, 36_000, 10_666) == parts.sampler_mib(36_000)
        sampler, tables = parts.sampler_mib(44_000, 1557), parts.proj_cache_tables_mib(flow(60), 44_000)
        assert parts.proj_cache_count(sampler, tables, 10_666) == 31
        assert parts.next_sampler_mib(flow(60), 44_000, 10_666, 1557) == \
            sampler + parts.PROJ_CACHE_SLACK * sum(tables[:31])
    finally:
        parts.PROJ_CACHE_MARGIN_MIB = margin


@test
def the_flows_keep_the_proj_linear_answers_of_as_many_blocks_as_the_cap_has_room_for() -> None:
    """parts.proj_cache_blocks: the first K blocks of a flow keep their proj_linear answer, K as many as fit beside
    the sampler under the cap in force with the margin (not all 30 or none): all of them on the full RTX 3060, some
    on a 7-8 GB card's cap, none on the ladder's tight rung, on the CPU or with the cap lifted. With an fp32 torso
    (the pascal profile) the sampler beside the tables counts its tokens twice as wide (proj_cache_sampler_mib), an
    fp16 one (turing) as bf16, and next_sampler_mib counts the same blocks. proj_cache_limit reads the count off a
    conditioning (True for all, none in a zero pass). In a batch ss, lr, hr and tex mark their conditional pass with
    the count, the zero pass never, and every sampling attempt drops its tables when it ends: after its draws, after
    an out-of-memory (the tight retry runs without them), a cancel or a failure."""
    import torch
    from pixal3d.modules import precision
    from pixal3d.modules.attention.proj_attention import proj_cache_limit
    from pixal3d.staged import parts

    class Projecting(torch.nn.Module):
        def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
            super().__init__()
            self._proj_cache = None
            self.proj_linear = torch.nn.Linear(4, 1536, dtype=dtype, device="meta")

    flow = torch.nn.Sequential(*[Projecting() for _ in range(30)])
    table = 30_000 * 1536 * 2 / 2**20                  # MiB of one block's answer at 30 k tokens (the ork)

    class Loader:
        safety_mib = 300

        def __init__(self, cap: int | None, weights: int):
            self.cap, self.weights = cap, weights

        def stats(self) -> dict:
            return {"cap_mib": self.cap}

        def size_mib(self, name: str) -> int | None:
            return self.weights if name.startswith("hr_flow.") else None

    def blocks(cap: int | None, mode: str = "normal", tokens: int = 30_000, network: Any = flow,
               weights: int = 1557) -> int:
        ctx = types.SimpleNamespace(loader=Loader(cap, weights), part="hr")
        return parts.proj_cache_blocks(ctx, network, tokens, "hr", mode)

    torso = precision.torso
    precision.torso = lambda: torch.bfloat16          # the figures below are the ampere profile's
    try:
        sampler = parts.sampler_mib(30_000, 1557)
        assert parts.proj_cache_sampler_mib(30_000, 1557) == sampler
        assert parts.proj_cache_tables_mib(flow, 30_000) == [table] * 30
        assert blocks(10_666) == 30                                     # the full RTX 3060
        on_8gb = int((6_368 - sampler - parts.PROJ_CACHE_MARGIN_MIB) // (parts.PROJ_CACHE_SLACK * table))
        assert 0 < on_8gb < 30 and blocks(6_368) == on_8gb, (blocks(6_368), on_8gb)     # a 7.2 GiB card's cap
        assert blocks(int(sampler + parts.PROJ_CACHE_MARGIN_MIB)) == 0     # no room for one table
        assert blocks(10_666, "tight") == blocks(10_666, "uncapped") == blocks(None) == 0
        assert blocks(10_666, tokens=0) == 0

        # an fp16 torso (turing) counts as bf16; an fp32 one (pascal) twice the tokens beside its fp32 tables: a
        # GTX 1080 Ti's cap with the ork at 1536 keeps 14 blocks where sampler_mib's figure would leave room for 16
        # (24 before round O, when sampler_mib counted an fp32 torso's tokens as bf16's)
        precision.torso = lambda: torch.float16
        assert parts.proj_cache_sampler_mib(30_000, 1557) == sampler and blocks(6_368) == on_8gb
        precision.torso = lambda: torch.float32
        wide = torch.nn.Sequential(*[Projecting(torch.float32) for _ in range(30)])
        pascal = parts.proj_cache_sampler_mib(30_500, 1917)
        assert pascal == parts.SAMPLER_SLACK * (1917 + 2 * parts.SAMPLER_MIB_PER_KTOKEN * 30.5)
        tables = parts.proj_cache_tables_mib(wide, 30_500)
        assert tables == [30_500 * 1536 * 4 / 2**20] * 30
        assert blocks(9_640, tokens=30_500, network=wide, weights=1917) == 14
        fp32_rate = getattr(parts, "SAMPLER_FP32_MIB_PER_KTOKEN", None)
        assert parts.proj_cache_count(parts.sampler_mib(30_500, 1917), tables, 9_640) == (24 if fp32_rate is None
                                                                                           else 16)
        if fp32_rate is not None:
            assert parts.sampler_mib(30_500, 1917) == parts.SAMPLER_SLACK * (1917 + fp32_rate * 30.5)
        assert parts.next_sampler_mib(wide, 30_500, 9_640, 1917) == \
            pascal + parts.PROJ_CACHE_SLACK * sum(tables[:14])
        assert parts.next_sampler_mib(None, 30_500, 9_640, 1917) == pascal
    finally:
        precision.torso = torso
    assert proj_cache_limit({"proj_cache": 7}, 30) == 7 and proj_cache_limit({"proj_cache": True}, 30) == 30
    assert proj_cache_limit({"proj_cache": 99}, 30) == 30 and proj_cache_limit({"proj": None}, 30) == 0
    assert proj_cache_limit({"proj_cache": 7, "zero": True}, 30) == 0 and proj_cache_limit((1, 2), 30) == 0

    # in a batch: what each sampling attempt marks its conditioning with, and the drop that ends it (the worktree's
    # own loader on the CPU has no cap to judge by: no block keeps its table, every attempt still drops)
    full = None if REAL_LOADER else 30
    asked: list[tuple] = []
    sample, drop, tables_of = FakeSampler.sample, parts._drop_proj_cache, parts.proj_cache_tables_mib

    def spy(self: Any, model: Any, noise: Any, cond: Any = None, neg_cond: Any = None, **kwargs: Any) -> Any:
        asked.append(("sample", CURRENT.now, self.stage, cond.get("proj_cache"), (neg_cond or {}).get("proj_cache")))
        return sample(self, model, noise, cond, neg_cond, **kwargs)

    def dropped(ctx: Any, network: Any, part: str, prop: Any, count: int) -> None:
        asked.append(("drop", (part, prop.id), count))
        drop(ctx, network, part, prop, count)

    def attempts() -> list[tuple]:
        """(prop-part, sampler stage, count) of each sampling attempt in order; each one dropped once, after it."""
        made = []
        assert len(asked) % 2 == 0, asked
        for (kind, now, stage, kept, zero), ended in zip(asked[::2], asked[1::2]):
            assert kind == "sample" and ended[0] == "drop", (kind, now, ended)
            assert ended[1] == now and ended[2] == (kept or 0), (now, kept, ended)
            assert zero is None, (stage, now)               # the zero pass never keeps
            made.append((now, stage, kept))
        return made

    def batch(names: str, setup: Callable[[World], Any]) -> tuple[World, list[tuple]]:
        asked.clear()
        world = World()
        world.limit = 20_000
        setup(world)
        world.run(requests(names))
        return world, attempts()

    parts.proj_cache_tables_mib = lambda network, tokens: [1.0] * 30 if "_flow." in getattr(network, "name", "") \
        else tables_of(network, tokens)
    parts._drop_proj_cache = dropped
    FakeSampler.sample = spy
    try:
        # the tight attempt after an out-of-memory runs with none; the results are those of the props made alone
        world, made = batch("AE", lambda world: world.fail_step.update({("ss", "A", 2): [oom()],
                                                                        ("hr", "E", 3): [oom()]}))
        assert world.states() == {"A": "done", "E": "done"}, world.results
        expect_alone(world, "AE")
        seen: dict[tuple, list] = {}
        for now, stage, kept in made:
            seen.setdefault((stage, now), []).append(kept)
        assert seen[("ss", ("ss", "A"))] == [full, None], seen      # the tight attempt keeps none
        assert seen[("ss", ("ss", "E"))] == [full], seen
        assert seen[("shape", ("hr", "E"))] == [full, None] and seen[("shape", ("hr", "A"))] == [full], seen
        assert seen[("shape", ("lr", "A"))] == [full] and seen[("tex", ("tex", "A"))] == [full], seen

        # a cancel at a texture step, an error at a detail step: the attempt still drops its tables
        world, made = batch("A", lambda world: setattr(world, "cancel_at", ("tex", "A", 5)))
        assert world.states() == {"A": "cancelled"} and made[-1] == (("tex", "A"), "tex", full), (world.results, made)
        world, made = batch("A", lambda world: world.fail_step.update({("hr", "A", 4): [RuntimeError("boom")]}))
        assert world.states() == {"A": "failed"} and made[-1] == (("hr", "A"), "shape", full), (world.results, made)
    finally:
        FakeSampler.sample = sample
        parts._drop_proj_cache = drop
        parts.proj_cache_tables_mib = tables_of


@test
def the_projection_attention_modules_keep_one_answer_until_it_is_dropped() -> None:
    """ProjectAttention and SparseProjectAttention (a tiny fp32 proj_linear, a stand-in global branch): with
    `cache` a conditional pass keeps proj_linear's answer and the next pass on the same tensor gets that very tensor
    back (the same values as without it); without `cache`, in a zero pass, or once the input changed in place
    nothing kept serves; proj_cache_tables gives each module's table in its dtype, drop_proj_caches the bytes it
    freed and leaves nothing kept."""
    import torch
    from pixal3d.modules.attention.proj_attention import ProjectAttention
    from pixal3d.modules.sparse import SparseTensor
    from pixal3d.modules.sparse.attention.proj_attention import (SparseProjectAttention, drop_proj_caches,
                                                                  proj_cache_bytes, proj_cache_tables)

    class Global(torch.nn.Module):
        def forward(self, x: Any, context: Any) -> Any:
            return x * 0.5

    torch.manual_seed(5)
    dense, sparse = ProjectAttention(Global(), 8, 4), SparseProjectAttention(Global(), 8, 4)
    model = torch.nn.Sequential(dense, sparse)
    coords = torch.zeros(5, 4, dtype=torch.int32)
    coords[:, 1] = torch.arange(5)
    x, xs = torch.randn(1, 5, 8), SparseTensor(feats=torch.randn(5, 8), coords=coords)
    context = {"global": torch.randn(1, 3, 8), "proj": torch.randn(1, 5, 4)}
    sparse_context = {"global": torch.randn(1, 3, 8), "proj": SparseTensor(feats=torch.randn(5, 4), coords=coords)}

    plain, plain_sparse = dense(x, context), sparse(xs, sparse_context)
    assert dense._proj_cache is None and sparse._proj_cache is None
    dense(x, context, zero=True, cache=True)
    sparse(xs, sparse_context, zero=True, cache=True)
    assert dense._proj_cache is None and sparse._proj_cache is None     # a zero pass keeps nothing
    assert torch.equal(dense(x, context, cache=True), plain)
    assert torch.equal(sparse(xs, sparse_context, cache=True).feats, plain_sparse.feats)
    kept, kept_sparse = dense._proj_cache[1], sparse._proj_cache[1]
    assert dense.proj_feats(context["proj"], True) is kept
    assert sparse.proj_feats(sparse_context["proj"], True) is kept_sparse
    assert torch.equal(dense(x, context, cache=True), plain) and dense._proj_cache[1] is kept
    assert dense.proj_feats(context["proj"], False) is not kept
    context["proj"].mul_(1.0)                                           # the same values, another version
    assert dense.proj_feats(context["proj"], True) is not kept

    assert proj_cache_tables(model, 7) == [7 * 8 * 4, 7 * 8 * 4] and proj_cache_bytes(model, 7) == 2 * 7 * 8 * 4
    assert proj_cache_tables(object(), 7) == [] and proj_cache_bytes(object(), 7) == 0
    assert drop_proj_caches(model) == 2 * 5 * 8 * 4
    assert dense._proj_cache is None and sparse._proj_cache is None and drop_proj_caches(model) == 0
    assert drop_proj_caches(object()) == 0


@test
def the_flows_hand_the_proj_cache_to_their_first_blocks_only() -> None:
    """SparseStructureFlowModel and SLatFlowModel (4 blocks at a tiny width, each block's forward a pass-through
    that records what it is given): a conditioning with "proj_cache": 2 reaches blocks 0-1 with proj_cache on and
    blocks 2-3 with it off, True reaches every block, a zero pass and a conditioning without the entry none."""
    import torch
    from pixal3d.models.sparse_structure_flow import SparseStructureFlowModel
    from pixal3d.models.structured_latent_flow import SLatFlowModel
    from pixal3d.modules.sparse import SparseTensor

    def recorded(network: Any) -> list:
        seen: list = []
        for block in network.blocks:
            def passing(h: Any, *args: Any, zero: bool = False, proj_cache: bool = False, **kwargs: Any) -> Any:
                seen.append((proj_cache, zero))
                return h
            block.forward = passing
        return seen

    def check(network: Any, x: Any, cond: dict) -> None:
        seen = recorded(network)
        t = torch.tensor([0.5])
        for asked, cached, zero in (({"proj_cache": 2}, [True, True, False, False], False),
                                    ({"proj_cache": True}, [True] * 4, False),
                                    ({"proj_cache": 2, "zero": True}, [False] * 4, True),
                                    ({}, [False] * 4, False)):
            seen.clear()
            network(x, t, {**cond, **asked})
            assert seen == [(keep, zero) for keep in cached], (type(network).__name__, asked, seen)

    sizes = dict(in_channels=2, model_channels=8, cond_channels=8, out_channels=2, num_blocks=4, num_heads=2,
                 image_attn_mode="proj", proj_in_channels=4)
    torch.manual_seed(6)
    check(SparseStructureFlowModel(resolution=2, **sizes), torch.randn(1, 2, 2, 2, 2),
          {"global": torch.randn(1, 3, 8), "proj": torch.randn(1, 8, 4)})
    coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 2, 1]], dtype=torch.int32)
    check(SLatFlowModel(resolution=8, **sizes), SparseTensor(feats=torch.randn(3, 2), coords=coords),
          {"global": torch.randn(1, 3, 8), "proj": SparseTensor(feats=torch.randn(3, 4), coords=coords)})


@test
def finish_steps_are_told_the_room_they_may_keep_and_let_go_after_an_out_of_memory() -> None:
    """Before every step the runner writes state["room_mib"] (parts.tail_room): 0 on a loader that cannot say what
    the card has; else what the card has beside the reserves and what the props still to decode (or another prop's
    steps) need, less what the other tails hold. A decode that runs out of memory makes every tail let go."""
    from pixal3d.staged import parts

    world = World()
    world.run(requests("AE"), hooks=RoomHooks)
    assert world.states() == {"A": "done", "E": "done"}, world.results
    assert len(world.hooks.rooms) == 8 and all(room == 0 for _, _, room in world.hooks.rooms), world.hooks.rooms
    assert not world.hooks.released
    if REAL_LOADER:
        return          # the worktree's own loader on the CPU has no card to report room on: the rest needs the fake

    def opens(gate: threading.Event, **when: Any) -> Callable[..., None]:
        """A tap that sets `gate` when the fakes call it with `when`."""
        return lambda **info: gate.set() if info == when else None

    ram = parts.ram_available_mib
    parts.ram_available_mib = lambda: 60_000
    RoomHooks.hold = 700
    try:
        # B's first CPU step (B holds then) ends once A's first step has started, not after a time: on a busy
        # machine A's decode can take longer than any sleep, and B would have let go
        a_started = threading.Event()
        StepHooks.gates = {("B", "cpu1"): a_started}
        world = World()
        world.taps["hook_step"] = [opens(a_started, prop="A", step="gpu1")]
        world.headroom = 12_000
        world.sizes["tex_flow"] = 100_000       # the pair keeps nothing on the card (tested by itself)
        world.run(requests("AEB"), hooks=RoomHooks)
        assert world.states() == dict.fromkeys("AEB", "done"), world.results
        expect_alone(world, "AEB")
        rooms = {(prop, step): room for prop, step, room in world.hooks.rooms}
        # the fakes' meshes are tiny: what another prop's steps need (HOLD_BESIDE_MIB) bounds every room alike
        first = 12_000 - (parts.NATIVE_RESERVE["finish"] + parts.FINISH_SAFETY_MIB) - parts.HOLD_BESIDE_MIB \
            - parts.HOLD_SLACK_MIB
        assert rooms[("B", "gpu1")] == first, (rooms, first)     # B (1536) goes first: parts.pair_order
        assert rooms[("A", "gpu1")] == first - 700, rooms        # B holds while A's first step runs
        assert set(rooms.values()) <= {first, first - 700, first - 1400}, rooms     # up to two others hold
        assert not world.hooks.released

        # A's first CPU step (A holds then) ends once E's decode has run out of memory: A still holds at the
        # failure however long the decode took to get there
        e_failed = threading.Event()
        StepHooks.gates = {("A", "cpu1"): e_failed}
        world = World()
        world.taps["step"] = [opens(e_failed, where=("finish", "E", 1))]
        world.headroom = 12_000
        world.sizes["tex_flow"] = 100_000
        world.fail_step[("finish", "E", 1)] = [oom()]
        world.run(requests("AE"), hooks=RoomHooks)
        assert world.states() == {"A": "done", "E": "done"}, world.results
        assert world.hooks.released == ["A"], world.hooks.released     # let go before E's decode was tried again
        expect_alone(world, "AE")
    finally:
        parts.ram_available_mib = ram
        RoomHooks.hold = 0
        StepHooks.gates = {}


@test
def finish_steps_run_their_cpu_steps_on_the_worker_while_the_next_prop_is_decoded() -> None:
    from pixal3d.staged import runner

    StepHooks.sleep = 0.3
    try:
        decodes: list[tuple] = []
        world = World()
        world.taps["decode_shape"] = [lambda **info: decodes.append((CURRENT.now, time.perf_counter()))]
        world.run(requests("AEB"), hooks=StepHooks)
        assert world.states() == {"A": "done", "E": "done", "B": "done"}, world.results
        expect_alone(world, "AEB")
        trace = world.hooks.trace
        assert [(prop, name) for prop, name, *_ in trace if prop == "A"] == \
            [("A", "gpu1"), ("A", "cpu1"), ("A", "gpu2"), ("A", "cpu2")]
        main = threading.current_thread().name
        for prop, name, thread, *_ in trace:
            if name.startswith("gpu"):
                assert thread == main, (prop, name, thread)
            else:
                assert thread.startswith("p3d-finish-cpu"), (prop, name, thread)
        # E was decoded while A's first CPU step ran
        _, _, _, cpu1_start, cpu1_end = next(entry for entry in trace if entry[:2] == ("A", "cpu1"))
        e_decoded = next(when for now, when in decodes if now == ("finish", "E"))
        assert cpu1_start < e_decoded < cpu1_end, (cpu1_start, e_decoded, cpu1_end)
        # the hook's steps count on after the three of the decode, the prop is done when its last step is
        steps = [(step, total) for _, part, prop, step, total, _ in world.events("step") if (part, prop) == ("finish", "A")]
        assert steps == [(1, 3), (2, 3), (3, 3), (4, 7), (5, 7), (6, 7), (7, 7)], steps
        log = world.log
        a_done = next(i for i, entry in enumerate(log) if entry[:4] == ("event", "prop_done", "finish", "A"))
        e_start = next(i for i, entry in enumerate(log) if entry[:4] == ("event", "prop_start", "finish", "E"))
        assert e_start < a_done
        assert world.hooks.most_alive <= runner.IN_FLIGHT, world.hooks.most_alive
    finally:
        StepHooks.sleep = 0.0

    # a failing CPU step fails its prop alone; a GPU step that runs out of memory goes down the ladder
    world = World()
    world.run(requests("AE"), hooks=StepHooks)
    hook_caps = len([entry for entry in world.entries("set_cap") if entry[1] != 300])
    world = World()
    world.build(hooks=StepHooks)
    world.hooks.fail_in[("A", "cpu1")] = [ValueError("boom")]
    world.now = ("", None)
    world.results = world.engine.run(requests("AE"), world.work, on_event=world.on_event, cancelled=lambda: False)
    assert world.states() == {"A": "failed", "E": "done"}, world.results
    assert world.results["A"]["error"] == {"kind": "error", "detail": "ValueError: boom"}
    assert "A" not in world.finished
    expect_alone(world, "E")
    for failures, spill, expected in ((1, False, "done"), (2, False, "failed"), (2, True, "done")):
        world = World()
        world.build(hooks=StepHooks, spill=spill)
        world.hooks.fail_in[("A", "gpu2")] = [oom() for _ in range(failures)]
        world.now = ("", None)
        world.results = world.engine.run(requests("AE"), world.work, on_event=world.on_event, cancelled=lambda: False)
        assert world.states() == {"A": expected, "E": "done"}, (failures, spill, world.results)
        caps = len([entry for entry in world.entries("set_cap") if entry[1] != 300])
        if expected == "done":
            expect_alone(world, "AE")
            assert world.results["A"]["result"]["slow"] == (["finish"] if spill else []), world.results["A"]
            assert caps == hook_caps + 1, (caps, hook_caps)            # one retry under the cap
        else:
            assert world.results["A"]["error"]["kind"] == "oom"
            assert not world.events("prop_spilled")
        assert len(world.events("prop_spilled")) == (1 if spill and failures == 2 else 0)


@test
def a_cancel_lets_the_props_in_their_finish_steps_end() -> None:
    StepHooks.sleep, StepHooks.cancel_in_cpu1 = 0.2, True
    try:
        world = World()
        world.run(requests("AEB"), hooks=StepHooks)
        assert world.states() == {"B": "done", "A": "cancelled", "E": "cancelled"}, world.results   # B goes first
        assert [(prop, name) for prop, name, *_ in world.hooks.trace] == \
            [("B", "gpu1"), ("B", "cpu1"), ("B", "gpu2"), ("B", "cpu2")]
        expect_alone(world, "B")
    finally:
        StepHooks.sleep, StepHooks.cancel_in_cpu1 = 0.0, False


@test
def a_swallowed_out_of_memory_in_a_convolution_part_sends_the_attempt_down_the_ladder() -> None:
    from pixal3d.staged import runner

    counter = {"ooms": 0, "bumped": []}
    real = runner.num_ooms
    runner.num_ooms = lambda device: counter["ooms"]
    try:
        world = World()

        def bump(spec: str, **info: Any) -> None:       # PyTorch counted a failed allocation, nobody raised
            if world.now == ("cond_hr", "A") and spec == "tex_1024" and not counter["bumped"]:
                counter["ooms"] += 1
                counter["bumped"].append(world.now)

        world.taps["cond_tokens"] = [bump]
        world.run(requests("AE"))
        assert counter["bumped"] == [("cond_hr", "A")]
        assert world.states() == {"A": "done", "E": "done"} and world.results["A"]["result"]["slow"] == []
        expect_alone(world, "AE")
        puts = [entry[3] for entry in world.entries("store", "put_device", "A") if entry[-1] == ("cond_hr", "A")]
        assert puts == ["cond_hr", "cond_tex", "cond_hr", "cond_tex"], puts
        thrown = [entry[3] for entry in world.entries("store", "discard", "A") if entry[3] in ("cond_hr", "cond_tex")
                  and entry[-1] == ("cond_hr", "A")]
        assert thrown == ["cond_hr", "cond_tex"], thrown

        # the counter moving in a part without convolutions means nothing
        world = World()
        world.taps["upsample"] = [lambda **info: counter.__setitem__("ooms", counter["ooms"] + 1)]
        world.run(requests("A"))
        assert world.states() == {"A": "done"} and len(world.entries("event", "prop_start", "upsample")) == 1
        # each part the runner caps: once before its group's networks are read, once for the one attempt
        assert len(world.entries("set_cap", 200)) == 20
    finally:
        runner.num_ooms = real


@test
def classifier() -> None:
    import torch
    from pixal3d.staged import PropFailed
    from pixal3d.staged.runner import classify

    table = [
        (torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"), "oom"),
        (RuntimeError("CUDA error: out of memory"), "oom"),
        (RuntimeError("cuDNN error: CUDNN_STATUS_ALLOC_FAILED"), "oom"),
        (RuntimeError("CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"), "oom"),
        (RuntimeError("Cuda error: 2[cudaMalloc(&m_gpuPtr, size);]"), "oom"),
        (MemoryError(), "ram"),
        (OSError("[WinError 1455] The paging file is too small for this operation to complete"), "ram"),
        (RuntimeError("[enforce fail at alloc_cpu.cpp:116] data. DefaultCPUAllocator: not enough memory"), "ram"),
        (FileNotFoundError(2, "No such file or directory", "ckpts/x.safetensors"), "missing_file"),
        (PropFailed("This slice is empty.", "input"), "input"),
        (PropFailed("no"), "error"),
        (ValueError("out of memory"), "error"),             # only a RuntimeError's text counts
        (RuntimeError("CUDA error: device-side assert triggered"), "error"),
        (KeyError("cond_lr"), "error"),
    ]
    for exc, kind in table:
        assert classify(exc) == kind, (exc, classify(exc), kind)


@test
def a_cuda_error_fails_one_prop_or_breaks_the_batch_as_the_probe_says() -> None:
    from pixal3d.staged import BatchBroken, runner

    real = runner.probe
    probes: list[str] = []
    try:
        runner.probe = lambda device: probes.append(device) or True
        world = World()
        world.fail_step[("hr", "A", 2)] = [RuntimeError("CUDA error: unspecified launch failure")]
        world.run(requests("AE"))
        assert probes == ["cpu"] and world.states() == {"A": "failed", "E": "done"}
        assert world.results["A"]["error"]["kind"] == "error"
        expect_alone(world, "E")

        runner.probe = lambda device: False
        world = World()
        world.fail_step[("hr", "A", 2)] = [RuntimeError("CUDA error: unspecified launch failure")]
        try:
            world.run(requests("AE"))
        except BatchBroken as broken:
            assert broken.kind == "restart" and "unspecified launch failure" in broken.detail
        else:
            raise AssertionError("BatchBroken was not raised")
        assert world.store.closed and world.engine._store is None

        # other failures never reach the probe
        runner.probe = lambda device: 1 / 0
        world = World()
        world.fail_step[("hr", "A", 2)] = [RuntimeError("shape mismatch")]
        world.run(requests("AE"))
        assert world.states() == {"A": "failed", "E": "done"}
    finally:
        runner.probe = real


@test
def cancel_at_every_check_point() -> None:
    def cancelled_cleanly(world: World, done: str = "") -> None:
        assert world.states() == {prop: "done" if prop in done else "cancelled" for prop in world.results}
        assert not world.store.props and world.store.closed, world.store.props
        assert not world.loader.modules and not world.loader.capped()
        assert not world.checkpoints(), "a cancelled prop's checkpoint is left in the work folder"
        assert world.entries("store", "flush")
        assert all("result" not in result for prop, result in world.results.items() if prop not in done)

    # at a sampler step: nothing runs after that step
    world = World()
    world.cancel_at = ("tex", "C", 5)
    world.run(requests("ACE", request_hash="h"))
    cancelled_cleanly(world)
    last = [event for event in world.events() if not event[0].startswith("net_")][-1]
    assert last[:4] == ("step", "tex", "C", 5), last

    # before a prop of a part
    world = World()
    world.taps["camera"] = [lambda prop: setattr(world, "cancel", prop == "A")]
    world.run(requests("AE"))
    cancelled_cleanly(world)
    assert world.starts()[-1] == ("camera", "A")

    # during a network load (the loader raises between two tensors)
    world = World()
    world.taps["cond_tokens"] = [lambda spec, **info: setattr(world, "cancel", world.now == ("cond_lr", "E"))]
    world.run(requests("AE"))
    cancelled_cleanly(world)
    assert world.entries("load")[-1][1] == "lr_flow.sv" and world.starts()[-1] == ("cond_lr", "E")

    # between the two decoders of `finish`, and before the hook: the prop is not saved
    for tap in ("decode_shape", "fill_holes"):
        world = World()
        world.taps[tap] = [lambda **info: setattr(world, "cancel", True)]
        world.run(requests("AE"))
        cancelled_cleanly(world)
        assert not world.finished

    # inside the hook: that prop is finished and saved, the rest is cancelled
    world = World()
    world.taps["finish"] = [lambda prop, mesh: setattr(world, "cancel", True)]
    world.run(requests("ACE"))
    cancelled_cleanly(world, done="C")
    expect_alone(world, "C")

    # before anything
    world = World()
    world.cancel = True
    world.run(requests("AC"))
    cancelled_cleanly(world)
    assert not world.starts() and not world.entries("load")


@test
def a_failing_prop_does_not_touch_the_others() -> None:
    world = World()
    world.fail_step[("hr", "C", 7)] = [RuntimeError("boom")]
    world.run(requests("ACBD", request_hash="h"))
    assert world.states() == {"A": "done", "C": "failed", "B": "done", "D": "done"}
    assert world.results["C"]["error"] == {"kind": "error", "detail": "RuntimeError: boom"}
    expect_alone(world, "ABD")
    log = world.log
    closed = log.index(next(entry for entry in log if entry[:3] == ("store", "close_prop", "C")))
    following = next(index for index, entry in enumerate(log) if entry[:4] == ("event", "prop_start", "hr", "D"))
    assert closed < following, "the failed prop's folder is closed before the next prop starts"
    failed = [(part, prop, detail) for _, part, prop, _, _, detail in world.events("prop_failed")]
    assert failed == [("hr", "C", {"kind": "error", "detail": "RuntimeError: boom"})], failed
    assert "C" not in [prop for part, prop in world.starts() if part in ("tex", "finish")]
    for _, part, _, _, _, detail in world.events("part_start"):
        assert ("C" in detail["props"]) == (part not in ("camera", "tex", "finish")), (part, detail)
    assert not world.checkpoints() and "C" not in world.finished

    # a picture the artist has to fix is known after the first part, and says so
    world = World()
    world.run([request("A"), request("E", payload={"color": (1, 2, 3), "views": 1, "bad": True}), request("C")])
    assert world.states() == {"A": "done", "E": "failed", "C": "done"}
    assert world.results["E"]["error"] == {"kind": "input", "detail": "This slice is empty."}
    assert [prop for part, prop in world.starts() if part == "camera"] == ["A"]
    expect_alone(world, "AC")

    # a failure that names its kind keeps it (the store fails a prop it cannot keep with kind "disk")
    from pixal3d.staged import PropFailed

    world = World()

    def full(spec: str, **info: Any) -> None:
        if world.now == ("cond_lr", "A"):
            raise PropFailed("Not enough free disk space.", "disk")

    world.taps["cond_tokens"] = [full]
    world.run(requests("AE"))
    assert world.states() == {"A": "failed", "E": "done"}
    assert world.results["A"]["error"] == {"kind": "disk", "detail": "Not enough free disk space."}

    # everything failed: the batch still ends in order
    world = World()
    world.fail_step[("ss", "A", 1)] = [RuntimeError("x")]
    world.run(requests("A"))
    assert world.states() == {"A": "failed"} and not world.loader.modules and not world.store.props


@test
def a_network_that_cannot_be_loaded_fails_its_group() -> None:
    missing = lambda: FileNotFoundError(2, "No such file or directory", "ckpts/hr_flow_mv.safetensors")  # noqa: E731

    world = World()
    world.fail_load["hr_flow.mv"] = [missing(), missing()]
    world.run(requests("ACBD"))
    assert world.states() == {"A": "done", "C": "failed", "B": "done", "D": "failed"}
    for prop in "CD":
        assert world.results[prop]["error"]["kind"] == "mv_missing", world.results[prop]
    expect_alone(world, "AB")
    tries = [index for index, entry in enumerate(world.log) if entry[:2] == ("load", "hr_flow.mv")]
    assert len(tries) == 2
    between = [entry[0] for entry in world.log[tries[0]:tries[1]]]
    assert "drop_all" in between and "trim" in between, between

    # a load that fails once is simply made again
    world = World()
    world.fail_load["lr_flow.sv"] = [oom()]
    world.run(requests("AC"))
    assert world.states() == {"A": "done", "C": "done"}
    expect_alone(world, "AC")

    # a network both kinds share is not a multi-view problem; the group fails with what happened
    world = World()
    world.fail_load["lr_flow.sv"] = [oom(), oom()]
    world.fail_load["naf"] = []
    world.run(requests("AC"))
    assert world.states() == {"A": "failed", "C": "done"} and world.results["A"]["error"]["kind"] == "oom"

    world = World()
    world.fail_load["dino"] = [missing(), missing(), missing(), missing()]
    world.run(requests("AC"))
    assert {prop: result["error"]["kind"] for prop, result in world.results.items()} == {
        "A": "missing_file", "C": "missing_file"}, world.results

    # a network a part loads itself (background removal, the decoders) fails the prop that needed it
    world = World()
    world.fail_load["rembg"] = [missing()]
    world.run(requests("AB"))                           # B's picture carries its own transparency
    assert world.states() == {"A": "failed", "B": "done"} and world.results["A"]["error"]["kind"] == "missing_file"


@test
def without_the_multi_view_files_only_multi_view_props_fail() -> None:
    world = World(multiview=False)
    world.run(requests("ACD"))
    assert world.engine.multiview is False
    assert world.states() == {"A": "done", "C": "failed", "D": "failed"}
    assert world.results["C"]["error"]["kind"] == "mv_missing"
    assert world.starts()[0] == ("cutout", "A") and all(prop == "A" for _, prop in world.starts())
    assert not [name for name in world.loader.checkpoints if name.endswith(".mv")]
    expect_alone(world, "A")
    assert World().build().multiview is True


@test
def resume_runs_only_finish_for_props_whose_sampling_was_done() -> None:
    class Died(SystemExit):
        pass

    def die(prop: str, mesh: Any) -> None:
        if prop == "A":
            raise Died()

    world = World()
    world.taps["finish"] = [die]
    names = ["A", "B", "C"]
    batch = [request(name, request_hash=f"hash-{name}") for name in names]
    try:
        world.run(batch, paired=False)                  # finish order: C, A (dies), B
    except Died:
        pass
    else:
        raise AssertionError("the simulated process death was swallowed")
    assert sorted(world.finished) == ["C"] and world.checkpoints() == ["A", "B"], (world.finished,
                                                                                   world.checkpoints())
    assert world.store.closed

    world.taps.clear()
    world.log.clear()
    world.finished.clear()
    again = [request("A", request_hash="hash-A"), request("B", request_hash="hash-B"),
             request("E", request_hash="hash-E"), request("D", request_hash="hash-D")]
    world.run(again, resume=True, paired=False)
    assert world.states() == dict.fromkeys("ABED", "done"), world.results
    assert sorted(prop for _, _, prop, *_ in world.events("prop_resumed")) == ["A", "B"]
    assert [part for part, prop in world.starts() if prop in "AB"] == ["finish", "finish"]
    assert len([part for part, prop in world.starts() if prop == "E"]) == 11
    for prop in "AB":
        want = {name: value for name, value in alone(prop).items() if name.startswith("mesh/")}
        got = {f"mesh/{name}": getattr(world.finished[prop][0], name) for name in ("vertices", "faces", "coords",
                                                                                  "attrs")}
        assert not differing(got, want), (prop, differing(got, want))
        assert world.results[prop]["result"]["resumed"] is True
    assert world.results["E"]["result"]["resumed"] is False
    expect_alone(world, "ED")
    assert not world.checkpoints() and not world.store.props
    assert [prop for part, prop in world.starts() if part == "finish"] == ["D", "A", "B", "E"]

    # resumed props alone need the two decoders and nothing else
    world = World()
    world.run([request("A", request_hash="1"), request("C", request_hash="2")], paired=False)
    assert not world.checkpoints(), "a finished prop's checkpoint is removed with its folder"
    world = World()
    world.taps["finish"] = [lambda prop, mesh: (_ for _ in ()).throw(Died())]
    try:
        world.run([request("A", request_hash="1"), request("C", request_hash="2")], paired=False)
    except Died:
        pass
    world.taps.clear()
    world.log.clear()
    world.run([request("A", request_hash="1"), request("C", request_hash="2")], resume=True, paired=False)
    assert sorted({name for _, name, _ in world.entries("load")}) == ["shape_dec", "tex_dec"]
    assert world.states() == {"A": "done", "C": "done"}

    # another request under the same id, or a batch that does not ask for it, starts from the beginning
    for changed, resume in ((True, True), (False, False)):
        world = World()
        world.taps["finish"] = [lambda prop, mesh: (_ for _ in ()).throw(Died())]
        try:
            world.run([request("A", request_hash="1")], paired=False)
        except Died:
            pass
        world.taps.clear()
        world.log.clear()
        world.run([request("A", request_hash="2" if changed else "1")], resume=resume, paired=False)
        assert len(world.starts()) == 11 and not world.events("prop_resumed"), (changed, resume)
        assert world.results["A"]["result"]["resumed"] is False
        expect_alone(world, "A")

    # what was noted before the restart - a part that needed the cap lifted, redraws of the first stage - is
    # still told after it
    world = World()
    world.redraws = {"A": 1}
    world.fail_step[("hr", "A", 4)] = [oom(), oom()]
    world.taps["finish"] = [lambda prop, mesh: (_ for _ in ()).throw(Died())]
    try:
        world.run([request("A", request_hash="1")], spill=True, paired=False)
    except Died:
        pass
    assert world.checkpoints() == ["A"]
    world.taps.clear()
    world.finished.clear()
    world.run([request("A", request_hash="1")], resume=True, spill=True, paired=False)
    result = world.results["A"]["result"]
    assert result["resumed"] is True and result["slow"] == ["hr"] and result["ss_retries"] == 1, result
    assert world.finished["A"][1] == {"ss_retries": 1, "ss_blocked": False, "slow": ["hr"]}, world.finished["A"][1]

    # without a request hash nothing is written for a resume
    world = World()
    world.run(requests("A"))
    assert not world.entries("store", "checkpoint")
    world = World()
    world.run([request("A", request_hash="1")])
    assert [entry[3] for entry in world.entries("store", "checkpoint")] == [["coords", "res", "shape_slat",
                                                                            "tex_slat"]]


HI3D_STORED = ("hi3d_lat", "coords_hr", "shape_slat", "tex_slat", "refined_mesh", "mesh_subs")


def hi3d_signature(world: World, prop_id: str) -> dict[str, Any]:
    """What a Hi3D prop left behind: the last value of each of its own items and the decoded mesh."""
    puts = world.puts[prop_id]
    tensors = {f"{key}/{name}": value for key in HI3D_STORED for name, value in puts[key].items()}
    mesh, _ = world.finished[prop_id]
    tensors.update({f"mesh/{name}": getattr(mesh, name) for name in ("vertices", "faces", "coords", "attrs")})
    return tensors


def hi3d_alone(name: str) -> dict[str, Any]:
    if name not in _alone:
        world = World()
        world.run([request(name)], hi3d=True)
        assert world.states() == {name: "done"}, world.results
        _alone[name] = hi3d_signature(world, name)
    return _alone[name]


@test
def hi3d_props_take_their_own_geometry_parts_and_pixal3d_props_theirs() -> None:
    from pixal3d.staged import PARTS

    world = World()
    world.run(requests("AHCMI"), hi3d=True, paired=False)
    assert world.states() == dict.fromkeys("AHCMI", "done"), world.results
    started = world.starts()
    pixal3d = [part for part in pixal3d_parts()]
    hi3d_parts = [part for part in PARTS if part not in ("cond_lr", "lr", "upsample", "hr")
                  and not part.startswith("d3d_")]
    for prop, multi, passes in (("A", False, 0), ("C", True, 0), ("H", False, 3), ("I", False, 2), ("M", True, 2)):
        want = pixal3d if not passes else [part for part in hi3d_parts
                                           if not (part[:-1] in ("hi3d_p", "hi3d_d") and int(part[-1]) > passes)]
        want = [part for part in want if part != "camera" or not multi]
        got = [part for part, who in started if who == prop]
        assert got == want, (prop, got)
    # every part for all its props, the multi-view ones first
    order = [part for part, _ in started]
    assert order == sorted(order, key=PARTS.index), order
    for part in PARTS:
        props = [who for name, who in started if name == part]
        assert props == sorted(props, key=lambda who: who not in "CM"), (part, props)
    assert {name for _, name, *_ in world.entries("load")} >= set(HI3D_NETWORKS) - {"hi3d_t1024"} | {"hi3d_t1024"}


@test
def a_prop_asked_for_without_its_texture_gets_the_shape_alone() -> None:
    """PropRequest.textured False: the prop goes through every part but `tex`, the texture's network and decoder
    are not loaded for it, its hook gets the shape a textured prop gets and no texture volume, and it leaves no
    checkpoint. Beside it in one batch a textured prop is made as alone - Hi3D's props alike."""
    import torch

    def shape(world: World, prop: str) -> tuple:
        mesh, _ = world.finished[prop]
        return mesh.vertices, mesh.faces

    for names, build, whole in (("AC", {}, alone), ("HM", {"hi3d": True}, hi3d_alone)):
        world = World()
        world.run([request(name, textured=False) for name in names], **build)
        assert world.states() == dict.fromkeys(names, "done"), world.results
        started = world.starts()
        assert not [prop for part, prop in started if part == "tex"], started
        assert [prop for part, prop in started if part == "finish"], started
        # a shape made from the picture reads its camera and DINOv3 features without its texture too
        assert [prop for part, prop in started if part == "features"] == sorted(names, key="CMAH".index), started
        assert [prop for part, prop in started if part == "camera"] == [names[0]], started
        loaded = {name for _, name, *_ in world.entries("load")}
        assert not {name for name in loaded if name.startswith("tex_flow") or name == "tex_dec"}, loaded
        assert world.checkpoints() == [], "nothing to resume a prop without its texture from"
        if build:       # Hi3D's mesh is the shape: its shape latent, dual grid and conditioning were the texture's
            assert not [part for part, _ in started if part in ("mesh_encode", "cond_hr")], started
            assert not loaded & {"shape_enc", "naf"}, loaded
            assert not {"coords_hr", "shape_slat", "mesh_subs"} & {key for name in names for key in world.puts[name]}
        for name in names:
            mesh, _ = world.finished[name]
            assert mesh.coords is None and mesh.attrs is None, name
            want = whole(name)
            assert all(torch.equal(got, want[f"mesh/{key}"]) for got, key in zip(shape(world, name),
                                                                                 ("vertices", "faces"))), name
            steps = [(step, total) for _, part, prop, step, total, _ in world.events("step")
                     if part == "finish" and prop == name]
            assert steps == [(1, 3), (2, 3), (3, 3)], (name, steps)
        # with a textured prop in the batch: that one as alone, the other still without
        world = World()
        first, second = names
        world.run([request(first, textured=False), request(second)], **build)
        assert world.states() == dict.fromkeys(names, "done"), world.results
        assert [prop for part, prop in world.starts() if part == "tex"] == [second]
        assert world.finished[first][0].attrs is None
        signature = hi3d_signature(world, second) if build else world.signature(second)
        assert differing(signature, whole(second)) == [], second


@test
def a_refining_request_runs_hi3ds_last_passes_on_the_mesh_it_was_given() -> None:
    """PropRequest.refine_passes, each pass named by the grid it ends at: no sparse structure is sampled, the hook's
    mesh is voxelized on the first pass's grid, and the passes follow in the request's last parts, each on its own
    grid's rung of Hi3D's ladder (the finest one twice, when asked so; a model kept at 1024 runs that pass alone). The
    texture and the finish are as for any Hi3D prop; without its texture the prop ends with its mesh. Beside it in
    one batch another prop is made as alone."""
    from pixal3d.staged import hi3d

    # (the prop, its passes, with its texture): H is asked for at 1536, I at 1024
    for name, grids, textured in (("H", (1536,), True), ("H", (1024, 1536), True), ("H", (1536, 1536), True),
                                  ("H", (1536,), False), ("I", (1024,), True)):
        world = World()
        sampled: list[tuple] = []
        world.taps["hi3d_sample"] = [lambda index, total, tokens, **_: sampled.append((index, total, tokens))]
        asked = request(name, refine_passes=grids, textured=textured)
        world.run([asked, request("A")], hi3d=True)
        assert world.states() == {name: "done", "A": "done"}, world.results
        own = [part for part, prop in world.starts() if prop == name]
        total = hi3d.PASSES[grids[-1]]
        last = [part for index in range(total - len(grids), total)
                for part in (hi3d.SAMPLE_PARTS[index], hi3d.DECODE_PARTS[index])]
        after = ["mesh_encode", "cond_hr", "tex", "finish"] if textured else ["finish"]
        picture = ["camera", "features"] if textured else []        # (the camera and DINOv3: the texture's alone)
        assert own == ["cutout", *picture, "hi3d_cond", *last, *after], (grids, textured, own)
        rungs = [hi3d.PASSES[grid] - 1 for grid in grids]
        first, _ = hi3d.voxelize(*given_mesh(asked), hi3d.STRUCTURES[rungs[0]], 0, "cpu")
        assert sampled[0] == (rungs[0], total, first.shape[0]), "the given mesh on the first pass's grid"
        assert [index for index, _, _ in sampled] == rungs, (grids, sampled)
        mesh, _ = world.finished[name]
        assert float(mesh.vertices.abs().max()) <= 0.5 and (mesh.attrs is not None) == textured
        expect_alone(world, "A")


@test
def the_steps_a_request_names_reach_the_samplers_that_make_its_shape_and_no_others() -> None:
    """sampler_params' steps: Pixal3D's flows sample with the request's counts laid over the pipeline file's, Hi3D's
    passes with its "hi3d" count (hi3d.steps_of) and Direct3D-V3's stages with its "direct3d" count laid over the
    checkpoint's sampling (direct3d.sampling_of); a request that names none samples with the file's, the scheduler's
    (hi3d.STEPS) and the checkpoint's own - and the props beside one that names some are made as alone."""
    from pixal3d.staged import hi3d

    stepped = {"ss": {}, "shape": {"steps": 20}, "tex": {}}           # (as the launcher's samplers_of asks)
    world = World()
    world.run([request("A", sampler_params=stepped), request("E")])
    assert world.states() == {"A": "done", "E": "done"}, world.results
    counts = {(entry[3], entry[1]): entry[4]["steps"] for entry in world.log if entry[0] == "sample"}
    assert counts == {(("ss", "A"), "ss"): 12, (("lr", "A"), "shape"): 20, (("hr", "A"), "shape"): 20,
                      (("tex", "A"), "tex"): 12, (("ss", "E"), "ss"): 12, (("lr", "E"), "shape"): 12,
                      (("hr", "E"), "shape"): 12, (("tex", "E"), "tex"): 12}, counts
    expect_alone(world, "E")
    for asked, count in (({}, hi3d.STEPS), ({"hi3d": {"steps": 42}}, 42)):
        world = World()
        passes: list[int] = []
        world.taps["hi3d_sample"] = [lambda count, **_: passes.append(count)]
        world.run([request("H", sampler_params={"ss": {}, "shape": {}, "tex": {}, **asked})], hi3d=True)
        assert world.states() == {"H": "done"} and passes == [count] * hi3d.PASSES[1536], (asked, passes)
    for asked, sampling in (({}, {"steps": 3}), ({"direct3d": {"steps": 25}}, {"steps": 25})):
        world = World()
        stages: list[dict] = []
        world.taps["d3d_sample"] = [lambda sampling, **_: stages.append(sampling)]
        world.run([request("R", refine_stages=(1024, 1536), sampler_params={"ss": {}, "shape": {}, "tex": {},
                                                                              **asked})], direct3d=True)
        assert world.states() == {"R": "done"} and stages == [sampling] * 2, (asked, stages)
        assert world.engine.direct3d_stages[1536]["sampling"] == {"steps": 3}, "the checkpoint's own stays"


@test
def a_shape_refined_by_a_picture_of_its_back_goes_through_hi3d_turned_half_round_and_comes_back() -> None:
    """PropRequest.refine_from_back: Hi3D's passes get the given mesh turned half round about Y - the picture is of
    its front then -, and the mesh they make is turned back. So it is, point for point, the half turn of what the same
    passes make of that mesh handed over turned already, and it lies where the given mesh does (one standing to one
    side of the cube's middle: turned and never turned back, it would stand on the other)."""
    import numpy as np
    import torch

    turn = np.array([-1.0, 1.0, -1.0], dtype=np.float32)
    points = np.random.default_rng(5).uniform((0.1, -0.4, 0.05), (0.4, 0.4, 0.3), size=(36, 3)).astype(np.float32)
    faces = np.arange(36, dtype=np.int32).reshape(-1, 3)
    made, voxels = {}, {}
    for name, given, back in (("back", points, True), ("handed over turned", points * turn, False),
                              ("front", points, False)):
        world = World()
        voxels[name] = []
        world.taps["hi3d_sample"] = [lambda tokens, name=name, **_: voxels[name].append(tokens)]
        payload = {**REQUESTS["H"]["payload"], "mesh": (given, faces)}
        world.run([request("H", refine_passes=(1536,), refine_from_back=back, payload=payload)], hi3d=True)
        assert world.states() == {"H": "done"}, world.results
        made[name] = world.finished["H"][0].vertices
    assert voxels["back"] == voxels["handed over turned"], "Hi3D saw the same shape either way"
    assert torch.allclose(made["back"], made["handed over turned"] * torch.from_numpy(turn), atol=1e-6)
    middle = {name: mesh.mean(0) for name, mesh in made.items()}
    given_middle = torch.from_numpy(points.mean(0))
    for name in ("back", "front"):
        assert float((middle[name] - given_middle).abs().max()) < 0.05, (name, middle[name], given_middle)
    assert float(middle["handed over turned"][0]) < -0.1 and float(middle["handed over turned"][2]) < -0.05
    assert not torch.equal(made["back"], made["front"]), "read from its back, it is another refinement"


@test
def hi3d_results_do_not_depend_on_the_batch_or_its_order() -> None:
    world = World()
    world.run(requests("IAHE"), hi3d=True)
    assert world.states() == dict.fromkeys("IAHE", "done"), world.results
    for name in "HI":
        different = differing(hi3d_signature(world, name), hi3d_alone(name))
        assert not different, f"Hi3D prop {name} differs from the same prop made alone in: {different}"
    expect_alone(world, "AE")
    mesh, _ = world.finished["H"]
    assert mesh.vertices.dtype == torch_float32() and mesh.faces.dtype == torch_int32()
    assert float(mesh.vertices.abs().max()) <= 0.5, "the mesh came back outside Pixal3D's frame"


@test
def a_hi3d_mesh_past_the_cube_is_scaled_into_it_and_a_huge_one_reduced() -> None:
    import numpy as np
    from pixal3d.staged import refine

    inside = np.array([[0.4, -0.2, 0.1], [-0.3, 0.45, 0.0]])
    assert refine.into_cube(inside)[1] == 1.0 and refine.into_cube(inside)[0] is inside
    outside = np.array([[0.6, -0.2, 0.1], [-0.3, 0.45, 0.0]])
    fitted, scale = refine.into_cube(outside)
    assert abs(scale - refine.CUBE_FIT / 0.6) < 1e-7 and np.allclose(fitted, outside * scale)
    assert scale == float(np.float32(scale)), "the scale as the store keeps it"
    assert float(np.abs(fitted).max()) <= refine.CUBE_FIT + 1e-7
    # a grid of triangles twice over the target comes back under it, within the same bounds
    side = 40
    xs, ys = np.meshgrid(np.linspace(-0.4, 0.4, side), np.linspace(-0.4, 0.4, side), indexing="ij")
    vertices = np.stack([xs.ravel(), ys.ravel(), 0.05 * np.sin(8 * xs.ravel())], axis=1)
    quads = np.array([[i * side + j, (i + 1) * side + j, (i + 1) * side + j + 1, i * side + j + 1]
                      for i in range(side - 1) for j in range(side - 1)])
    faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(np.int64)
    fewer_vertices, fewer_faces, held = refine.reduced(vertices, faces, faces.shape[0] // 2)
    assert fewer_faces.shape[0] <= faces.shape[0] // 2 + 2 and fewer_faces.shape[0] > faces.shape[0] // 4
    assert fewer_vertices.dtype == np.float64 and fewer_faces.dtype == np.int64 and held == 0
    assert fewer_vertices.flags["C_CONTIGUOUS"] and fewer_faces.flags["C_CONTIGUOUS"]
    assert np.abs(fewer_vertices).max() <= np.abs(vertices).max() + 1e-6
    assert np.array_equal(refine.reduced(vertices, faces, faces.shape[0])[1], faces)     # under the target: untouched


@test
def a_refined_mesh_past_the_cube_is_handed_over_fitted_with_the_scale_that_takes_it_back_out() -> None:
    """A refiner's mesh that reaches past the cube (a given shape that fills it does) is handed over fitted into it,
    for the texture's grids, with the fit's scale (DecodedMesh.cube_scale): divided by it, the positions are the
    refiner's own - Hi3D's and Direct3D-V3's, with the texture and without, and a textured one resumed at its finish.
    A mesh inside the cube is handed over as it is, its scale 1."""
    import numpy as np
    import torch
    from pixal3d.staged import refine

    class Died(SystemExit):
        pass

    def die(prop: str, mesh: Any) -> None:
        raise Died()

    points = np.random.default_rng(7).uniform((-0.3, -0.45, -0.2), (0.3, 0.56, 0.2), size=(36, 3)).astype(np.float32)
    faces = np.arange(36, dtype=np.int32).reshape(-1, 3)
    made: list = []
    fit = refine.into_cube
    refine.into_cube = lambda vertices: (made.append(np.array(vertices)), fit(vertices))[1]
    try:
        for name, build, extra in (("H", {"hi3d": True}, {"refine_passes": (1536,)}), ("R", {"direct3d": True}, {})):
            for given, past in ((points, True), (points * 0.6, False)):
                payload = {**REQUESTS[name]["payload"], "mesh": (given, faces)}
                for textured in (True, False):
                    made.clear()
                    world = World()
                    world.run([request(name, textured=textured, payload=payload, **extra)], **build)
                    assert world.states() == {name: "done"}, world.results
                    mesh, _ = world.finished[name]
                    own = made[-1]
                    assert (float(np.abs(own).max()) > refine.CUBE_FIT) == past, (name, float(np.abs(own).max()))
                    assert float(mesh.vertices.abs().max()) <= refine.CUBE_FIT + 1e-6, name
                    if not past:
                        assert mesh.cube_scale == 1.0 and torch.equal(mesh.vertices, torch.from_numpy(own).float())
                        continue
                    assert abs(mesh.cube_scale - refine.CUBE_FIT / float(np.abs(own).max())) < 1e-7, name
                    assert np.allclose(mesh.vertices.double().numpy() / mesh.cube_scale, own, atol=1e-6), name
                    if not textured:
                        continue
                    world = World()
                    world.taps["finish"] = [die]
                    try:
                        world.run([request(name, request_hash="k", payload=payload, **extra)], paired=False,
                                  **build)
                    except Died:
                        pass
                    world.taps.clear()
                    world.log.clear()
                    world.finished.clear()
                    world.run([request(name, request_hash="k", payload=payload, **extra)], resume=True,
                              paired=False, **build)
                    assert world.states() == {name: "done"}, world.results
                    assert [part for part, prop in world.starts() if prop == name] == ["finish"], name
                    assert world.finished[name][0].cube_scale == mesh.cube_scale, name
    finally:
        refine.into_cube = fit


def lumpy_ball(radius: float, lumps: float, rings: int = 24) -> tuple:
    """A closed ball of `rings` rings (poles closed by fans), its radius radius + lumps x a pattern of bumps; and the
    radius it has in each direction [N, 3] -> [N]."""
    import numpy as np

    def radius_at(directions: Any) -> Any:
        polar = np.arccos(np.clip(directions[:, 2], -1, 1))
        return radius + lumps * np.sin(5 * np.arctan2(directions[:, 1], directions[:, 0])) * np.sin(4 * polar)

    segments = 2 * rings
    polar = np.linspace(0, np.pi, rings + 1)[1:-1]
    around = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    p, a = np.meshgrid(polar, around, indexing="ij")
    directions = np.stack([np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.cos(p)], -1).reshape(-1, 3)
    directions = np.concatenate([[[0, 0, 1]], directions, [[0, 0, -1]]])
    vertices = directions * radius_at(directions)[:, None]
    ring = lambda i, j: 1 + i * segments + j % segments          # noqa: E731
    faces = [(0, ring(0, j), ring(0, j + 1)) for j in range(segments)]
    for i in range(rings - 2):
        for j in range(segments):
            faces += [(ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)), (ring(i, j), ring(i + 1, j + 1), ring(i, j + 1))]
    last = len(vertices) - 1
    faces += [(last, ring(rings - 2, j + 1), ring(rings - 2, j)) for j in range(segments)]
    return vertices, np.array(faces, dtype=np.int64), radius_at


def closed(faces: Any) -> bool:
    """Every edge of the mesh has exactly two faces."""
    import numpy as np

    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    _, uses = np.unique(edges[:, 0] * (int(faces.max()) + 1) + edges[:, 1], return_counts=True)
    return bool((uses == 2).all())


@test
def a_kept_refinement_has_the_refined_surface_where_the_picture_shows_it_and_the_given_one_elsewhere() -> None:
    """unseen.kept on the CPU: a lumpy ball refined from a smooth one, seen from +Z, comes back as one closed surface
    lumpy on the front and smooth on the back; read from the back (both turned half round, as hand_over hands them),
    the halves swap; the given shape refined into itself comes back on it."""
    import numpy as np
    import torch
    from pixal3d.staged import refine, unseen

    resolution, voxel = 32, 1.0 / 32
    smooth, smooth_faces, _ = lumpy_ball(0.36, 0.0, 12)
    lumpy, lumpy_faces, lumpy_radius = lumpy_ball(0.36, 0.06, 24)
    soft = unseen.SOFT_VOXELS
    unseen.SOFT_VOXELS = 2.0                         # a change narrow against a ball 23 cells across
    try:
        def off(vertices: Any) -> tuple:
            """How far the points lie from the lumpy and from the smooth ball, in grid cells, on the front and the
            back (away from the sides)."""
            length = np.linalg.norm(vertices, axis=1)
            directions = vertices / length[:, None]
            front, back = directions[:, 2] > 0.6, directions[:, 2] < -0.6
            return tuple(float(np.abs(length[side] - want[side]).mean()) / voxel for side in (front, back)
                         for want in (lumpy_radius(directions), np.full(len(length), 0.36)))

        vertices, faces, _ = unseen.kept((smooth, smooth_faces), (lumpy, lumpy_faces), resolution, "cpu")
        assert closed(faces) and vertices.dtype == np.float64 and faces.dtype == np.int64
        front_lumpy, front_smooth, back_lumpy, back_smooth = off(vertices)
        assert front_lumpy < 0.3 < front_smooth and back_smooth < 0.3 < back_lumpy, off(vertices)
        vertices, faces, _ = unseen.kept((refine.half_turn(smooth), smooth_faces),
                                         (refine.half_turn(lumpy), lumpy_faces), resolution, "cpu")
        front_lumpy, front_smooth, back_lumpy, back_smooth = off(refine.half_turn(vertices))
        assert closed(faces) and front_smooth < 0.3 < front_lumpy and back_lumpy < 0.3 < back_smooth
        vertices, faces, _ = unseen.kept((smooth, smooth_faces), (smooth, smooth_faces), resolution, "cpu")
        assert closed(faces) and abs(np.linalg.norm(vertices, axis=1) - 0.36).max() < 0.25 * voxel
        # (its vertices on the given surface itself, where it crosses the grid's edges, not near it)
        distance = unseen.signed_distances(torch.from_numpy(smooth), torch.from_numpy(smooth_faces))(
            torch.from_numpy(vertices))[0]
        assert float(distance.abs().max()) < 1e-6 * voxel, float(distance.abs().max()) / voxel
        # a given shape with a hole in its back (the hub's models have them) and a refined mesh with some triangles
        # facing inwards: still one closed surface, on each where it should be
        middles = smooth[smooth_faces].mean(1)
        holed = smooth_faces[~((middles[:, 2] < -0.2) & (np.abs(middles[:, 0]) < 0.1))]
        flipped = lumpy_faces.copy()
        flipped[::7] = flipped[::7, ::-1]
        vertices, faces, _ = unseen.kept((smooth, holed), (lumpy, flipped), resolution, "cpu")
        front_lumpy, front_smooth, back_lumpy, back_smooth = off(vertices)
        assert closed(faces) and front_lumpy < 0.3 < front_smooth and back_smooth < 0.3 < back_lumpy, off(vertices)
        # where the kept surface is wholly the given one, it is the given's own vertices (most: at this coarse grid the
        # turn-over rule holds some back), closed, nothing turned
        grid = unseen.Grid.around((smooth,), resolution)
        surfaces = (unseen.Surface(smooth, smooth_faces, grid, "cpu"),) * 2
        weight = torch.zeros(*(size // unseen.WEIGHT_CELL for size in grid.size))
        made = unseen.surface(surfaces, weight, grid, unseen.band(surfaces, grid))
        vertices, faces, _ = unseen.own_vertices(surfaces, weight, grid, *made)
        own = (np.abs(vertices[:, None, :] - smooth[None]).max(-1) < 1e-12).any(1)
        a, b, c = (vertices[faces[:, k]] for k in range(3))
        assert closed(faces) and own.mean() > 0.5 and len(made[1]) > 2 * len(faces), (own.mean(), len(faces))
        assert ((np.cross(b - a, c - a) * (a + b + c)).sum(1) > 0).all(), "a triangle turned inwards"
        # the card's BVH gives a triangle of no area no corner weights (0 / 0): its nearest point is found all the same
        flat = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64)
        nearest = unseen.on_faces(torch.tensor([[1.5, 1.0, 0.0]], dtype=torch.float64), flat, torch.tensor([[0, 1, 2]]),
                                  torch.tensor([0]), torch.full((1, 3), float("nan")))
        assert torch.allclose(nearest, torch.tensor([[1.5, 0.0, 0.0]], dtype=torch.float64)), nearest
    finally:
        unseen.SOFT_VOXELS = soft


@test
def a_kept_surface_is_closed_wherever_the_given_shapes_sign_is_wrong_away_from_it() -> None:
    """unseen.kept where the given shape's inside/outside test is wrong at grid points away from its surface - as a
    hub model's columns through its holes make it: a line of them from its back surface deep into it, and one from
    its back surface out to the grid's edge. One closed surface all the same, on the given shape at the back, and
    nothing drawn beyond the band around the two surfaces (it used to grow the band along such a line: into the
    shape, where a long one left it open after its rounds, and to the grid's edge, where it gave up)."""
    import numpy as np
    import torch
    from pixal3d.staged import unseen

    resolution, voxel = 32, 1.0 / 32
    smooth, smooth_faces, _ = lumpy_ball(0.36, 0.0, 12)
    lumpy, lumpy_faces, _ = lumpy_ball(0.36, 0.06, 24)
    grid = unseen.Grid.around((smooth, lumpy), resolution)
    signed, soft = unseen.Surface.signed, unseen.SOFT_VOXELS
    # a line of grid points along Z at odd X and Y (no cell of the band's search has its corner there), from just
    # inside the back surface to past the middle, or from just outside it to the grid's edge
    column = [1 - o for o in grid.origin[:2]]                              # x = y = one cell
    back = round(-0.345 / voxel) - grid.origin[2]
    lines = {"into the shape": range(back, round(0.2 / voxel) - grid.origin[2]), "out to the grid's edge": range(0, back)}

    def wrong_along(line: range) -> Any:
        def given_signed(self: Any, points: Any) -> tuple:
            distance, nearest = signed(self, points)
            if len(self.faces) == len(smooth_faces):                    # the given shape's
                on = (points[:, 0] == column[0]) & (points[:, 1] == column[1]) & \
                     (points[:, 2] >= line.start) & (points[:, 2] < line.stop)
                distance = torch.where(on, -distance, distance)
            return distance, nearest
        return given_signed

    unseen.SOFT_VOXELS = 2.0
    try:
        for name, line in lines.items():
            unseen.Surface.signed = wrong_along(line)
            vertices, faces, _ = unseen.kept((smooth, smooth_faces), (lumpy, lumpy_faces), resolution, "cpu")
            length = np.linalg.norm(vertices, axis=1)
            assert closed(faces), name
            # every point within the band's reach of a surface (the line's stub there included), none along the rest
            assert ((length > 0.36 - 0.06 - 6 * voxel) & (length < 0.36 + 0.06 + 6 * voxel)).all(), \
                (name, float(length.min()), float(length.max()))
            behind = vertices[:, 2] < -0.6 * length                     # the back, away from the stub
            stub = np.hypot(vertices[:, 0] - 1.0 * voxel, vertices[:, 1] - 1.0 * voxel) < 3 * voxel
            assert np.abs(length[behind & ~stub] - 0.36).max() < 0.3 * voxel, name
    finally:
        unseen.Surface.signed, unseen.SOFT_VOXELS = signed, soft


@test
def a_kept_surface_leads_with_the_given_shapes_own_triangles() -> None:
    """unseen.kept counts the triangles of its surface that are the given shape's own (their three welded corners a
    triangle of it) and puts them first: a smooth ball kept behind a lumpy one's front has them on its back, none
    after them, and is still one closed surface; the same shape kept everywhere (its picture shows nothing of it) is
    its own triangles, every one, wound as they were."""
    import numpy as np
    import torch
    from pixal3d.staged import unseen

    resolution = 64                     # (the weight's grid is coarse: below this nothing is wholly the given's)
    smooth, smooth_faces, _ = lumpy_ball(0.36, 0.0, 8)
    lumpy, lumpy_faces, _ = lumpy_ball(0.36, 0.06, 24)
    triangles = {tuple(sorted(tuple(smooth[i]) for i in face)) for face in smooth_faces}

    def theirs(vertices: Any, faces: Any) -> Any:
        return np.array([tuple(sorted(tuple(vertices[i]) for i in face)) in triangles for face in faces], dtype=bool)

    soft = unseen.SOFT_VOXELS
    unseen.SOFT_VOXELS = 2.0
    try:
        vertices, faces, own = unseen.kept((smooth, smooth_faces), (lumpy, lumpy_faces), resolution, "cpu")
        mine = theirs(vertices, faces)
        assert closed(faces) and own > 0 and mine[:own].all() and not mine[own:].any(), (own, int(mine.sum()))
        middles = vertices[faces[:own]].mean(1)
        assert (middles[:, 2] < 0).all(), "a triangle of the given shape kept where the picture shows the refined one"
        grid = unseen.Grid.around((smooth,), resolution)
        surfaces = (unseen.Surface(smooth, smooth_faces, grid, "cpu"),) * 2
        weight = torch.zeros(*(size // unseen.WEIGHT_CELL for size in grid.size))
        made = unseen.surface(surfaces, weight, grid, unseen.band(surfaces, grid))
        vertices, faces, own = unseen.own_vertices(surfaces, weight, grid, *made)
        mine = theirs(vertices, faces)
        # ... every one of them: where the merge leaves a quad's other diagonal, the shape's own go in its place
        assert mine.all() and own == len(faces) == len(smooth_faces) and closed(faces), (own, len(faces))
        a, b, c = (vertices[faces[:, k]] for k in range(3))
        assert ((np.cross(b - a, c - a) * (a + b + c)).sum(1) > 0).all(), "a triangle turned inwards"
    finally:
        unseen.SOFT_VOXELS = soft


def held_sphere() -> tuple:
    """A fine lumpy ball (closed) with the faces of its back (z < -0.15) first, and how many they are."""
    import numpy as np

    vertices, faces, _ = lumpy_ball(0.36, 0.03, 48)
    back = vertices[faces].mean(1)[:, 2] < -0.15
    return vertices, np.concatenate((faces[back], faces[~back])), int(back.sum())


def triangle_places(vertices: Any, faces: Any) -> set:
    return {tuple(sorted(tuple(vertices[i]) for i in face)) for face in faces}


@test
def a_reduction_leaves_the_held_faces_as_they_are_and_closes_its_seam_on_them() -> None:
    """refine.reduced with held faces: the first ones come back bit for bit (the same three corner places each), the
    rest reduced to what the target leaves them, at least a quarter of it, and the mesh closed along the seam - also
    where the rest is reduced in pieces (CHUNK_FACES), whose borders join as the seam does; a held face at an edge
    more than two faces share is given back to the rest (pyfqmr would move the edge); where the seam does not come
    back whole the mesh is reduced without the held faces."""
    import numpy as np
    from pixal3d.staged import refine

    vertices, faces, held = held_sphere()
    target = len(faces) // 3
    for chunk in (refine.CHUNK_FACES, (len(faces) - held) // 4):
        chunks, refine.CHUNK_FACES = refine.CHUNK_FACES, chunk
        try:
            fewer_vertices, fewer_faces, kept = refine.reduced(vertices, faces, target, held)
        finally:
            refine.CHUNK_FACES = chunks
        assert kept == held and closed(fewer_faces), chunk
        assert triangle_places(fewer_vertices, fewer_faces[:kept]) == triangle_places(vertices, faces[:held])
        want = held + max(target - held, target // 4)
        assert want - 2 <= len(fewer_faces) <= want * 1.15, (chunk, len(fewer_faces), want)
    # a budget the held faces nearly fill: the rest keeps a quarter of it
    fewer_vertices, fewer_faces, kept = refine.reduced(vertices, faces, held + 50, held)
    assert len(fewer_faces) - kept >= (held + 50) // 4 - 2 and closed(fewer_faces)
    # a face of the rest twice over at the seam: the held face across that edge joins the rest
    width = int(faces.max()) + 1
    held_edges = set(refine._edge_keys(faces[:held], width).tolist())
    at_seam = next(i for i in range(held, len(faces))
                   if set(refine._edge_keys(faces[i:i + 1], width).tolist()) & held_edges)
    pinched = np.concatenate((faces, faces[at_seam:at_seam + 1]))
    fewer_vertices, fewer_faces, kept = refine.reduced(vertices, pinched, target, held)
    assert kept == held - 1, (kept, held)
    assert triangle_places(fewer_vertices, fewer_faces[:kept]) < triangle_places(vertices, faces[:held])
    # the seam broken: pyfqmr's rest comes back with a point of its border moved
    quadric = refine._Quadrics.__call__
    calls = []

    def moved(self: Any, vertices: Any, faces: Any, target: int) -> tuple:
        calls.append(len(faces))
        fewer_vertices, fewer_faces = quadric(self, vertices, faces, target)
        return fewer_vertices + (1e-3 if len(calls) == 1 else 0.0), fewer_faces

    refine._Quadrics.__call__ = moved
    try:
        fewer_vertices, fewer_faces, kept = refine.reduced(vertices, faces, target, held)
    finally:
        refine._Quadrics.__call__ = quadric
    assert kept == 0 and calls == [len(faces) - held, len(faces)], calls
    assert triangle_places(fewer_vertices, fewer_faces) == triangle_places(*refine._quadric(vertices, faces, target))


@test
def the_reduction_runs_pyfqmr_in_a_process_of_its_own() -> None:
    """refine.reduced hands pyfqmr's reductions to a process of its own (quadric_worker.py), whose tables go with it
    - none runs in this process -, and gets the same mesh, bit for bit, as from pyfqmr here; where that process cannot
    run, the reductions run here and the mesh is the same."""
    import numpy as np
    from pixal3d.staged import quadric_worker, refine

    vertices, faces, held = held_sphere()
    target = len(faces) // 3
    chunks, refine.CHUNK_FACES = refine.CHUNK_FACES, (len(faces) - held) // 4
    here, script = refine._quadric, quadric_worker.__file__
    try:
        def nowhere(vertices: Any, faces: Any, target: int) -> tuple:
            assert len(faces) <= target, "pyfqmr ran in the engine's process"
            return here(vertices, faces, target)

        refine._quadric = nowhere
        apart = refine.reduced(vertices, faces, target, held)
        refine._quadric = here
        quadric_worker.__file__ = script + ".missing"           # the process ends at once: the reductions run here
        alone = refine.reduced(vertices, faces, target, held)
    finally:
        refine.CHUNK_FACES, refine._quadric, quadric_worker.__file__ = chunks, here, script
    assert apart[2] == alone[2] == held, (apart[2], alone[2])
    assert np.array_equal(apart[0], alone[0]) and np.array_equal(apart[1], alone[1])


@test
def the_reduction_keeps_a_boxs_edges_and_corners() -> None:
    """refine.reduced puts each collapse's point at its quadric's optimum (pyfqmr), where cumesh's midpoint of an edge
    across a crease cuts the crease off: a finely divided box reduced fifty times over keeps every point on its faces
    and its eight corners."""
    import numpy as np
    from pixal3d.staged import refine

    side = 25
    u, v = np.meshgrid(np.linspace(-0.3, 0.3, side), np.linspace(-0.3, 0.3, side), indexing="ij")
    grid = np.stack((u.ravel(), v.ravel()), 1)
    quads = np.array([[i * side + j, (i + 1) * side + j, (i + 1) * side + j + 1, i * side + j + 1]
                      for i in range(side - 1) for j in range(side - 1)])
    square = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    points, faces = [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            plane = np.insert(grid, axis, sign * 0.3, axis=1)
            faces.append(square[:, ::-1] if (sign > 0) == (axis == 1) else square)
            faces[-1] = faces[-1] + sum(len(p) for p in points)
            points.append(plane)
    welded, where = np.unique(np.concatenate(points), axis=0, return_inverse=True)
    box = where.reshape(-1)[np.concatenate(faces)]
    fewer_vertices, fewer_faces, _ = refine.reduced(welded, box, len(box) // 50)
    assert len(fewer_faces) <= len(box) // 50 + 2 and closed(fewer_faces)
    off = np.abs(np.abs(fewer_vertices) - 0.3).min(1)
    assert off.max() < 1e-9, f"a point {off.max():.2e} off the box's faces"
    corners = {tuple(c) for c in np.array(np.meshgrid(*[[-0.3, 0.3]] * 3)).T.reshape(-1, 3)}
    assert corners <= {tuple(p) for p in np.round(fewer_vertices, 12)}


@test
def a_kept_refinement_hands_over_its_own_triangles_held_through_the_reduction_and_a_resume() -> None:
    """hand_over with the kept surface's own triangles (unseen.kept's count): reduced to the detail surface's faces
    (refine.detail_faces) around them, they lead the prop's mesh, each the same three places (fitted into the cube
    with the rest) - for Hi3D and Direct3D-V3, read from the front and from the back, and for a textured prop resumed
    at its finish. Where the seam does not hold, the mesh is reduced as one and the notes say so (keep_unseen own
    False)."""
    import numpy as np
    from pixal3d.staged import refine, unseen

    vertices, faces, held = held_sphere()
    target = len(faces) // 3
    real, detail, quadric = unseen.kept, refine.detail_faces, refine._Quadrics.__call__
    given = np.random.default_rng(9).uniform((0.05, -0.3, 0.1), (0.4, 0.3, 0.35), size=(36, 3)).astype(np.float32)
    refine.detail_faces = lambda resolution: target

    class Died(SystemExit):
        pass

    def die(prop: str, mesh: Any) -> None:
        raise Died()

    try:
        unseen.kept = lambda *args, **kwargs: (vertices, faces, held)
        for name, build, extra in (("H", {"hi3d": True}, {"refine_passes": (1536,)}), ("R", {"direct3d": True}, {})):
            payload = {**REQUESTS[name]["payload"], "mesh": (given, np.arange(36, dtype=np.int32).reshape(-1, 3))}
            for back in (False, True):
                ask = {"payload": payload, "refine_from_back": back, "refine_keep_unseen": True, **extra}
                world = World()
                world.run([request(name, **ask)], **build)
                assert world.states() == {name: "done"}, world.results
                mesh, notes = world.finished[name]
                own = (refine.half_turn(vertices) if back else vertices) * mesh.cube_scale
                assert len(mesh.faces) < len(faces) and "own" not in notes["keep_unseen"]
                assert triangle_places(np.float32(own), faces[:held]) == \
                    triangle_places(mesh.vertices.numpy(), mesh.faces[:held].numpy()), (name, back)
                resumed_own = own
                world = World()
                world.taps["finish"] = [die]
                try:
                    world.run([request(name, request_hash="k", **ask)], paired=False, **build)
                except Died:
                    pass
                world.taps.clear()
                world.finished.clear()
                world.run([request(name, request_hash="k", **ask)], resume=True, paired=False, **build)
                assert world.states() == {name: "done"}, name
                again = world.finished[name][0]
                assert triangle_places(np.float32(resumed_own), faces[:held]) == \
                    triangle_places(again.vertices.numpy(), again.faces[:held].numpy()), (name, back, "resumed")
            refine._Quadrics.__call__ = lambda self, v, f, t: (
                quadric(self, v, f, t)[0] + (1e-3 if len(f) != len(faces) else 0), quadric(self, v, f, t)[1])
            world = World()
            world.run([request(name, payload=payload, refine_keep_unseen=True, **extra)], **build)
            refine._Quadrics.__call__ = quadric
            mesh, notes = world.finished[name]
            assert notes["keep_unseen"]["own"] is False, notes
    finally:
        unseen.kept, refine._Quadrics.__call__, refine.detail_faces = real, quadric, detail


OVERLAP_WAIT_S = 3.0        # how long a watched reduction waits for another prop's sampling to step


def kept_batch(names: str, world: Any = None, raising: bool = False, ask: dict | None = None, let_go: bool = False,
               takes: int = 0, until_stopped: bool = False, **build: Any) -> tuple[Any, list[dict]]:
    """Direct3D-V3 props (R, R2, ...) whose keep step holds faces, refined in one batch, with refine.reduced watched:
    each call waits up to OVERLAP_WAIT_S for a sampling step of another prop and notes whether one came while it ran
    ("stepped": it ran beside that sampling) and how many reductions ran at once; `raising`: the first one fails;
    `ask`: more of the requests' fields; `let_go`: each keep step's first try runs out of video memory, so that the
    next lets go of the stage's network (the next prop loads it again); `takes`: bytes of the world's ram_room each
    reduction holds while it runs; `until_stopped`: each reduction then goes on until its stop is asked ("stopped"),
    OVERLAP_WAIT_S at most. -> (the world, the calls in the order they ended)."""
    import threading

    import numpy as np
    import torch
    from pixal3d.staged import refine, unseen

    vertices, faces, held = held_sphere()
    real_kept, real_reduced, detail = unseen.kept, refine.reduced, refine.detail_faces
    lock, running, started, calls, keeps = threading.Lock(), [0], [], [], [0]
    world = world or World()
    order = names.split(",")

    def stepped(name: str) -> bool:
        """Has another prop's sampling stepped since `name` rested after its stage (its reduction was handed on)?"""
        events = world.events()
        rested = [i for i, (kind, part, prop, *_) in enumerate(events)
                  if kind == "prop_rest" and part.startswith("d3d_s") and prop == name]
        return bool(rested) and any(kind == "step" and part.startswith("d3d_s") and prop != name
                                    for kind, part, prop, *_ in events[rested[-1] + 1:])

    def watched(v: Any, f: Any, target: int, kept: int = 0, stop: Any = None) -> tuple:
        with lock:
            running[0] += 1
            name = order[len(started) % len(order)]
            started.append(name)
            call = {"prop": name, "at_once": running[0], "stepped": False, "ended": False, "stopped": False}
            world.ram_room -= takes
        try:
            deadline = time.monotonic() + OVERLAP_WAIT_S
            while time.monotonic() < deadline and not call["stepped"]:
                call["stepped"] = stepped(name)
                time.sleep(0.01)
            if raising and name == order[0]:
                raise RuntimeError("the reduction failed (injected)")
            deadline = time.monotonic() + OVERLAP_WAIT_S
            while until_stopped and stop is not None and time.monotonic() < deadline:
                try:
                    stop.check()
                except BaseException:
                    call["stopped"] = True
                    raise
                time.sleep(0.01)
            answer = real_reduced(v, f, target, kept)
            call["ended"] = True
            return answer
        finally:
            with lock:
                running[0] -= 1
                calls.append(call)
                world.ram_room += takes

    def kept(*args: Any, **kwargs: Any) -> tuple:
        keeps[0] += 1
        if let_go and keeps[0] % 2:
            raise torch.OutOfMemoryError("out of memory (injected)")
        return vertices, faces, held

    try:
        unseen.kept = kept
        refine.reduced, refine.detail_faces = watched, (lambda resolution: len(faces) // 3)
        given = (vertices.astype(np.float32)[:36], np.arange(36).reshape(-1, 3))
        payload = {**REQUESTS["R"]["payload"], "mesh": given}
        world.run([request(name, payload=payload, refine_keep_unseen=True, **(ask or {})) for name in order],
                  direct3d=True, paired=False, **build)
    finally:
        unseen.kept, refine.reduced, refine.detail_faces = real_kept, real_reduced, detail
    return world, calls


@test
def a_reduction_runs_beside_the_next_props_sampling_and_makes_the_same_mesh() -> None:
    """refine.hand_over hands a kept mesh's reduction back as steps (types.FinishSteps): it runs while the part's
    next prop samples - the last prop's, which nothing follows in the part, before the part ends -, one at a time,
    and every prop's mesh is the one the sequential order (PIXAL3D_REFINE_OVERLAP=off) makes, bit for bit."""
    import os

    names = "R,R2,R3"
    world, calls = kept_batch(names)
    assert world.states() == dict.fromkeys(names.split(","), "done"), world.results
    assert [call["stepped"] for call in calls] == [True, True, False], calls
    assert max(call["at_once"] for call in calls) == 1, calls
    os.environ["PIXAL3D_REFINE_OVERLAP"] = "off"
    try:
        alone, sequential = kept_batch(names)
    finally:
        del os.environ["PIXAL3D_REFINE_OVERLAP"]
    assert not any(call["stepped"] for call in sequential), sequential
    for name in names.split(","):
        mesh, again = world.finished[name][0], alone.finished[name][0]
        assert all(bool((getattr(mesh, key) == getattr(again, key)).all()) for key in ("vertices", "faces")), name
        assert float(mesh.cube_scale) == float(again.cube_scale), name


@test
def a_reduction_runs_first_where_beside_it_the_next_stage_would_give_way() -> None:
    """The next prop's stage counts what the reduction under way may still take in RAM as taken
    (refine.reduction_ram: FinishSteps.ram_bytes / helper_ram_bytes, store.pinned_limit's `aside` / `beside`); where
    its page-locked RAM is then short, the reduction ends first - its mesh stored, as in the sequential order - and the
    stage runs at its level: the overlap never costs a level."""
    from pixal3d.staged import direct3d_memory as memory, refine

    counted: dict[int, int] = {}
    world = World()
    world.ram_room = 0
    world.taps["d3d_tokens"] = [lambda stage, count: counted.setdefault(stage, count)]
    world.run([request("R")], direct3d=True, paired=False)
    real = refine.reduction_ram
    refine.reduction_ram = lambda faces: (2 << 30, 0)    # more than the network's load the plan counted beside
    try:
        world = World()
        world.ram_room = memory.host_bytes({}, counted[1536]) + memory.STAGE_LOAD_RAM_MIB * memory.MIB
        world, calls = kept_batch("R,R2", world)
    finally:
        refine.reduction_ram = real
    assert world.states() == {"R": "done", "R2": "done"}, world.results
    assert not any(call["stepped"] for call in calls), calls
    for name in ("R", "R2"):
        noted = world.puts[name]["notes"]["direct3d"]
        assert noted["stages"] == [1536] and "retreat" not in noted, (name, noted)
    put = next(i for i, entry in enumerate(world.log) if "put_device" in entry and "R" in entry and refine.MESH in entry)
    lent = [i for i, entry in enumerate(world.log) if entry[:2] == ("store", "lend_pinned")]
    assert len(lent) == 2 and lent[0] < put < lent[1], (put, lent)


@test
def a_stage_whose_loan_would_not_fit_beside_the_reduction_waits_for_it() -> None:
    """A stage judged before its network is loaded again (the keep step of the prop before let it go) asks for its
    page-locked RAM once the network is in: where that loan would not fit beside what the reduction under way may
    still take, the stage waits for the reduction there too and keeps its level - the loan never runs out of memory
    for the overlap (the part's ladder would give the stage way)."""
    from pixal3d.staged import direct3d_memory as memory, refine

    counted: dict[int, int] = {}
    world = World()
    world.ram_room = 0
    world.taps["d3d_tokens"] = [lambda stage, count: counted.setdefault(stage, count)]
    world.run([request("R")], direct3d=True, paired=False)
    host, load = memory.host_bytes({}, counted[1536]), 4 << 30
    world = World()
    world.load_ram = {"d3d_t1536": load}            # more than the reduction is foreseen to take
    world.ram_room = host + load                    # in the sequential order the loan fits once the network is in
    world, calls = kept_batch("R,R2", world, let_go=True, takes=64 * memory.MIB)
    assert world.states() == {"R": "done", "R2": "done"}, world.results
    for name in ("R", "R2"):
        noted = world.puts[name]["notes"]["direct3d"]
        assert noted["stages"] == [1536] and "retreat" not in noted, (name, noted)
    loads = [entry[1] for entry in world.entries("load") if entry[1].startswith("d3d_t")]
    assert loads == ["d3d_t1536"] * 2, loads       # (the keep step of R let the network go)
    assert not any(call["stepped"] for call in calls), calls
    put = next(i for i, entry in enumerate(world.log) if "put_device" in entry and "R" in entry and refine.MESH in entry)
    loaded = [i for i, entry in enumerate(world.log) if entry[:2] == ("load", "d3d_t1536")]
    lent = [i for i, entry in enumerate(world.log) if entry[:2] == ("store", "lend_pinned")]
    assert len(lent) == 2 and loaded[1] < put < lent[1], (loaded, put, lent)


@test
def a_loan_that_looks_short_is_looked_at_again_after_the_freed_heap_goes_back() -> None:
    """A stage's loan of page-locked RAM takes the look its plan took (direct3d_memory.settled_room): where the room
    looks short - the network loaded again since the stage's own check, a reduction's freed heap still the process's -
    the freed heap is given back and the loan asked for then; a loan that fits asks for nothing, and one still short
    runs out of memory as the store says."""
    import types

    import torch
    from pixal3d.staged import direct3d_memory as memory, settle

    class Store:
        room = 0

        def pinned_limit(self, aside: int = 0, beside: int = 0) -> tuple[int, bool]:
            return self.room - aside - beside, True

        def lend_pinned(self, nbytes: int) -> int:
            if nbytes > self.room:
                raise torch.OutOfMemoryError("out of memory")
            return nbytes

    kept = settle.release_freed_ram
    try:
        for room, freed, lent, released in ((100, 50, True, 0), (99, 1, True, 1), (99, 0, False, 1)):
            store, calls = Store(), []
            store.room = room
            ctx = types.SimpleNamespace(store=store, steps_ram=lambda: (0, 0), finish_steps=lambda stored=True: None)

            def release(store: Any = store, freed: int = freed) -> int:
                calls.append(store.room)
                store.room += freed
                return freed

            settle.release_freed_ram = release
            try:
                granted = memory.lend(ctx, 100) == 100
            except torch.OutOfMemoryError:
                granted = False
            assert (granted, len(calls)) == (lent, released), (room, freed, granted, calls)
    finally:
        settle.release_freed_ram = kept


@test
def a_texture_quality_that_looks_short_is_weighed_again_once_the_process_has_made_room() -> None:
    """parts.resolution_fits takes the second look of every RAM rule (settle.settled) before a texture's quality is
    lowered: where the RAM its finish needs looks short the heap this process has freed is given back and the rule
    weighed again; still short, the dual grids made ahead for the batch's props - resting in RAM until each prop's
    encode, one perhaps still being made - go to rest in the store and it is weighed once more. A rule that fits
    asks for nothing, one still short says "ram". A grid at rest is read back for its prop's encode, the same grid,
    and its counts are known without it. A batch of three refined props in which the other props' grids alone make
    the RAM look short keeps every texture at the quality asked for."""
    import concurrent.futures
    import tempfile
    import types

    import torch
    from pixal3d.staged import parts, refine, settle
    from pixal3d.staged.store import MIB, PropStore

    kept = parts.ram_available_mib, parts.card_limits, settle.release_freed_ram
    voxels = 1_000_000
    need = int(parts.RAM_FLOOR_MIB + parts.hook_ram_mib(voxels))
    parts.card_limits = lambda ctx: None
    try:
        # the freed heap: (available, what a release gives back, the verdict, releases asked for)
        for available, freed, verdict, released in ((need, 50, None, 0), (need - 1, 1, None, 1),
                                                    (need - 1, 0, "ram", 1)):
            room, calls = [available], []

            def release(room: list = room, freed: int = freed, calls: list = calls) -> int:
                calls.append(room[0])
                room[0] += freed
                return freed

            settle.release_freed_ram = release
            parts.ram_available_mib = lambda room=room: room[0]
            ctx = types.SimpleNamespace(store=types.SimpleNamespace(), check=lambda: None)
            said = parts.resolution_fits(ctx, 0, 1, 1536, voxels=voxels)
            assert (said, len(calls)) == (verdict, released), (available, freed, said, calls)

        # the grids: two made ahead - one of them still being made - hold the RAM the rule needs until they rest
        settle.release_freed_ram = lambda: 0
        with tempfile.TemporaryDirectory() as folder:
            store = PropStore(Path(folder), "cpu", ram_mib=1, slots=0)
            store.begin({})
            grids = {}
            for name in ("R", "R2"):
                store.open_prop(name)
                generator = torch.Generator().manual_seed(len(name))
                grids[name] = (torch.randint(0, 1536, (300_000, 3), generator=generator, dtype=torch.int32),
                               torch.rand(300_000, 3, generator=generator),
                               torch.rand(300_000, 3, generator=generator) > 0.5)
            made, late = concurrent.futures.Future(), concurrent.futures.Future()
            made.set_result(grids["R"])
            store.mesh_grids = {"R": (1536, made), "R2": (1536, late)}
            threading.Timer(0.3, late.set_result, [grids["R2"]]).start()

            def at_hand() -> int:
                return sum(1 for _, grid in store.mesh_grids.values() if not isinstance(grid, refine._Rested))

            parts.ram_available_mib = lambda: need - (1 if at_hand() else 0)
            ctx = types.SimpleNamespace(store=store, check=lambda: None)
            assert parts.resolution_fits(ctx, 0, 1, 1536, voxels=voxels) is None
            assert at_hand() == 0 and late.done(), store.mesh_grids
            stats = store.stats()
            assert stats["ram_bytes"] <= MIB and stats["disk_bytes"] > 8 * MIB and not stats["queued"], stats
            prop = types.SimpleNamespace(id="R")
            counted = refine._counted(store, prop, {}, 1536, "cpu")
            assert counted == (300_000, refine._tokens(grids["R"][0], 1536)), counted
            assert "R" in store.mesh_grids                          # looked at, not taken
            back = refine._grid(store, prop, {}, 1536)
            assert all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(back, grids["R"]))
            assert "R" not in store.mesh_grids
            # a grid at rest for a resolution encode does not settle on is let go of, and the grid made anew
            real, anew = refine.dual_grid, []
            refine.dual_grid = lambda vertices, faces, resolution: anew.append(resolution) or grids["R"]
            try:
                refine._grid(store, types.SimpleNamespace(id="R2"), {"vertices": None, "faces": None}, 1408)
            finally:
                refine.dual_grid = real
            store.flush()
            assert anew == [1408] and not store.mesh_grids and not store.stats()["disk_bytes"], (anew, store.stats())
            # a grid a cancelled batch left being made: the rule waits for its thread, whose RAM goes with it
            left = threading.Thread(target=time.sleep, args=(0.3,), name=refine.GRID_THREAD, daemon=True)
            left.start()
            parts.ram_available_mib = lambda: need - (1 if left.is_alive() else 0)
            assert parts.resolution_fits(ctx, 0, 1, 1536, voxels=voxels) is None and not left.is_alive()
            store.close()

        # the batch: each prop's finish fits the RAM only once no other prop's grid is at hand
        names = "R,R2,R3"
        parts.ram_available_mib = lambda: 60_000
        plenty, _ = kept_batch(names)
        assert plenty.states() == dict.fromkeys(names.split(","), "done"), plenty.results
        most = max(int(plenty.puts[name]["coords_hr"]["voxels"][0]) for name in names.split(","))
        world = World()

        def available() -> int:
            pending = getattr(world.store, "mesh_grids", None) or {}
            others = sum(1 for prop, (_, grid) in pending.items()
                         if type(grid).__name__ != "_Rested" and prop != world.now[1])
            return int(parts.RAM_FLOOR_MIB + parts.hook_ram_mib(most)) + (0 if others else 8)

        parts.ram_available_mib = available
        world, _ = kept_batch(names, world)
        assert world.states() == dict.fromkeys(names.split(","), "done"), world.results
        for name in names.split(","):
            stored = world.puts[name]["coords_hr"]
            assert int(stored["res"][0]) == 1536 and "memory_cap" not in world.finished[name][1], \
                (name, stored["res"], world.finished[name][1].get("memory_cap"))
            assert torch.equal(stored["coords"], plenty.puts[name]["coords_hr"]["coords"]), name
            assert torch.equal(world.puts[name]["shape_slat"]["feats"], plenty.puts[name]["shape_slat"]["feats"]), name
        rested = [entry[2] for entry in world.log if entry[:2] == ("store", "put_device") and entry[3] == refine.GRID]
        assert rested, "no grid went to rest although the rule looked short"
    finally:
        parts.ram_available_mib, parts.card_limits, settle.release_freed_ram = kept


@test
def a_failed_cancelled_or_killed_reduction_beside_the_next_prop_stays_its_own() -> None:
    """A reduction under way that fails fails its own prop alone, the next goes on; a cancel while it runs leaves no
    helper process; a process killed while it runs resumes the batch to the same meshes."""
    import psutil

    world, calls = kept_batch("R,R2", raising=True)
    assert world.states() == {"R": "failed", "R2": "done"}, world.results
    assert "injected" in world.results["R"]["error"]["detail"] and calls[0]["stepped"], (world.results, calls)
    world = World()
    world.cancel_at = ("d3d_s1536", "R2", 2)
    world, calls = kept_batch("R,R2", world)
    assert world.states() == {"R": "cancelled", "R2": "cancelled"}, world.results
    assert calls and calls[0]["stepped"], calls
    assert not [child for child in psutil.Process().children(recursive=True)
                if "quadric_worker" in " ".join(child.cmdline())], "a helper process is left"

    class Died(SystemExit):
        pass

    whole, _ = kept_batch("R,R2")
    world = World()
    world.fail_step[("d3d_s1536", "R2", 2)] = [Died()]     # the process ends while R's reduction runs
    try:
        kept_batch("R,R2", world, ask={"request_hash": "k"})
    except Died:
        pass
    world.finished.clear()
    world, _ = kept_batch("R,R2", world, ask={"request_hash": "k"}, resume=True)
    assert world.states() == {"R": "done", "R2": "done"}, world.results
    for name in ("R", "R2"):
        assert bool((world.finished[name][0].faces == whole.finished[name][0].faces).all()), name


@test
def a_cancel_ends_the_reduction_under_way_and_stores_nothing_of_it() -> None:
    """A cancel asked while a prop's reduction runs beside the next prop's sampling ends the reduction where it
    stands - its helper process at once - rather than wait for its end: the batch is cancelled with nothing of that
    prop stored (no mesh, no dual grid started). The reduction itself, stopped while its helper works, raises
    Cancelled, runs nothing in this process and leaves no helper; and the wait for a reduction under way (a stage
    that does not fit beside it, the keep step of the next prop, the part's end) is a cancel point."""
    import threading
    import types as pytypes

    import psutil
    from pixal3d.staged import quadric_worker, refine
    from pixal3d.staged.runner import _Tail
    from pixal3d.staged.types import Cancelled, FinishSteps

    def helpers() -> list:
        return [child for child in psutil.Process().children(recursive=True)
                if "quadric_worker" in " ".join(child.cmdline())]

    # the batch: R's reduction is under way when the cancel comes at R2's second sampling step
    world = World()
    world.cancel_at = ("d3d_s1536", "R2", 2)
    world, calls = kept_batch("R,R2", world, until_stopped=True)
    assert world.states() == {"R": "cancelled", "R2": "cancelled"}, world.results
    assert [(call["prop"], call["stepped"], call["stopped"], call["ended"]) for call in calls] == \
        [("R", True, True, False)], calls
    assert refine.MESH not in world.puts.get("R", {}), sorted(world.puts.get("R", {}))
    assert not getattr(world.store, "mesh_grids", None), "a dual grid was started for a cancelled prop"
    assert not helpers(), "a helper process is left"

    # the reduction: stopped while its helper is given a piece
    vertices, faces, held = held_sphere()
    stop, sent = refine._Stop(), []
    here, send = refine._quadric, quadric_worker.send

    def nowhere(vertices: Any, faces: Any, target: int) -> tuple:
        assert len(faces) <= target, "a stopped reduction went on in the engine's process"
        return here(vertices, faces, target)

    def stopping(stream: Any, array: Any) -> None:
        sent.append(len(array))
        if len(sent) == 2:
            stop()
        send(stream, array)

    refine._quadric, quadric_worker.send = nowhere, stopping
    try:
        try:
            refine.reduced(vertices, faces, len(faces) // 3, held, stop)
            raise AssertionError("a stopped reduction ran to its end")
        except Cancelled:
            pass
        assert len(sent) <= 3, sent                 # (the piece under way, no other)
        assert not helpers(), "a stopped reduction left its helper process"
        try:
            refine.reduced(vertices, faces, len(faces) // 3, held, stop)     # stopped before it began
            raise AssertionError("a reduction began after its stop")
        except Cancelled:
            pass
        assert not helpers(), "a reduction that never began left a helper process"
    finally:
        refine._quadric, quadric_worker.send = here, send

    # the wait: a cancel asked while the GPU thread waits for the steps a part handed back
    for stored in (True, False):
        runner = _bare_runner([])
        gate, asked, results = threading.Event(), [], []
        steps = FinishSteps(steps=[("cpu", lambda state: gate.wait(OVERLAP_WAIT_S))], state={},
                            result=lambda state: results.append(1) or {},
                            cancel=lambda: (asked.append(1), gate.set()))
        prop = pytypes.SimpleNamespace(id="R", part="d3d_s1536", state="resting")
        runner._tails.append(_Tail(prop, steps, part="d3d_s1536"))
        runner._pump_tails(until=lambda: True)
        runner.ctx.cancelled = lambda: True
        began = time.monotonic()
        try:
            runner._finish_part_steps(stored)
            raise AssertionError(f"the wait (stored={stored}) went on to the step's end through a cancel")
        except Cancelled:
            pass
        runner._drop_part_steps()
        assert asked == [1] and not runner._tails and not results, (stored, asked, runner._tails, results)
        assert time.monotonic() - began < OVERLAP_WAIT_S / 2, time.monotonic() - began
        runner._worker.shutdown(wait=True)


@test
def a_refiners_mesh_is_handed_over_as_the_detail_surface_of_its_grid() -> None:
    """refine.detail_faces: four million faces at 1536 and as the grid's square below (1024: 1.78 M); hand_over reduces
    a refiner's mesh that keeps nothing to that count, on the CPU here (cumesh where there is a card)."""
    import numpy as np
    from pixal3d.staged import refine

    assert refine.detail_faces(1536) == refine.DETAIL_FACES == 4_000_000
    assert refine.detail_faces(1024) == 1_777_778
    vertices, faces, _ = held_sphere()
    detail = refine.detail_faces
    refine.detail_faces = lambda resolution: len(faces) // 4
    try:
        world = World()
        payload = {**REQUESTS["R"]["payload"], "mesh": (vertices.astype(np.float32), faces.astype(np.int32))}
        world.run([request("R", payload=payload)], direct3d=True)
        assert world.states() == {"R": "done"}, world.results
        mesh = world.finished["R"][0]
        # (the fake refiner draws a mesh of its own, larger than this: reduced to about the count)
        assert len(faces) // 4 * 0.8 <= len(mesh.faces) <= len(faces) // 4 * 1.15, len(mesh.faces)
        assert signed_volume(mesh.vertices.numpy(), mesh.faces.numpy()) > 0, "the detail surface faces out"
    finally:
        refine.detail_faces = detail


def signed_volume(vertices: Any, faces: Any) -> float:
    import numpy as np

    v = np.asarray(vertices, dtype=np.float64)
    a, b, c = (v[np.asarray(faces)[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


@test
def a_refiners_surface_that_faces_in_is_handed_over_facing_out() -> None:
    """refine.facing_out: a closed surface wound inward (signed volume below zero) comes back turned over, every
    triangle the same three corners; one facing out comes back as it is. hand_over runs every refiner's mesh through
    it: the detail surface's file promises a surface that faces out."""
    import numpy as np
    from pixal3d.staged import refine

    vertices, faces, _ = held_sphere()
    assert signed_volume(vertices, faces) > 0
    assert refine.facing_out(vertices, faces) is faces
    inward = faces[:, [0, 2, 1]]
    turned = refine.facing_out(vertices, inward)
    assert signed_volume(vertices, turned) > 0 and np.array_equal(np.sort(turned, 1), np.sort(faces, 1))
    real = refine.coarsened
    try:                                    # a refiner whose extraction winds inward: handed over facing out
        refine.coarsened = lambda v, f, target, device: (v, np.ascontiguousarray(f[:, [0, 2, 1]]))
        world = World()
        payload = {**REQUESTS["R"]["payload"], "mesh": (vertices.astype(np.float32), faces.astype(np.int32))}
        world.run([request("R", payload=payload)], direct3d=True)
        assert world.states() == {"R": "done"}, world.results
        mesh = world.finished["R"][0]
        assert signed_volume(mesh.vertices.numpy(), mesh.faces.numpy()) > 0
    finally:
        refine.coarsened = real


@test
def a_refinement_that_keeps_what_its_picture_does_not_show_hands_over_the_kept_surface_and_only_then() -> None:
    """PropRequest.refine_keep_unseen, for Hi3D and Direct3D-V3, read from the front and from the back: hand_over
    hands unseen.kept the given shape and the refiner's mesh in the picture's frame (both turned half round where it
    shows the back) at the request's resolution, and hands on what it makes, turned back and fitted into the cube with
    the scale that takes it back out. Without the switch it is never called and the mesh is the refiner's, as an
    unchanged kept surface makes it too. Where it cannot be made - out of the card's memory three times (beside the
    refiner's network, without it, and from the refiner's mesh reduced first in smaller parts), or any other error -
    the refiner's mesh goes on and the notes say why."""
    import numpy as np
    import torch
    from pixal3d.staged import refine, unseen

    turn = np.array([-1.0, 1.0, -1.0])
    points = np.random.default_rng(9).uniform((0.05, -0.3, 0.1), (0.4, 0.3, 0.35), size=(36, 3)).astype(np.float32)
    faces = np.arange(36, dtype=np.int32).reshape(-1, 3)
    calls: list = []
    real = unseen.kept
    try:
        for name, build, extra, network in (("H", {"hi3d": True}, {"refine_passes": (1536,)}, "hi3d_vae"),
                                            ("R", {"direct3d": True}, {}, "d3d_t1536")):
            payload = {**REQUESTS[name]["payload"], "mesh": (points, faces)}
            for back in (False, True):
                def run(keep: bool, kept: Any) -> tuple:
                    unseen.kept = kept
                    calls.clear()
                    world = World()
                    world.run([request(name, payload=payload, refine_from_back=back, refine_keep_unseen=keep,
                                       **extra)], **build)
                    assert world.states() == {name: "done"}, world.results
                    return world, world.finished[name][0], world.finished[name][1]

                def same(given: Any, refined: Any, resolution: int, device: str, parents: int = 0) -> tuple:
                    calls.append((given, refined, resolution, parents))
                    return (*refined, 0)

                _, plain, notes = run(False, same)
                assert not calls and "keep_unseen" not in notes, (name, back)
                _, unchanged, notes = run(True, same)
                assert len(calls) == 1 and notes["keep_unseen"]["kept"] and notes["keep_unseen"]["made"] == "beside", notes
                (given, given_faces), refined, resolution, _ = calls[0]
                assert np.allclose(given, points * (turn if back else 1)) and np.array_equal(given_faces, faces)
                assert resolution == REQUESTS[name]["resolution"]
                assert torch.equal(unchanged.vertices, plain.vertices) and torch.equal(unchanged.faces, plain.faces)
                assert np.allclose(refine.half_turn(refined[0]) if back else refined[0],
                                   plain.vertices.double().numpy() / plain.cube_scale, atol=1e-6)

                big = np.array([[0.7, 0.1, 0.2], [-0.2, 0.3, 0.1], [0.1, -0.4, 0.3], [0.2, 0.2, -0.3]])
                tetra = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
                _, mesh, _ = run(True, lambda *args, **kwargs: (big, tetra, 0))
                own = big * (turn if back else 1)
                assert abs(mesh.cube_scale - refine.CUBE_FIT / 0.7) < 1e-6, mesh.cube_scale
                assert np.allclose(mesh.vertices.double().numpy() / mesh.cube_scale, own, atol=1e-6)
                assert np.array_equal(mesh.faces.numpy(), tetra)

                def short(*args: Any, **kwargs: Any) -> tuple:
                    calls.append(args)
                    raise torch.OutOfMemoryError("out of memory (injected into the kept surface)")

                world, mesh, notes = run(True, short)
                dropped = [entry[1] for entry in world.entries("drop")]
                assert len(calls) == 3 and network in dropped, (name, dropped)
                assert calls[-1][4] == unseen.PARENTS // 4 and calls[0][4] == unseen.PARENTS, [c[4] for c in calls]
                assert notes["keep_unseen"]["kept"] is False and notes["keep_unseen"]["by"] == "card"
                assert torch.equal(mesh.vertices, plain.vertices) and torch.equal(mesh.faces, plain.faces)

                def broken(*args: Any, **kwargs: Any) -> tuple:
                    calls.append(args)
                    raise ValueError("no surface")

                _, mesh, notes = run(True, broken)
                assert len(calls) == 1 and notes["keep_unseen"]["by"] == "error", notes
                assert torch.equal(mesh.vertices, plain.vertices)
    finally:
        unseen.kept = real


def torch_float32() -> Any:
    import torch

    return torch.float32


def torch_int32() -> Any:
    import torch

    return torch.int32


@test
def hi3d_props_resume_at_their_finish_with_their_own_mesh() -> None:
    class Died(SystemExit):
        pass

    def die(prop: str, mesh: Any) -> None:
        if prop == "H":
            raise Died()

    world = World()
    world.taps["finish"] = [die]
    try:
        world.run([request("H", request_hash="h"), request("A", request_hash="a")], hi3d=True, paired=False)
    except Died:
        pass
    else:
        raise AssertionError("the simulated process death was swallowed")
    assert "H" in world.checkpoints(), world.checkpoints()
    world.taps.clear()
    world.log.clear()
    world.finished.clear()
    world.run([request("H", request_hash="h"), request("A", request_hash="a")], resume=True, hi3d=True, paired=False)
    assert world.states() == {"H": "done", "A": "done"}, world.results
    assert [part for part, prop in world.starts() if prop == "H"] == ["finish"]
    want = {name: value for name, value in hi3d_alone("H").items() if name.startswith("mesh/")}
    got = {f"mesh/{name}": getattr(world.finished["H"][0], name) for name in ("vertices", "faces", "coords", "attrs")}
    assert not differing(got, want), differing(got, want)

    # resumed alone, a Hi3D prop needs the texture decoder and nothing else
    world = World()
    world.taps["finish"] = [die]
    try:
        world.run([request("H", request_hash="h")], hi3d=True, paired=False)
    except Died:
        pass
    world.taps.clear()
    world.log.clear()
    world.run([request("H", request_hash="h")], resume=True, hi3d=True, paired=False)
    assert {name for _, name, _ in world.entries("load")} == {"tex_dec"}, world.entries("load")


@test
def a_hi3d_decode_gets_the_cap_less_the_allocators_margin_and_less_again_on_the_tight_rung() -> None:
    from pixal3d.staged import hi3d

    if REAL_LOADER:             # the fake loader answers the cap it was given: the budgets come from it
        return
    budgets: list = []
    world = World()
    world.taps["hi3d_decode"] = [lambda index, budget_mib: budgets.append((index, budget_mib))]
    world.fail_step[("hi3d_d2", "I", 1)] = [oom()]
    world.run(requests("I"), hi3d=True, paired=False)
    assert world.states() == {"I": "done"}, world.results
    normal = world.limit - hi3d.DECODE_MARGIN_MIB
    assert budgets == [(0, normal), (1, normal), (1, normal * hi3d.TIGHT_SHARE)], budgets


@test
def a_hi3d_encode_out_of_memory_lowers_the_resolution_and_the_prop_is_told() -> None:
    """The shape encoder at the request's resolution runs out of memory: the mesh is encoded 128 lower (down to
    1024), the prop's texture made there, and the "memory_cap" note tells the artist, as Pixal3D's upsample does.
    At 1024 an out-of-memory error reaches the ladder."""
    tried: list = []

    def fail_once(resolution: int, voxels: int) -> None:
        tried.append(resolution)
        if len(tried) == 1:
            raise oom()

    world = World()
    world.taps["encode_mesh"] = [fail_once]
    world.run([request("H", resolution=1536)], hi3d=True, paired=False)
    assert world.states() == {"H": "done"}, world.results
    assert tried == [1536, 1408], tried
    assert int(world.puts["H"]["coords_hr"]["res"][0]) == 1408
    assert world.puts["H"]["notes"]["memory_cap"] == {"by": "card", "resolution": 1408, "without": 1536,
                                                     "tokens": world.puts["H"]["notes"]["memory_cap"]["tokens"]}
    assert world.finished["H"][0].resolution == 1408
    tried.clear()
    world = World()
    world.taps["encode_mesh"] = [lambda resolution, voxels: (_ for _ in ()).throw(oom())]
    world.run([request("H", resolution=1024)], hi3d=True, paired=False, spill=False)
    assert world.states() == {"H": "failed"} and world.results["H"]["error"]["kind"] == "oom", world.results


@test
def without_hi3d_files_only_hi3d_props_fail() -> None:
    world = World()
    world.run(requests("HA"))
    assert world.states() == {"H": "failed", "A": "done"}, world.results
    assert world.results["H"]["error"]["kind"] == "missing_file"
    assert not [part for part, prop in world.starts() if prop == "H"]


@test
def a_hi3d_prop_frees_its_items_as_their_last_reader_ends() -> None:
    world = World()
    world.run(requests("H"), hi3d=True, paired=False)
    discarded = [entry[3] for entry in world.entries("store", "discard") if entry[2] == "H"]
    for key in ("hi3d_ss64", "cutout", "hi3d_cond", "hi3d_coords", "hi3d_lat", "hi3d_frames", "hi3d_rng",
                "rng_ss", "coords_ss", "dino1024", "cond_tex", "rng_hr", "refined_mesh", "mesh_subs"):
        assert key in discarded, (key, discarded)
    assert discarded.count("hi3d_lat") == 3, discarded
    assert "dino512" not in [entry[3] for entry in world.entries("store", "put_device") if entry[2] == "H"]


D3D_STORED = ("coords_hr", "shape_slat", "tex_slat", "refined_mesh", "mesh_subs")


def d3d_signature(world: World, prop_id: str) -> dict[str, Any]:
    """What a Direct3D-V3 prop left behind: the last value of each of its items and the decoded mesh."""
    puts = world.puts[prop_id]
    tensors = {f"{key}/{name}": value for key in D3D_STORED if key in puts for name, value in puts[key].items()}
    mesh, _ = world.finished[prop_id]
    tensors.update({f"mesh/{name}": getattr(mesh, name) for name in ("vertices", "faces", "coords", "attrs")})
    return tensors


def d3d_alone(name: str, **changes: Any) -> dict[str, Any]:
    key = repr((name, sorted(changes.items())))
    if key not in _alone:
        world = World()
        world.run([request(name, **changes)], direct3d=True)
        assert world.states() == {name: "done"}, world.results
        _alone[key] = d3d_signature(world, name)
    return _alone[key]


def d3d_own(world: World, prop: str) -> list[str]:
    return [part for part, who in world.starts() if who == prop]


@test
def direct3d_props_refine_their_given_shape_in_their_own_parts() -> None:
    """A Direct3D-V3 prop: its picture's contexts and its plan, the stage it names, then the parts both refiners
    share; no sparse structure. Beside Pixal3D's and Hi3D's props in one batch every prop is
    made as alone, and a refiner's mesh is handed over as a closed surface, Pixal3D's not."""
    from pixal3d.staged import PARTS

    world = World()
    world.run([request("R"), request("S"), request("A"), request("H", refine_passes=(1536,))],
              hi3d=True, direct3d=True, paired=False)
    assert world.states() == dict.fromkeys("RSAH", "done"), world.results
    tail = ["mesh_encode", "cond_hr", "tex", "finish"]
    assert d3d_own(world, "R") == ["cutout", "camera", "features", "d3d_cond", "d3d_s1536", *tail], d3d_own(world, "R")
    assert d3d_own(world, "S") == ["cutout", "features", "d3d_cond", "d3d_s1536", *tail], d3d_own(world, "S")
    order = [part for part, _ in world.starts()]
    assert order == sorted(order, key=PARTS.index), order
    for name in "RS":
        different = differing(d3d_signature(world, name), d3d_alone(name))
        assert not different, f"Direct3D-V3 prop {name} differs from the same prop made alone in: {different}"
        assert world.puts[name]["notes"]["direct3d"]["stages"] == [1536]
    expect_alone(world, "A")
    assert {name: world.finished[name][0].closed for name in "RSAH"} == {"R": True, "S": True, "A": False, "H": True}
    mesh, _ = world.finished["R"]
    assert float(mesh.vertices.abs().max()) <= 0.5 and mesh.vertices.dtype == torch_float32()
    sampled = []
    world = World()
    world.taps["d3d_condition"] = [lambda sizes, mode: sampled.append(sizes)]
    world.run([request("R")], direct3d=True)
    assert sampled == [(1024, 1536)], "the 1536 stage alone has the fallback's picture size ready too"


@test
def the_plan_foresees_the_first_stage_and_only_a_1536_stage_alone_gives_way_there() -> None:
    """direct3d.plan foresees the first stage the request names against the cap (direct3d_memory.shortfall): a 1536
    stage alone that does not fit becomes the 1024 stage alone, its retreat noted, before any stage loads; where that
    does not fit either, or the first stage of any other plan does not, the prop fails with kind "oom" and the words of
    a shape too large, no stage's network loaded."""
    from pixal3d.staged import direct3d, direct3d_memory as memory

    if REAL_LOADER:             # the fake loader answers the cap it was given: the rule compares with it
        return
    counted: dict[int, int] = {}
    kept = memory.sample_mib
    try:
        for asked, too_big, stages in (((1536,), (), [1536]), ((1536,), (1536,), [1024]), ((1536,), (1536, 1024), None),
                                       ((1024,), (1024,), None), ((512, 1024, 1536), (512,), None),
                                       ((1024, 1536), (1024,), None)):
            world = World()
            counted.clear()
            world.taps["d3d_tokens"] = [lambda stage, count: counted.setdefault(stage, count)]
            memory.sample_mib = lambda tokens, use, largest=0: world.limit + 1 if tokens in [
                counted[s] for s in too_big if s in counted] else 1
            world.run([request("R", refine_stages=asked), request("A")], direct3d=True, paired=False)
            assert world.states() == {"R": "done" if stages else "failed", "A": "done"}, (asked, world.results)
            if stages is None:
                error = world.results["R"]["error"]
                assert error["kind"] == "oom" and f"tokens at {too_big[-1]}" in error["detail"], world.results
                assert "too large to refine" in error["detail"], error
                assert not [name for _, name, *_ in world.entries("load") if name.startswith("d3d_t")]
                continue
            noted = world.puts["R"]["notes"]["direct3d"]
            assert noted["stages"] == stages and noted["asked"] == list(asked), noted
            assert [part for part in d3d_own(world, "R") if part.startswith("d3d_")] == ["d3d_cond", f"d3d_s{stages[0]}"]
            if stages != list(asked):
                assert noted["retreat"]["from"] == 1536 and noted["retreat"]["to"] == 1024, noted
                assert "d3d_t1536" not in [name for _, name, *_ in world.entries("load")]
            else:
                assert "retreat" not in noted, noted
    finally:
        memory.sample_mib = kept


@test
def a_direct3d_request_that_names_no_stage_or_falling_stages_is_refused_before_any_part() -> None:
    world = World()
    world.run([request("R", refine_stages=()), request("R2", refine_stages=(1536, 512)), request("A")], direct3d=True)
    assert world.states() == {"R": "failed", "R2": "failed", "A": "done"}, world.results
    assert {world.results[name]["error"]["kind"] for name in ("R", "R2")} == {"input"}, world.results
    assert not [part for part, prop in world.starts() if prop in ("R", "R2")]


@test
def the_plan_counts_the_page_locked_ram_a_stage_borrows() -> None:
    """A stage whose forward's page-locked RAM (direct3d_memory.host_bytes) the store cannot lend (pinned_room) does
    not fit: a 1536 stage alone gives way to the 1024 stage alone, else the prop fails with words that name the RAM. The plan counts
    beside them what loading the stage's network leaves in the process (STAGE_LOAD_RAM_MIB), so that the stage's own
    judgement at its start finds the room the plan saw. Each stage borrows its bytes from the store and gives the same
    back, an attempt that ran out of memory too."""
    from pixal3d.staged import direct3d_memory as memory

    counted: dict[int, int] = {}
    world = World()
    world.ram_room = 0                  # (both stages counted)
    world.taps["d3d_tokens"] = [lambda stage, count: counted.setdefault(stage, count)]
    world.run([request("R")], direct3d=True, paired=False)
    load = memory.STAGE_LOAD_RAM_MIB * memory.MIB
    for stage, short, stages in ((1536, 0, [1536]), (1536, 1, [1024]), (1024, 0, [1024]), (1024, 1, None)):
        world = World()
        world.ram_room = memory.host_bytes({}, counted[stage]) + load - short
        world.run([request("R")], direct3d=True, paired=False)
        if stages is None:
            assert world.states() == {"R": "failed"} and "of RAM" in world.results["R"]["error"]["detail"], \
                world.results
            continue
        assert world.states() == {"R": "done"}, world.results
        noted = world.puts["R"]["notes"]["direct3d"]
        assert noted["stages"] == stages, noted
        assert (stages == [1024]) == ("retreat" in noted) and noted.get("retreat", {"by": "ram"})["by"] == "ram", noted
    world = World()
    world.fail_step[("d3d_s1536", "R", 2)] = [oom()]
    world.run([request("R")], direct3d=True, paired=False)
    lent = [entry[2] for entry in world.entries("store", "lend_pinned")]
    given = [entry[2] for entry in world.entries("store", "give_back")]
    assert len(lent) == 2 and lent == given, (lent, given)


@test
def an_asked_1536_stage_alone_foreseen_not_to_fit_gives_way_to_the_1024_stage() -> None:
    """refine_stages (1536,) whose tokens the rule foresees not to fit: no sampling at 1536, the 1024 stage alone on
    the given shape instead."""
    from pixal3d.staged import direct3d_memory as memory

    if REAL_LOADER:
        return
    counted: dict[int, int] = {}
    sampled: list[int] = []
    world = World()
    world.taps["d3d_tokens"] = [lambda stage, count: counted.setdefault(stage, count)]
    world.taps["d3d_sample"] = [lambda stage, tokens, rows, **_: sampled.append(stage)]
    kept = memory.sample_mib
    try:
        memory.sample_mib = lambda tokens, use, largest=0: world.limit + 1 if tokens == counted.get(1536) else 1
        world.run([request("R", refine_stages=(1536,))], direct3d=True, paired=False)
    finally:
        memory.sample_mib = kept
    assert world.states() == {"R": "done"}, world.results
    assert sampled == [1024], sampled
    assert world.puts["R"]["notes"]["direct3d"]["retreat"]["to"] == 1024


@test
def a_finished_sampling_is_never_lost_to_its_surface() -> None:
    """A surface that runs out of video memory beside the stage's network is made again with the network let go,
    then with its tables in RAM - the same mesh as one made at once, the 1536 stage kept, nothing sampled again. Only
    a surface no try makes gives the stage up, which the notes and the artist's words say."""
    from pixal3d.staged import direct3d

    if REAL_LOADER:
        return
    plain = d3d_alone("R")
    for ooms, tables in ((1, [None, None]), (2, [None, None, "cpu"])):
        world = World()
        world.surface_ooms = {1536: ooms}
        seen: list = []
        sampled: list = []
        world.taps["d3d_extract"] = [lambda stage, tables, beside: seen.append((tables, beside))]
        world.taps["d3d_sample"] = [lambda stage, tokens, rows, **_: sampled.append(stage)]
        world.run([request("R")], direct3d=True, paired=False)
        assert world.states() == {"R": "done"} and sampled == [1536], (world.results, sampled)
        # the first try beside the stage's network, every later one with it let go
        assert seen == [(tables[0], True), *[(each, False) for each in tables[1:]]], seen
        assert "retreat" not in world.puts["R"]["notes"]["direct3d"], world.puts["R"]["notes"]
        assert not differing(d3d_signature(world, "R"), plain), ooms
    world = World()
    world.surface_ooms = {1536: 3}
    world.run([request("R")], direct3d=True, paired=False)
    retreat = world.puts["R"]["notes"]["direct3d"]["retreat"]
    assert world.states() == {"R": "done"} and retreat["from"] == 1536 and retreat["to"] == 1024, world.results
    assert retreat["why"] == direct3d.gave_way_words(1536, None, surface=True), retreat
    assert "surface_lost" not in world.puts["R"]["notes"]["direct3d"]


@test
def the_sampling_rule_counts_a_crowded_window_where_the_class_copies_windows() -> None:
    """sample_mib's largest-window term: an RTX 20xx's padded SageAttention copies a window whole (its class's
    window figure, only where its int8 attention runs); an RTX 30xx's and the exact paths count tokens alone. Four
    props measured on an RTX 2060 SUPER lie under the rule (tokens, largest window, reserved MiB); a GTX 10xx's padded
    SageAttention the same with its own figure."""
    from pixal3d.staged import direct3d_cards as cards, direct3d_memory as memory

    both = cards.Kernels(True, True, "turing")
    for tokens, largest, measured in ((55_348, 30_818, 3_540), (103_516, 43_156, 4_562), (130_983, 59_811, 5_340),
                                      (137_869, 94_923, 6_132)):
        rule = memory.sample_mib(tokens, both, largest)
        assert measured <= rule < measured + 1_200, (tokens, rule)       # (16.7 KiB a token there against 27.5)
        assert rule - memory.sample_mib(tokens, both) == largest * memory.FIGURES["turing"].window_kib_per_token / 1024
    # a GTX 10xx's padded SageAttention, measured under the 8 GB cap: Boy, mech, Ork, Knight at 1536, the Tree at 1024
    pascal = cards.Kernels(True, True, "pascal")
    for tokens, largest, measured in ((55_348, 30_818, 3_780), (103_516, 43_156, 5_084), (130_983, 59_811, 5_828),
                                      (119_108, 79_712, 5_710), (130_559, 41_096, 6_036)):
        rule = memory.sample_mib(tokens, pascal, largest)
        assert measured <= rule < measured + 600, (tokens, rule)
        window = largest * memory.FIGURES["pascal"].window_kib_per_token / 1024
        assert abs(rule - memory.sample_mib(tokens, pascal) - window) < 1e-6
    for use in (cards.Kernels(True, True, "ampere"), cards.Kernels(False, False, "turing"),
                cards.Kernels(False, False, "pascal")):
        assert memory.sample_mib(100_000, use, 90_000) == memory.sample_mib(100_000, use), use


@test
def a_stage_given_way_at_its_start_says_what_was_short() -> None:
    """A 1536 stage alone given way says why, in the prop's notes and in the words the launcher shows
    (direct3d.gave_way_words): video memory short - needed and free as the rule and the cap say -, or the page-locked
    RAM the store cannot lend, whose advice names who holds it (other programs, or the 3D tool's own share: a
    restart); an attempt that ran out of memory as it ran says that."""
    from pixal3d.staged import direct3d, direct3d_memory as memory

    if REAL_LOADER:
        return
    counted: dict[int, int] = {}
    world = World()
    world.ram_room = 0                  # (both stages counted)
    world.taps["d3d_tokens"] = [lambda stage, count: counted.setdefault(stage, count)]
    world.run([request("R")], direct3d=True, paired=False)
    kept = memory.sample_mib
    try:
        memory.sample_mib = lambda tokens, use, largest=0: world.limit + 2048 if tokens == counted[1536] else 1
        world = World()
        world.run([request("R", refine_stages=(1536,))], direct3d=True, paired=False)
    finally:
        memory.sample_mib = kept
    retreat = world.puts["R"]["notes"]["direct3d"]["retreat"]
    assert world.states() == {"R": "done"} and retreat["by"] == "card", (world.results, retreat)
    assert (retreat["needed_mib"], retreat["free_mib"]) == (world.limit + 2048, world.limit), retreat
    assert retreat["why"] == direct3d.gave_way_words(1536, memory.Lack("card", world.limit + 2048, world.limit))
    assert "of video memory and" in retreat["why"] and "close other programs" in retreat["why"], retreat
    world = World()
    world.ram_room = memory.host_bytes({}, counted[1536]) + memory.STAGE_LOAD_RAM_MIB * memory.MIB - 1
    world.run([request("R", refine_stages=(1536,))], direct3d=True, paired=False)
    retreat = world.puts["R"]["notes"]["direct3d"]["retreat"]
    assert world.states() == {"R": "done"} and retreat["by"] == "ram", (world.results, retreat)
    assert "of RAM and" in retreat["why"] and retreat["free_mib"] <= retreat["needed_mib"], retreat
    assert "close other programs" in retreat["why"] and "restart" not in retreat["why"], retreat
    world = World()
    world.ram_room = memory.host_bytes({}, counted[1536]) + memory.STAGE_LOAD_RAM_MIB * memory.MIB - 1
    world.ram_own = True                # the process's own share held it back: other programs are not to blame
    world.run([request("R", refine_stages=(1536,))], direct3d=True, paired=False)
    retreat = world.puts["R"]["notes"]["direct3d"]["retreat"]
    assert world.states() == {"R": "done"} and retreat["by"] == "ram", (world.results, retreat)
    assert "restart Spellcast3D" in retreat["why"] and "close other programs" not in retreat["why"], retreat
    world = World()
    world.fail_step[("d3d_s1536", "R", 1)] = [oom()]
    world.run([request("R")], direct3d=True, paired=False)
    retreat = world.puts["R"]["notes"]["direct3d"]["retreat"]
    assert retreat["by"] == "card" and "ran out of video memory" in retreat["why"] and "needed_mib" not in retreat


@test
def ram_that_looks_short_is_looked_at_again_after_the_freed_heap_goes_back() -> None:
    """A stage whose page-locked RAM looks short gives the heap this process freed back to the system
    (store.release_freed_ram) and looks again before it gives way: where that makes the room, the 1536 stage runs; a
    stage that fits never asks for it; one still short after it gives way as before."""
    from pixal3d.staged import direct3d_memory as memory, settle

    if REAL_LOADER:
        return
    counted: dict[int, int] = {}
    world = World()
    world.ram_room = 0
    world.taps["d3d_tokens"] = [lambda stage, count: counted.setdefault(stage, count)]
    world.run([request("R")], direct3d=True, paired=False)
    short = memory.host_bytes({}, counted[1536]) + memory.STAGE_LOAD_RAM_MIB * memory.MIB - 1
    kept = settle.release_freed_ram
    try:
        for room, freed, stages, released in ((1 << 40, 1 << 30, [1536], 0), (short, 1 << 30, [1536], 1),
                                              (short, 0, [1024], 1)):
            world, calls = World(), []
            world.ram_room = room

            def release(world: Any = world, freed: int = freed) -> int:
                calls.append(world.ram_room)
                world.ram_room += freed
                return freed

            settle.release_freed_ram = release
            world.run([request("R", refine_stages=(1536,))], direct3d=True, paired=False)
            noted = world.puts["R"]["notes"]["direct3d"]
            assert world.states() == {"R": "done"} and noted["stages"] == stages, (room, freed, noted)
            assert len(calls) == released if freed else len(calls) >= released, (room, freed, calls)
    finally:
        settle.release_freed_ram = kept


@test
def a_plan_leaves_the_ram_its_load_will_still_take() -> None:
    """A stage planned before its network is loaded leaves aside what the load will take and keep
    (direct3d_memory.load_ram): the store's slots still to make - due until its first want(), and not where a closed
    store left its own to borrow - and what the load takes from the heap: the smaller figure in a process whose heap
    holds freed memory, the larger in one that has not loaded yet (its slots are due) and at the second look, once the
    freed heap has gone back to the system."""
    import tempfile

    import torch
    from pixal3d.staged import direct3d_memory as memory
    from pixal3d.staged import settle, store

    with tempfile.TemporaryDirectory() as folder:
        slots = 2 * 32 * store.MIB
        made = store.PropStore(Path(folder), "cpu", ram_mib=64, slots=2, slot_mib=32)
        made.begin({})
        made.open_prop("a")
        made.put_device("a", "big", {"x": torch.zeros(8)})
        assert made.slots_due() == slots, made.slots_due()
        made.want("a", "big")
        assert made.slots_due() == 0, made.slots_due()
        made.close()
        again = store.PropStore(Path(folder), "cpu", ram_mib=64, slots=2, slot_mib=32)
        assert again.slots_due() == 0, again.slots_due()         # the closed store's slots wait to be borrowed
        again.close()
    if REAL_LOADER:
        return
    counted: dict[int, int] = {}
    world = World()
    world.ram_room = 0
    world.taps["d3d_tokens"] = [lambda stage, count: counted.setdefault(stage, count)]
    world.run([request("R")], direct3d=True, paired=False)
    needed = memory.host_bytes({}, counted[1536])
    warm, bare = memory.STAGE_LOAD_RAM_MIB * memory.MIB, memory.BARE_HEAP_LOAD_RAM_MIB * memory.MIB
    slots = 256 * memory.MIB
    assert warm < bare, (warm, bare)
    kept = settle.release_freed_ram
    try:
        # (the store's slots due, the room at the plan, the freed heap the second look gets back, the stage made)
        for due, room, freed, stages in ((0, needed + warm, 0, [1536]),                 # a process that has loaded
                                         (0, needed + warm - 1, 0, [1024]),
                                         (slots, needed + slots + bare, 0, [1536]),     # a process's first load
                                         (slots, needed + slots + bare - 1, 0, [1024]),
                                         (0, needed + warm - 1, bare - warm + 1, [1536]),       # the second look
                                         (0, needed + warm - 1, bare - warm, [1024])):
            world = World()
            world.ram_room, world.slots_due = room, due

            def release(world: Any = world, freed: int = freed) -> int:
                world.ram_room += freed
                return freed

            settle.release_freed_ram = release
            world.run([request("R", refine_stages=(1536,))], direct3d=True, paired=False)
            noted = world.puts["R"]["notes"]["direct3d"]
            assert world.states() == {"R": "done"} and noted["stages"] == stages, (due, room, freed, noted)
    finally:
        settle.release_freed_ram = kept


@test
def the_share_of_the_ram_counts_what_is_the_process_s_own() -> None:
    """PropStore.pinned_limit holds the process to its share of the PC's RAM by store.own_ram: memory taken from the
    heap, or as an anonymous map (what a page-locked loan is), counts in full; the pages of a file the process has
    mapped and read through - its libraries' code, a model's file - do not, resident as they are."""
    import mmap
    import tempfile
    import zlib

    import numpy as np
    from pixal3d.staged import store

    size, slack = 96 * store.MIB, 24 * store.MIB
    before = store.own_ram()
    heap = np.ones(size, dtype=np.uint8)
    assert abs(store.own_ram() - before - size) <= slack, (store.own_ram() - before, "heap")
    before = store.own_ram()
    loan = mmap.mmap(-1, size)
    np.frombuffer(loan, dtype=np.uint8)[:] = 1
    assert abs(store.own_ram() - before - size) <= slack, (store.own_ram() - before, "an anonymous map")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.bin"
        path.write_bytes(bytes(size))
        before = store.own_ram()
        with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            zlib.crc32(mapped)
            assert abs(store.own_ram() - before) <= slack, (store.own_ram() - before, "a mapped file")
        kept = store.own_ram
        try:
            made = store.PropStore(Path(folder), "cpu", ram_mib=64, slots=0)
            for available, own, limit in ((12, 3, (5 * store.GIB, True)),       # half of 16 GiB less the process's own
                                          (4, 3, (4 * store.GIB - store.RAM_FLOOR, False)),     # the PC's RAM binds
                                          (12, 9, (0, True))):
                store.read_ram_with(lambda available=available: (16 * store.GIB, available * store.GIB))
                store.own_ram = lambda own=own: own * store.GIB
                assert made.pinned_limit() == limit, (available, own, made.pinned_limit())
            made.close()
        finally:
            store.own_ram = kept
            store.read_ram_with(None)
    del heap, loan


FREED_TENSORS_CHILD = r"""
import sys
import threading
import time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pixal3d_server
pixal3d_server.configure_env(Path(sys.argv[2]), True, "flash_attn")
import psutil
import torch
MIB = 1 << 20
own = lambda: psutil.Process().memory_full_info().uss
before = own()
for size in (96, 200, 96):
    block = torch.empty(size * MIB, dtype=torch.uint8).fill_(1)
    del block
print("left", (own() - before) // MIB)
before = own()
made = []
worker = threading.Thread(target=lambda: made.extend(torch.empty(96 * MIB, dtype=torch.uint8).fill_(1) for _ in "ab"))
worker.start()
worker.join()
time.sleep(0.5)                 # the thread has ended for the system as well
made.clear()
print("left", (own() - before) // MIB)
"""


@test
def the_ram_of_a_freed_tensor_is_the_system_s_again_as_the_launcher_sets_the_process_up() -> None:
    """The 3D program's settings for PyTorch's allocator of CPU memory (pixal3d_server.configure_env), in a process
    of its own as the 3D program is one: the RAM of CPU tensors of 64 MiB and more - the store's resting copies, a
    network's weights on their way to the card, a surface's grids - is the system's again once they are freed, the
    first ones of the process's life as well, and those a thread made that has ended since (the dual grid's).
    Without the settings Windows keeps each of them, whole, for as long as the process lives, where it counts against
    the page-locked RAM of every later stage."""
    import subprocess

    plain = {name: value for name, value in os.environ.items() if not name.startswith("MIMALLOC_")}
    done = subprocess.run([sys.executable, "-B", "-c", FREED_TENSORS_CHILD, str(common.LIVE_LAUNCHERS), os.getcwd()],
                          capture_output=True, text=True, timeout=300, env={**plain, "CUDA_VISIBLE_DEVICES": "-1"})
    left = [int(line.split()[1]) for line in done.stdout.splitlines() if line.startswith("left ")]
    assert done.returncode == 0 and len(left) == 2, done.stdout[-2000:] + done.stderr[-2000:]
    assert left[0] <= 32, f"{left[0]} MiB of 392 MiB made and freed by one thread stayed in the process"
    assert left[1] <= 32, f"{left[1]} MiB of 192 MiB made by a thread that ended, freed by another, stayed"


@test
def the_grid_made_ahead_is_made_by_a_thread_that_ends_with_it() -> None:
    """refine._grid_ahead: each prop's dual grid is made on a thread of its own that has ended once the grid is
    there, and `_grid` hands that grid to encode. A thread that waited for the next grid would keep this one's RAM
    on Windows after encode, on the engine's thread, has let go of it."""
    import torch
    from pixal3d.staged import refine

    mesh = {"vertices": torch.rand(300, 3) - 0.5, "faces": torch.arange(300, dtype=torch.int32).view(-1, 3)}
    store = types.SimpleNamespace(get_large=lambda prop, name: mesh)
    makers: list[threading.Thread] = []
    real = refine.dual_grid

    def dual_grid(vertices: Any, faces: Any, resolution: int) -> tuple:
        makers.append(threading.current_thread())
        return real(vertices, faces, resolution)

    refine.dual_grid = dual_grid
    try:
        props = [types.SimpleNamespace(id=name) for name in ("R", "R2")]
        for prop in props:
            refine._grid_ahead(store, prop, 64)
        grids = [refine._grid(store, prop, mesh, 64) for prop in props]
    finally:
        refine.dual_grid = real
    for maker in makers:
        maker.join(10.0)
    assert len(makers) == 2 and makers[0] is not makers[1] and threading.current_thread() not in makers, makers
    assert not any(maker.is_alive() for maker in makers), "a grid's thread lives on"
    expected = real(mesh["vertices"], mesh["faces"], 64)
    assert not store.mesh_grids and all(torch.equal(a, b) for grid in grids for a, b in zip(grid, expected))


@test
def named_stages_run_in_turn_each_on_the_mesh_of_the_one_before() -> None:
    """PropRequest.refine_stages: the stages asked for run in rising order, the first on the given shape, each later
    one on the mesh before it voxelized again, the random generator handed on between them per prop. Rising grids
    only."""
    from pixal3d.staged import direct3d

    for stages in ((512, 1024, 1536), (1024, 1536), (512,)):
        world = World()
        sampled: list[tuple] = []
        world.taps["d3d_sample"] = [lambda stage, tokens, rows, **_: sampled.append(stage)]
        world.run([request("R", refine_stages=stages), request("R2", refine_stages=stages, seed=7), request("A")],
                  direct3d=True)
        assert world.states() == {"R": "done", "R2": "done", "A": "done"}, world.results
        assert [part for part in d3d_own(world, "R") if part.startswith("d3d_s")] == \
            [direct3d.STAGE_PARTS[direct3d.STAGES.index(stage)] for stage in stages]
        assert sampled == [stage for stage in stages for _ in "RR"], sampled
        different = differing(d3d_signature(world, "R"), d3d_alone("R", refine_stages=stages))
        assert not different, (stages, different)
        assert world.puts["R"]["notes"]["direct3d"]["asked"] == list(stages)
    assert differing(d3d_alone("R", refine_stages=(1024, 1536)), d3d_alone("R", refine_stages=(1536,)))
    world = World()
    world.run([request("R", refine_stages=(1536, 512))], direct3d=True)
    assert world.results["R"]["state"] == "failed" and world.results["R"]["error"]["kind"] == "input", world.results


@test
def a_stage_not_on_disk_fails_the_prop_that_asks_for_it_as_a_missing_file() -> None:
    """The 512 stage is a download of its own (Bold's): where its files are not there, direct3d.register leaves it out
    and registers no network for it; a prop that asks for it is refused before any of its parts (kind
    "missing_file"), nothing reads its network ahead, and the props that do not ask for it are made."""
    world = World()
    world.d3d_on_disk = (1024, 1536)
    world.run([request("R", refine_stages=(512, 1024)), request("R2", refine_stages=(1536,)), request("A")],
              direct3d=True)
    assert world.results["R"]["state"] == "failed" and world.results["R"]["error"]["kind"] == "missing_file", \
        world.results
    assert "512 stage is not on this PC" in world.results["R"]["error"]["detail"], world.results
    assert world.states()["R2"] == "done" and world.states()["A"] == "done", world.results
    assert not [part for part, prop in world.starts() if prop == "R"]


@test
def a_cascade_hands_its_mesh_back_in_the_given_shapes_frame() -> None:
    """Each stage fits the mesh it is given into its own grid; the chain of the fits (centre and factor of every stage)
    takes the last stage's surface back to the given shape's frame: a small shape off the cube's centre comes back
    where it was and as large, through one stage or three."""
    import numpy as np
    import torch

    rng = np.random.default_rng(3)
    points = (rng.uniform(-0.05, 0.05, size=(60, 3)) + (0.2, -0.1, 0.15)).astype(np.float32)
    faces = np.arange(60, dtype=np.int32).reshape(-1, 3)
    middle, extent = points.mean(0), float(np.ptp(points, axis=0).max())
    payload = {**REQUESTS["R"]["payload"], "mesh": (points, faces)}
    for stages in ((1536,), (512, 1024, 1536), (1024, 1536)):
        world = World()
        world.run([request("R", refine_stages=stages, payload=payload)], direct3d=True)
        assert world.states() == {"R": "done"}, world.results
        made = world.finished["R"][0].vertices
        low, high = made.min(0).values, made.max(0).values
        assert float(((low + high) / 2 - torch.from_numpy(middle)).abs().max()) < 0.2 * extent, (stages, low, high)
        assert 0.7 < float((high - low).max()) / extent < 1.4, (stages, low, high)


@test
def a_1536_stage_that_runs_out_of_memory_gives_way_to_the_1024_stage() -> None:
    """The 1536 stage's tight rung gives it up: alone, the 1024 stage alone follows on the given shape (d3d_r1024,
    the same prop as one asked for at 1024 alone); after a 1024 stage, the prop keeps that stage's mesh. The prop's
    notes say so. Another stage's tight rung runs it again in smaller row blocks."""
    from pixal3d.staged import direct3d

    for stages in ((1536,), (1024, 1536)):
        world = World()
        world.fail_step[("d3d_s1536", "R", 1)] = [oom()]
        world.run([request("R", refine_stages=stages), request("A")], direct3d=True, paired=False)
        assert world.states() == {"R": "done", "A": "done"}, world.results
        own = d3d_own(world, "R")
        assert own.count("d3d_s1536") == 1 and ("d3d_r1024" in own) == (stages == (1536,)), own
        noted = world.puts["R"]["notes"]["direct3d"]
        assert noted["retreat"] == {"from": 1536, "to": 1024, "by": "card",
                                    "why": direct3d.gave_way_words(1536, None)} and noted["stages"] == [1024], noted
        different = differing(d3d_signature(world, "R"), d3d_alone("R", refine_stages=(1024,)))
        assert not different, (stages, different)
        expect_alone(world, "A")
    rows_seen: list = []
    world = World()
    world.taps["d3d_sample"] = [lambda stage, tokens, rows, **_: rows_seen.append((stage, rows))]
    world.fail_step[("d3d_s1024", "R", 1)] = [oom()]
    world.run([request("R", refine_stages=(1024,))], direct3d=True, paired=False)
    assert world.states() == {"R": "done"}, world.results
    from pixal3d.staged import direct3d
    assert rows_seen == [(1024, direct3d.LEAN_ROWS), (1024, direct3d.TIGHT_LEAN_ROWS)], rows_seen


PLANS = ((512,), (1024,), (1536,), (512, 1024), (512, 1536), (1024, 1536), (512, 1024, 1536))
GIVE_WAYS = ("plan card", "plan ram", "start card", "start ram", "sampling oom", "surface lost")


def d3d_give_way(stages: tuple, stage: int, way: str) -> Any:
    """A world that made prop R asking for `stages`, its stage `stage` short in the way `way` (GIVE_WAYS): foreseen
    short of video memory or RAM at the plan (d3d_cond) or at the stage's start, out of memory at a step of its
    sampling, or its surface lost in every try."""
    from pixal3d.staged import direct3d, direct3d_memory as memory

    part = direct3d.STAGE_PARTS[direct3d.STAGES.index(stage)]
    world = World()
    tokenized: list = [None]
    world.taps["d3d_tokens"] = [lambda stage, count: tokenized.__setitem__(0, stage)]
    where, what = way.split()

    def short() -> bool:
        if where == "plan":
            return world.now[0] == "d3d_cond" and tokenized[0] == stage
        return where == "start" and world.now[0] == part

    kept = memory.sample_mib, memory.host_bytes
    memory.sample_mib = lambda tokens, use, largest=0: (world.limit + 1 if what == "card" and short()
                                                         else kept[0](tokens, use, largest))
    memory.host_bytes = lambda config, count: (world.ram_room + 1 if what == "ram" and short()
                                               else kept[1](config, count))
    if way == "sampling oom":
        world.fail_step[(part, "R", 2)] = [oom()]
    if way == "surface lost":
        world.surface_ooms = {stage: len(direct3d.SURFACE_TRIES)}
    world.ram_room = 1 << 30
    sampled: list = []
    world.taps["d3d_sample"] = [lambda stage, tokens, rows, **_: sampled.append((stage, rows))]
    world.sampled = sampled
    try:
        world.run([request("R", refine_stages=stages)], direct3d=True, paired=False)
    finally:
        memory.sample_mib, memory.host_bytes = kept
    return world


@test
def every_way_a_plan_gives_way_ends_with_the_best_mesh_it_has_and_says_why() -> None:
    """Every plan of one, two or three stages, each of its stages short in each way (d3d_give_way): a later stage
    hands over the mesh of the stage before it and no later stage runs; a 1536 stage alone gives way to the 1024 stage
    alone (at the plan: planned so; later: d3d_r1024); in both the notes say from, to and why in gave_way_words' words
    (the need and the room where foreseen, the surface where it was lost), and the mesh is the one the stages it kept
    make when asked for alone. Any other first stage has nowhere to go: foreseen short, the prop fails as too large
    with nothing sampled; out of memory, it is made again in smaller row blocks - the same mesh."""
    from pixal3d.staged import direct3d

    if REAL_LOADER:
        return
    for stages in PLANS:
        for stage in stages:
            way_back = direct3d.way_back(stages, stage)
            for way in GIVE_WAYS:
                if way.startswith("plan") and stage != stages[0]:
                    continue                # the plan foresees the first stage alone
                case = (stages, stage, way)
                world = d3d_give_way(stages, stage, way)
                where, what = way.split()
                if way_back is None and where in ("plan", "start"):
                    assert world.states() == {"R": "failed"}, (case, world.results)
                    error = world.results["R"]["error"]
                    assert error["kind"] == "oom" and "too large to refine" in error["detail"], (case, error)
                    assert f"tokens at {stage}" in error["detail"] and ("of RAM" in error["detail"]) == (what == "ram")
                    assert not [s for s, _ in world.sampled if s >= stage], (case, world.sampled)
                    continue
                assert world.states() == {"R": "done"}, (case, world.results)
                noted = world.puts["R"]["notes"]["direct3d"]
                if way_back is None:        # out of memory once: made again in smaller row blocks
                    rows = [rows for s, rows in world.sampled if s == stage]
                    assert rows[-1] == direct3d.TIGHT_LEAN_ROWS and "retreat" not in noted, (case, rows, noted)
                    assert not differing(d3d_signature(world, "R"), d3d_alone("R", refine_stages=stages)), case
                    continue
                kept = stages[:stages.index(stage)] or (direct3d.FALLBACK,)
                retreat = noted["retreat"]
                assert retreat["from"] == stage and retreat["to"] == kept[-1], (case, retreat)
                assert noted["stages"] == list(kept), (case, noted)
                foreseen = what in ("card", "ram")
                assert retreat["by"] == ("ram" if what == "ram" else "card"), (case, retreat)
                assert ("needed_mib" in retreat) == foreseen, (case, retreat)
                if foreseen:
                    named = "of RAM and" if what == "ram" else "of video memory and"
                    assert retreat["why"].startswith(f"Direct3D-V3's {stage} level needed "), (case, retreat)
                    assert named in retreat["why"], (case, retreat)
                else:
                    assert retreat["why"] == direct3d.gave_way_words(stage, None, surface=what == "lost"), case
                assert not [s for s, _ in world.sampled if s > stage], (case, world.sampled)
                own = d3d_own(world, "R")
                assert ("d3d_r1024" in own) == (way_back == "fallback" and where != "plan"), (case, own)
                assert not differing(d3d_signature(world, "R"), d3d_alone("R", refine_stages=kept)), case


@test
def the_fallback_that_does_not_fit_either_fails_the_prop_as_too_large() -> None:
    """A 1536 stage alone gave way and the 1024 stage alone, foreseen at the plan or at its own start, does not fit
    this PC either: the prop fails as a shape too large, with words that name the 1024 stage."""
    from pixal3d.staged import direct3d_memory as memory

    if REAL_LOADER:
        return
    kept = memory.sample_mib
    try:
        for short_from in ("d3d_cond", "d3d_r1024"):
            world = World()
            if short_from == "d3d_r1024":
                world.fail_step[("d3d_s1536", "R", 1)] = [oom()]
            memory.sample_mib = lambda tokens, use, largest=0: world.limit + 1 if world.now[0] == short_from else 1
            world.run([request("R")], direct3d=True, paired=False)
            assert world.states() == {"R": "failed"}, (short_from, world.results)
            error = world.results["R"]["error"]
            assert error["kind"] == "oom" and "tokens at 1024" in error["detail"], (short_from, error)
    finally:
        memory.sample_mib = kept


@test
def the_unconditional_forward_is_skipped_where_it_only_rounds_off_the_exact_path_alone() -> None:
    """direct3d.sample keeps every unconditional forward on the exact path (both int8 halves off: the checkpoint's
    own arithmetic, bit for bit) and skips the three outside the guidance interval wherever an int8 half runs."""
    from pixal3d.staged import direct3d_cards as cards

    kept = cards.kernels
    try:
        for linears, attention in ((False, False), (True, True), (True, False), (False, True)):
            cards.kernels = lambda device: cards.Kernels(linears, attention, "ampere")
            world = World()
            seen: list = []
            world.taps["d3d_exact"] = [lambda exact: seen.append(exact)]
            world.run([request("R", refine_stages=(512, 1536))], direct3d=True, paired=False)
            assert world.states() == {"R": "done"}, world.results
            assert seen == [not (linears or attention)] * 2, (linears, attention, seen)
    finally:
        cards.kernels = kept


@test
def a_shape_refined_by_a_picture_of_its_back_goes_through_direct3d_turned_half_round() -> None:
    """PropRequest.refine_from_back for Direct3D-V3, as for Hi3D: the stages get the given mesh turned half round
    about Y, and the mesh they make is turned back."""
    import numpy as np
    import torch

    turn = np.array([-1.0, 1.0, -1.0], dtype=np.float32)
    points = np.random.default_rng(5).uniform((0.1, -0.4, 0.05), (0.4, 0.4, 0.3), size=(36, 3)).astype(np.float32)
    faces = np.arange(36, dtype=np.int32).reshape(-1, 3)
    made = {}
    for name, given, back in (("back", points, True), ("handed over turned", points * turn, False),
                              ("front", points, False)):
        world = World()
        payload = {**REQUESTS["R"]["payload"], "mesh": (given, faces)}
        world.run([request("R", refine_from_back=back, payload=payload)], direct3d=True)
        assert world.states() == {"R": "done"}, world.results
        made[name] = world.finished["R"][0].vertices
    assert torch.allclose(made["back"], made["handed over turned"] * torch.from_numpy(turn), atol=1e-6)
    given_middle = torch.from_numpy(points.mean(0))
    assert float((made["back"].mean(0) - given_middle).abs().max()) < 0.05
    assert not torch.equal(made["back"], made["front"]), "read from its back, it is another refinement"


@test
def direct3d_props_without_texture_end_with_their_mesh_and_textured_ones_resume_at_finish() -> None:
    class Died(SystemExit):
        pass

    world = World()
    world.run([request("R", textured=False)], direct3d=True)
    assert world.states() == {"R": "done"}, world.results
    assert d3d_own(world, "R") == ["cutout", "d3d_cond", "d3d_s1536", "finish"]
    assert not {"moge", "dino"} & {name for _, name, *_ in world.entries("load")}, "the camera and DINOv3: the texture's"
    mesh, _ = world.finished["R"]
    assert mesh.attrs is None and mesh.closed

    def die(prop: str, mesh: Any) -> None:
        if prop == "R":
            raise Died()

    world = World()
    world.taps["finish"] = [die]
    try:
        world.run([request("R", request_hash="r")], direct3d=True, paired=False)
    except Died:
        pass
    else:
        raise AssertionError("the simulated process death was swallowed")
    world.taps.clear()
    world.log.clear()
    world.finished.clear()
    world.run([request("R", request_hash="r")], resume=True, direct3d=True, paired=False)
    assert world.states() == {"R": "done"}, world.results
    assert d3d_own(world, "R") == ["finish"]
    want = {name: value for name, value in d3d_alone("R").items() if name.startswith("mesh/")}
    got = {f"mesh/{name}": getattr(world.finished["R"][0], name) for name in ("vertices", "faces", "coords", "attrs")}
    assert not differing(got, want), differing(got, want)


@test
def without_direct3d_files_only_direct3d_props_fail() -> None:
    world = World()
    world.run(requests("RA"), hi3d=True)
    assert world.states() == {"R": "failed", "A": "done"}, world.results
    assert world.results["R"]["error"]["kind"] == "missing_file"
    assert not [part for part, prop in world.starts() if prop == "R"]


@test
def a_direct3d_prop_frees_its_items_as_their_last_reader_ends() -> None:
    world = World()
    world.run([request("R", refine_stages=(1024, 1536))], direct3d=True, paired=False)
    discarded = [entry[3] for entry in world.entries("store", "discard") if entry[2] == "R"]
    for key in ("cutout", "d3d_cond", "d3d_coords", "d3d_mesh1024", "d3d_rng", "given_mesh", "rng_ss", "dino1024",
                "cond_tex", "rng_hr", "refined_mesh", "mesh_subs"):
        assert key in discarded, (key, discarded)
    assert "dino512" not in [entry[3] for entry in world.entries("store", "put_device") if entry[2] == "R"]


@test
def random_numbers_belong_to_the_prop() -> None:
    import torch

    # a second attempt after the draw of lr, hr, tex and ss draws the same noise
    for part, stage in (("ss", "ss"), ("lr", "shape"), ("hr", "shape"), ("tex", "tex")):
        world = World()
        world.fail_step[(part, "A", 9)] = [oom()]
        world.fail_step[(part, "C", 2)] = [oom(), oom()]
        world.run(requests("ACE"), spill=True)
        assert world.states() == dict.fromkeys("ACE", "done"), (part, world.results)
        expect_alone(world, "ACE")
        assert world.results["C"]["result"]["slow"] == [part]

    # the stored states are the reference's: seed, then the draws in order, each with the reference's shape
    world = World()
    world.run(requests("AC"))
    for prop in "AC":
        stored = world.puts[prop]
        n0, n = stored["coords_ss"]["coords"].shape[0], stored["coords_hr"]["coords"].shape[0]
        torch.manual_seed(request(prop).seed)
        torch.randn(1, 8, 16, 16, 16)
        assert torch.equal(torch.get_rng_state(), stored["rng_ss"]["state"]), prop
        torch.randn(n0, 32)
        assert torch.equal(torch.get_rng_state(), stored["rng_lr"]["state"]), prop
        torch.randn(n, 32)
        assert torch.equal(torch.get_rng_state(), stored["rng_hr"]["state"]), prop
        assert stored["rng_ss"]["state"].dtype == torch.uint8 and stored["rng_ss"]["state"].shape == (5056,)

    # somebody else drawing from the generator between the parts changes nothing ...
    world = World()
    for name in ("prepare", "camera", "bundle", "encode", "cond_tokens", "upsample", "decode_shape", "finish"):
        world.taps[name] = [lambda **info: torch.randn(3)]
    world.run(requests("ACE"))
    expect_alone(world, "ACE")

    # ... and with check_rng a part that must not draw and does, fails its prop
    world = World()
    world.taps["cond_tokens"] = [lambda spec, **info: torch.randn(3) if world.now == ("cond_hr", "E") else None]
    world.run(requests("ACE"), check_rng=True)
    assert world.states() == {"A": "done", "C": "done", "E": "failed"}, world.results
    assert "random generator" in world.results["E"]["error"]["detail"]
    expect_alone(world, "AC")
    world = World()
    world.run(requests("ACE"), check_rng=True)
    assert world.states() == dict.fromkeys("ACE", "done")


@test
def the_guard_on_sample_sparse_structure_applies_and_each_prop_keeps_its_notes() -> None:
    import torch

    world = World()
    world.redraws = {"A": 2, "C": 1}
    world.run(requests("ACE"))
    assert world.states() == dict.fromkeys("ACE", "done")
    draws = {prop: [entry[4]["steps"] for entry in world.entries("sample", "ss") if entry[3] == ("ss", prop)]
             for prop in "ACE"}
    assert draws == {"A": [12, 12, 25], "C": [12, 12], "E": [12]}, draws
    third = [entry[4] for entry in world.entries("sample", "ss") if entry[3] == ("ss", "A")][2]
    assert third["guidance_strength"] == 5.0 and third["guidance_rescale"] == 0.7 and third["rescale_t"] == 5.0
    assert {prop: world.finished[prop][1]["ss_retries"] for prop in "ACE"} == {"A": 2, "C": 1, "E": 0}
    assert {prop: world.results[prop]["result"]["ss_retries"] for prop in "ACE"} == {"A": 2, "C": 1, "E": 0}
    # the state stored after `ss` is the one after ALL draws
    torch.manual_seed(request("A").seed)
    for _ in range(3):
        torch.randn(1, 8, 16, 16, 16)
    assert torch.equal(torch.get_rng_state(), world.puts["A"]["rng_ss"]["state"])
    expect_alone(world, "E")
    assert differing(world.signature("A"), alone("A")), "two rejected draws must change the prop"

    # outside part `ss` the attribute cannot be called
    engine = World().build(guard=False)
    try:
        engine.sample_sparse_structure({}, 32)
    except RuntimeError:
        pass
    else:
        raise AssertionError("sample_sparse_structure ran outside a batch")


@test
def events_tell_the_whole_story() -> None:
    PARTS = pixal3d_parts()

    world = World()
    world.fail_step[("lr", "B", 4)] = [RuntimeError("boom")]
    world.run(requests("ABC"), wave_size=2, paired=False)       # waves: C A | B
    open_part, open_prop, steps = None, None, 0
    seen: dict[str, list[str]] = {}
    for kind, part, prop, step, total, detail in world.events():
        if kind == "part_start":
            assert open_part is None and open_prop is None
            open_part = part
        elif kind == "part_end":
            assert open_part == part and open_prop is None
            open_part = None
        elif kind == "prop_start":
            assert open_part == part and open_prop is None and 1 <= detail["position"] <= detail["of"]
            open_prop, steps = prop, 0
            seen.setdefault(prop, []).append(part)
        elif kind == "step":
            assert (part, prop) == (open_part, open_prop) and step == steps + 1 and step <= total, (part, step)
            assert total == (3 if part == "finish" else 12)
            steps = step
        elif kind in ("prop_rest", "prop_done", "prop_failed"):
            assert (part, prop) == (open_part, open_prop)
            assert (kind == "prop_done") == (part == "finish" and kind != "prop_failed")
            if part in ("ss", "lr", "hr", "tex") and kind == "prop_rest":
                assert steps == 12
            if kind == "prop_done":
                assert steps == 3 and detail["result"] is world.results[prop]["result"]
                assert set(detail["result"]) >= {"slow", "seconds", "resolution", "resumed", "mode", "views",
                                                 "warning", "ss_retries"}
                assert detail["seconds"] == detail["result"]["seconds"] > 0
            open_prop = None
        elif kind in ("net_load", "net_ready", "net_drop"):
            assert detail["name"] and part == (open_part or part)
        else:
            raise AssertionError(f"an event of an unknown kind: {kind}")
    assert open_part is None and open_prop is None
    assert seen["A"] == list(PARTS) and seen["C"] == [part for part in PARTS if part != "camera"]
    assert seen["B"] == list(PARTS[:PARTS.index("lr") + 1])
    loads = [(part, detail["name"]) for kind, part, _, _, _, detail in world.events("net_ready")]
    assert ("ss", "ss_flow.mv") in loads and ("finish", "tex_dec") in loads and ("cutout", "rembg") in loads


@test
def the_store_holds_only_what_a_later_part_reads() -> None:
    world = World()
    held: dict[tuple, list[str]] = {}
    world.taps["finish"] = [lambda prop, mesh: held.__setitem__(("finish", prop), sorted(world.store.props[prop]))]
    world.taps["cond_tokens"] = [lambda spec, **info: held.setdefault(world.now, sorted(
        world.store.props[world.now[1]]))]
    world.run(requests("AC", request_hash="h"))
    assert held[("finish", "A")] == held[("finish", "C")] == ["coords_hr", "notes", "request", "shape_slat",
                                                              "tex_slat"], held
    assert held[("cond_lr", "A")] == ["coords_ss", "dino1024", "dino512", "image_0", "notes", "prep", "request",
                                      "rng_ss"], held[("cond_lr", "A")]
    assert held[("cond_hr", "C")] == ["bundle", "coords_hr", "dino1024", "image_0", "image_1", "image_2", "image_3",
                                      "notes", "prep", "request", "rng_lr"], held[("cond_hr", "C")]
    assert ("cond_hr", "bundle") in [(entry[-1][0], entry[3]) for entry in world.entries("store", "discard", "C")]
    thrown = [(entry[-1][0], entry[3]) for entry in world.entries("store", "discard", "A")]
    assert thrown == [("ss", "cond_ss"), ("cond_lr", "dino512"), ("lr", "cond_lr"), ("lr", "rng_ss"),
                      ("upsample", "coords_ss"), ("upsample", "lr_slat"), ("cond_hr", "dino1024"),
                      ("cond_hr", "prep"), ("cond_hr", "image_0"), ("hr", "cond_hr"), ("hr", "rng_lr"),
                      ("tex", "cond_tex"), ("tex", "rng_hr")], thrown
    assert world.puts["A"]["request"] == {"id": "A", "seed": 11, "resolution": 1024, "multi": False,
                                          "sampler_params": {"ss": {}, "shape": {}, "tex": {}},
                                          "max_num_tokens": 49152, "request_hash": "h"}
    # every conditioning is stored as the denoisers cast it; latents, coords and features keep their form
    import torch

    for prop in "AC":
        stored = world.puts[prop]
        for key in ("cond_ss", "cond_lr", "cond_hr", "cond_tex"):
            assert {value.dtype for value in stored[key].values()} == {torch.bfloat16}, (prop, key)
            assert sorted(stored[key]) == ["global", "proj"]
        tokens, low = stored["coords_hr"]["coords"].shape[0], stored["coords_ss"]["coords"].shape[0]
        assert stored["cond_lr"]["proj"].shape[0] == low and stored["cond_hr"]["proj"].shape[0] == tokens
        assert stored["cond_tex"]["proj"].shape[0] == tokens and stored["cond_ss"]["proj"].shape[:2] == (1, 4096)
        for key in ("coords_ss", "coords_hr"):
            coords = stored[key]["coords"]
            assert coords.dtype == torch.int32 and coords.shape[1] == 4 and coords.is_contiguous()
            assert coords.device.type == "cpu"
        assert stored["coords_hr"]["res"].dtype == torch.int32 and stored["coords_hr"]["res"].shape == (1,)
        for key, rows in (("lr_slat", low), ("shape_slat", tokens), ("tex_slat", tokens)):
            assert stored[key]["feats"].dtype == torch.float32 and stored[key]["feats"].shape == (rows, 32)
        assert stored["dino512"]["z"].dtype == stored["dino1024"]["z"].dtype == torch.float32
        assert stored["dino512"]["z"].shape[0] == stored["dino1024"]["z"].shape[0] == (4 if prop == "C" else 1)
        mesh = world.finished[prop][0]
        assert {mesh.vertices.device.type, mesh.faces.device.type, mesh.coords.device.type,
                mesh.attrs.device.type} == {"cpu"}
        assert mesh.faces.dtype == torch.int32 and mesh.coords.dtype == torch.int32 and mesh.coords.shape[1] == 3
        assert mesh.attrs.shape[1] == 6 and mesh.attr_layout["alpha"] == slice(5, 6) and mesh.resolution == 1024
    assert sorted(world.puts["A"]["prep"]["camera"]) == ["camera_angle_x", "distance", "mesh_scale"]
    assert world.puts["C"]["prep"] == {"meta": {"azimuths": [0, 90, 180, 270]}, "camera": None}
    # DINOv3 runs once per input size and prop; a multi-view prop's bundle is built once, by `features`, and kept
    # in the store until `cond_hr` has read it
    world = World()
    calls: list[tuple] = []
    world.taps["encode"] = [lambda size, views: calls.append((world.now, size, views))]
    world.taps["bundle"] = [lambda prop: calls.append((world.now, "bundle"))]
    world.run(requests("AC"))
    assert calls == [(("features", "C"), "bundle"), (("features", "C"), 512, 4), (("features", "C"), 1024, 4),
                     (("features", "A"), 512, 1), (("features", "A"), 1024, 1)], calls
    kept = [(entry[-1][0], entry[3]) for entry in world.entries("store", "put_small", "C") if entry[3] == "bundle"]
    assert kept == [("features", "bundle")], kept
    expect_alone(world, "AC")
    # where the RAM has no room for it beside the floor, each part builds it again: the same tensors
    from pixal3d.staged import parts

    available = parts.ram_available_mib
    parts.ram_available_mib = lambda: parts.BUNDLE_RAM_MIB
    try:
        world = World()
        calls.clear()
        world.taps["bundle"] = [lambda prop: calls.append((world.now, "bundle"))]
        world.run(requests("AC"))
        assert calls == [(("features", "C"), "bundle"), (("cond_lr", "C"), "bundle"), (("cond_hr", "C"), "bundle")]
        assert not world.entries("store", "put_small", "C", "bundle") and not [
            entry for entry in world.entries("store", "discard", "C") if entry[3] == "bundle"]
        expect_alone(world, "AC")
    finally:
        parts.ram_available_mib = available


@test
def the_next_props_inputs_are_asked_for_ahead_of_time() -> None:
    world = World()
    world.run(requests("ABE"))
    log = world.log
    for part, key in (("ss", "cond_ss"), ("cond_lr", "dino512"), ("lr", "cond_lr"), ("cond_hr", "dino1024"),
                      ("hr", "cond_hr"), ("tex", "cond_tex")):
        wants = [(index, entry[2]) for index, entry in enumerate(log) if entry[:2] == ("store", "want")
                 and entry[3] == key]
        order = ["B", "A", "E"] if part == "tex" else ["A", "B", "E"]      # the pair: biggest shape (B) first
        assert [prop for _, prop in wants] == order, (part, wants)
        start = {prop: next(index for index, entry in enumerate(log)
                            if entry[:4] == ("event", "prop_start", part, prop)) for prop in "ABE"}
        one, two, _ = order
        assert wants[0][0] < start[one] and wants[1][0] < start[one] and start[one] < wants[2][0] < start[two]
        takes = [entry[2] for entry in world.entries("store", "take") if entry[3] == key]
        assert takes == order, (part, takes)
    # the samplers pump the store at every step, so that the upload rides behind the running prop
    first = next(index for index, entry in enumerate(log) if entry[:4] == ("event", "prop_start", "hr", "A"))
    last = next(index for index, entry in enumerate(log) if entry[:4] == ("event", "prop_rest", "hr", "A"))
    assert [entry[2] for entry in log[first:last] if entry[:2] == ("store", "pump")] == [True] * 12


@test
def the_token_cap_lowers_the_resolution_of_a_1536_prop() -> None:
    def made(max_num_tokens: int, name: str = "B") -> tuple[World, int, int, list]:
        world = World()
        grids: list[tuple] = []
        world.taps["cond_tokens"] = [lambda spec, grid, tokens, size, **more: grids.append((spec, grid, tokens, size))]
        world.run([request(name, max_num_tokens=max_num_tokens)])
        assert world.states() == {name: "done"}, world.results
        stored = world.puts[name]["coords_hr"]
        res, tokens = int(stored["res"][0]), stored["coords"].shape[0]
        assert world.results[name]["result"]["resolution"] == res == world.finished[name][0].resolution
        low = world.puts[name]["coords_ss"]["coords"].shape[0]
        assert grids == [("shape_512", 32, low, 512), ("shape_1024", res // 16, tokens, 1024),
                         ("tex_1024", res // 16, tokens, 1024)], grids
        return world, res, tokens, grids

    full, res, most, _ = made(49152)
    assert res == 1536, res
    # one token fewer than the prop has at 1536: the first lower resolution with fewer tokens is taken
    seen = {1536: most}
    world, res, tokens, _ = made(most)
    assert res < 1536 and tokens < most, (res, tokens, most)
    seen[res] = tokens
    assert differing(world.signature("B"), full.signature("B"))
    # a cap nothing fits under ends at 1024, where the prop is made whatever its token count
    world, res, tokens, _ = made(10)
    assert res == 1024 and tokens >= 10
    seen[res] = tokens
    by_resolution = [seen[key] for key in sorted(seen, reverse=True)]
    assert len(seen) == 3 and by_resolution == sorted(by_resolution, reverse=True), seen
    # a 1024 prop is never lowered
    world, res, tokens, _ = made(10, "A")
    assert res == 1024 and tokens >= 10

    # the up-sampling runs the shape decoder in its memory-saving form; the decode only where it needs it (the
    # fake shapes are tiny: not here; the_decoders_give_their_cache_back_only_where_the_decode_needs_it)
    lean: list[bool] = []
    world = World()
    world.taps["upsample"] = [lambda **info: lean.append(info["lean"])]
    world.taps["decode_shape"] = [lambda **info: lean.append(info["lean"])]
    world.run(requests("A"))
    assert lean == [True, False], lean


@test
def the_arithmetic_between_store_and_samplers_is_the_reference_one() -> None:
    import torch

    world = World()
    given: dict[tuple, dict] = {}
    world.taps["cond_tokens"] = [lambda spec, z, coords, **more: given.__setitem__(
        (world.now[1], spec), {"z": z.clone(), "coords": coords.clone()})]
    world.taps["cond_dense"] = [lambda spec, z: given.__setitem__((world.now[1], spec), {"z": z.clone()})]
    world.run(requests("AC"))
    decode = sys.modules["pixal3d.pipelines.decode"]
    for prop, numbers in (("A", PIPELINE), ("C", multiview_pipeline())):
        stored = world.puts[prop]
        calls = {entry[3][0]: entry[4] for entry in world.log if entry[0] == "sample" and entry[3][1] == prop}
        coords_ss, coords_hr = stored["coords_ss"]["coords"], stored["coords_hr"]["coords"]
        low, tokens = coords_ss.shape[0], coords_hr.shape[0]

        # the noise: the reference's draws, in its order and shapes, from the prop's seed
        torch.manual_seed(request(prop).seed)
        for part, shape in (("ss", (1, 8, 16, 16, 16)), ("lr", (low, 32)), ("hr", (tokens, 32)), ("tex", (tokens, 32))):
            assert torch.equal(calls[part]["noise"], torch.randn(*shape)), (prop, part)

        # p2d:340-346: the decoder's logits above zero, pooled to the 32 grid, as rows (batch, x, y, z)
        decoded = make_net("ss_dec")(calls["ss"]["samples"]) > 0
        decoded = torch.nn.functional.max_pool3d(decoded.float(), 2, 2, 0) > 0.5
        assert torch.equal(coords_ss, torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()), prop
        assert torch.equal(calls["lr"]["coords"], coords_ss)
        assert torch.equal(calls["hr"]["coords"], coords_hr) and torch.equal(calls["tex"]["coords"], coords_hr)

        # the latents: denormalised with the shape numbers (lr, hr) and the texture numbers (tex);
        # the texture stage is given the shape latent normalised again
        mean = torch.tensor(numbers["shape_slat_normalization"]["mean"])[None]
        std = torch.tensor(numbers["shape_slat_normalization"]["std"])[None]
        tex_mean = torch.tensor(numbers["tex_slat_normalization"]["mean"])[None]
        tex_std = torch.tensor(numbers["tex_slat_normalization"]["std"])[None]
        assert torch.equal(stored["lr_slat"]["feats"], calls["lr"]["samples"] * std + mean), prop
        assert torch.equal(stored["shape_slat"]["feats"], calls["hr"]["samples"] * std + mean), prop
        assert torch.equal(calls["tex"]["concat"], (stored["shape_slat"]["feats"] - mean) / std), prop
        assert torch.equal(stored["tex_slat"]["feats"], calls["tex"]["samples"] * tex_std + tex_mean), prop
        assert calls["lr"]["concat"] is None and calls["hr"]["concat"] is None

        # p2d:711-725: the up-sampled coords quantised to the HR grid with (grid - 1), rounded, made unique
        hr_coords = decode.upsample(make_net("shape_dec"), stored["lr_slat"]["feats"], coords_ss)
        grid = int(stored["coords_hr"]["res"][0]) // 16
        quantised = torch.cat([hr_coords[:, :1], ((hr_coords[:, 1:] + 0.5) / 512 * (grid - 1)).round().int()], dim=1)
        assert grid == 64 and torch.equal(coords_hr, quantised.unique(dim=0)), prop

        # the conditioning passes: DINOv3's tokens of the stage's input size, the stage's coords
        assert torch.equal(given[(prop, "ss")]["z"], stored["dino512"]["z"])
        assert torch.equal(given[(prop, "shape_512")]["z"], stored["dino512"]["z"])
        assert torch.equal(given[(prop, "shape_512")]["coords"], coords_ss)
        for spec in ("shape_1024", "tex_1024"):
            assert torch.equal(given[(prop, spec)]["z"], stored["dino1024"]["z"]), (prop, spec)
            assert torch.equal(given[(prop, spec)]["coords"], coords_hr), (prop, spec)


@test
def sampler_settings_and_calls_are_the_reference_ones() -> None:
    world = World()
    world.run(requests("AC"))
    calls = {(entry[3][0], entry[3][1]): (entry[1], entry[2], entry[4]) for entry in world.log
             if entry[0] == "sample"}
    for prop, kind in (("A", "sv"), ("C", "mv")):
        multi = kind == "mv"
        for part, stage, strength, rescale, t, negative in (
                ("ss", "ss", 7.5, 0.6 if multi else 0.7, 5.0, True),
                ("lr", "shape", 7.5, 0.5, 3.5 if multi else 3.0, True),
                ("hr", "shape", 7.5, 0.5, 3.5 if multi else 3.0, True),
                ("tex", "tex", 1.0, 0.0, 2.5 if multi else 3.0, False)):
            got_stage, network, settings = calls[(part, prop)]
            assert got_stage == stage and network == f"{part}_flow.{kind}", (part, prop, got_stage, network)
            assert settings["steps"] == 12 and settings["guidance_strength"] == strength
            assert settings["guidance_rescale"] == rescale and settings["rescale_t"] == t
            assert settings["guidance_interval"] == ((0.6, 0.9) if part == "tex" else (0.6, 1.0))
            assert settings["negative"] is negative, (part, settings)      # no zero conditioning nobody reads
            assert settings["verbose"] is False and settings["keep_trajectory"] is False
            assert settings["dtype"] == settings["global_dtype"] == "torch.bfloat16", settings

    # a request's settings are laid over the pipeline file's, stage by stage
    world = World()
    world.run([request("A", sampler_params={"ss": {"steps": 5}, "shape": {"steps": 7, "guidance_strength": 2.0},
                                            "tex": {"guidance_strength": 3.0, "rescale_t": 4.0}})])
    calls = {entry[3][0]: entry[4] for entry in world.log if entry[0] == "sample"}
    assert calls["ss"]["steps"] == 5 and calls["ss"]["guidance_strength"] == 7.5 and calls["ss"]["rescale_t"] == 5.0
    assert calls["lr"]["steps"] == calls["hr"]["steps"] == 7 and calls["hr"]["guidance_strength"] == 2.0
    assert calls["hr"]["guidance_rescale"] == 0.5
    assert calls["tex"]["steps"] == 12 and calls["tex"]["negative"] is True and calls["tex"]["rescale_t"] == 4.0
    totals = {part: total for kind, part, _, _, total, _ in world.events("step")}
    assert totals == {"ss": 5, "lr": 7, "hr": 7, "tex": 12, "finish": 3}, totals
    # a request may leave a stage out
    world = World()
    world.run([request("A", sampler_params={})])
    expect_alone(world, "A")


@test
def the_engine_tells_loader_and_store_what_the_specification_says() -> None:
    world = World()
    engine = world.build()
    loader = world.loader
    assert loader.made == {"device": "cpu", "prefetch": "cache", "max_vram_mib": None}
    folder = world.pipeline_dir
    assert loader.checkpoints == {
        "ss_flow.sv": folder / "ckpts/ss_flow", "lr_flow.sv": folder / "ckpts/lr_flow",
        "hr_flow.sv": folder / "ckpts/hr_flow", "tex_flow.sv": folder / "ckpts/tex_flow",
        "ss_flow.mv": folder / "ckpts/ss_flow_mv", "lr_flow.mv": folder / "ckpts/lr_flow_mv",
        "hr_flow.mv": folder / "ckpts/hr_flow_mv", "tex_flow.mv": folder / "ckpts/tex_flow_mv",
        "ss_dec": folder / "ckpts/ss_dec", "shape_dec": folder / "ckpts/shape_dec",
        "tex_dec": folder / "ckpts/tex_dec"}, loader.checkpoints
    assert sorted(loader.builders) == ["dino", "moge", "naf", "rembg"]
    assert not loader.modules and world.store is None, "building the engine loads nothing"
    assert sorted(engine.pipeline_args) == ["mv", "sv"]
    assert engine.pipeline_args["sv"].sampler_params["tex"]["guidance_interval"] == [0.6, 0.9]
    assert engine.pipeline_args["sv"].shape_normalization == PIPELINE["shape_slat_normalization"]

    results = engine.run(requests("A"), world.work, on_event=world.on_event, cancelled=lambda: False)
    assert results["A"]["state"] == "done"
    assert world.store.made == {"work_dir": world.work, "device": "cpu", "ram_mib": None, "slots": 2,
                                "slot_mib": None}, world.store.made
    first = world.store
    results = engine.run(requests("C"), world.work, on_event=world.on_event, cancelled=lambda: False)
    assert results["C"]["state"] == "done" and world.store is not first and first.closed and world.store.closed

    try:
        engine.run([request("A"), request("A")], world.work, on_event=world.on_event,
                   cancelled=lambda: False)
    except ValueError:
        pass
    else:
        raise AssertionError("two props with one id were accepted")
    assert engine._store is None, "the engine is free again after a refused batch"
    loader.load("dino")
    loader.set_cap()
    world.log.clear()
    engine.release()
    assert not loader.modules and not loader.capped() and world.entries("prefetch", None)
    engine.close()
    assert loader.closed
    world = World()
    world.build(store_ram_mib=64)
    world.engine.run(requests("A"), world.work, on_event=world.on_event, cancelled=lambda: False)
    assert world.store.made["ram_mib"] == 64

    # the weights files of the real builders are named for the loader's read-ahead
    from pixal3d.staged import builders
    from pixal3d.staged.engine import _builder_file

    paths = builders.ModelPaths(rembg=str(SCRATCH / "m/RMBG"), moge=str(SCRATCH / "m/moge.pt"),
                                dino=str(SCRATCH / "m/dino"), naf_repo=str(SCRATCH),
                                naf_weights=str(SCRATCH / "m/n.pth"))
    for file in ("m/RMBG/model.safetensors", "m/moge.pt", "m/dino/model.safetensors", "m/n.pth"):
        (SCRATCH / file).parent.mkdir(parents=True, exist_ok=True)
        (SCRATCH / file).write_bytes(b"")
    found = {name: _builder_file(name, build) for name, build in builders.default_builders(paths).items()}
    assert found == {"rembg": SCRATCH / "m/RMBG/model.safetensors", "moge": SCRATCH / "m/moge.pt",
                     "dino": SCRATCH / "m/dino/model.safetensors", "naf": SCRATCH / "m/n.pth"}, found
    assert _builder_file("dino", lambda device: None) is None


@test
def the_builders_find_moge_where_a_fresh_install_and_an_older_one_put_it() -> None:
    """default_paths' MoGe-2 checkpoint, by utils/local_models.moge_checkpoint: install.py's pinned place (Microsoft's
    repository) first; else an older install's copy from the repository it moved away from, even where refs/main there
    names its commit without weights; the pinned place, missing, when it is in neither or a copy has another size."""
    from pixal3d.staged import builders
    from pixal3d.utils import local_models

    size = local_models.MOGE_SIZE
    local_models.MOGE_SIZE = 4
    try:
        fresh, older, cut = SCRATCH / "moge-fresh", SCRATCH / "moge-older", SCRATCH / "moge-cut"
        pinned = Path(local_models.moge_pinned_path(str(fresh / "hub")))
        assert builders.default_paths(fresh).moge == str(pinned) and not pinned.exists()
        pinned.parent.mkdir(parents=True)
        pinned.write_bytes(b"moge")
        assert builders.default_paths(fresh).moge == str(pinned)
        old = older / "hub" / "models--Ruicheng--moge-2-vitl"
        for rel, data in (("snapshots/old/model.pt", b"moge"), ("snapshots/moved/README.md", b"#"),
                          ("refs/main", b"moved")):
            (old / rel).parent.mkdir(parents=True, exist_ok=True)
            (old / rel).write_bytes(data)
        assert builders.default_paths(older).moge == str(old / "snapshots" / "old" / "model.pt")
        (Path(local_models.moge_pinned_path(str(older / "hub"))).parent).mkdir(parents=True)
        Path(local_models.moge_pinned_path(str(older / "hub"))).write_bytes(b"moge")
        assert builders.default_paths(older).moge == local_models.moge_pinned_path(str(older / "hub"))
        cut_file = Path(local_models.moge_pinned_path(str(cut / "hub")))
        cut_file.parent.mkdir(parents=True)
        cut_file.write_bytes(b"mo")                                 # an interrupted copy
        assert local_models.moge_checkpoint(str(cut / "hub")) is None    # not counted as there ...
        assert builders.default_paths(cut).moge == str(cut_file)          # ... the place install.py fetches it to
    finally:
        local_models.MOGE_SIZE = size


@test
def fp16_accumulation_is_off_by_default_and_only_on_the_ampere_profile() -> None:
    """PIXAL3D_FP16ACC (modules/fp16acc.py, an opt-in precision change): unset or off, the engine's convert hook
    hands a flow back untouched (the same modules: the bf16 layers' bits); on, it converts nothing on the turing and
    pascal profiles, nothing for the hr and tex flows and nothing off the card. The fp16 layer keeps the bf16 weight
    to 2^-20 of each row, the rows SageAttention's fold puts 2^-8 down shifted back up by a power of two, and answers
    in the layer's dtype."""
    import torch
    from pixal3d.modules import fp16acc, precision
    from pixal3d.modules.attention import MultiHeadAttention
    from pixal3d.modules.transformer.blocks import FeedForwardNet

    class Flow(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = MultiHeadAttention(64, num_heads=4)
            self.mlp = FeedForwardNet(64, mlp_ratio=2.0)

    def layers(model: torch.nn.Module) -> list:
        return [(name, type(module).__name__) for name, module in model.named_modules()]

    names = ("PIXAL3D_FP16ACC", "PIXAL3D_PRECISION", "PIXAL3D_CARD_SM")
    saved = {name: os.environ.get(name) for name in names}
    try:
        flow = Flow().to(torch.bfloat16)
        before = layers(flow)
        for value in (None, "", "off", "0"):
            if value is None:
                os.environ.pop("PIXAL3D_FP16ACC", None)
            else:
                os.environ["PIXAL3D_FP16ACC"] = value
            precision.reset()
            assert not fp16acc.requested() and not fp16acc.allowed()[0]
            for kind in ("ss", "lr"):
                assert fp16acc.convert(flow, kind) is flow and layers(flow) == before
        os.environ["PIXAL3D_FP16ACC"] = "on"
        for name in ("turing", "pascal"):
            os.environ["PIXAL3D_PRECISION"] = name
            precision.reset()
            assert not fp16acc.allowed()[0], name
            assert fp16acc.convert(flow, "ss") is flow and layers(flow) == before
        os.environ["PIXAL3D_PRECISION"] = "ampere"
        precision.reset()
        assert fp16acc.allowed()[0], fp16acc.allowed()
        for kind in ("hr", "tex", "", "ss", "lr"):          # ss / lr: the weights are on the CPU here
            assert fp16acc.convert(flow, kind) is flow and layers(flow) == before

        torch.manual_seed(3)
        source = torch.nn.Linear(64, 96).to(torch.bfloat16)
        with torch.no_grad():
            source.weight[64:] *= 2.0 ** -8                  # the fold's v rows
        layer = fp16acc.Fp16AccLinear(source)
        want = source.weight.float()
        err = (layer.weight_as(torch.float32) - want).norm(dim=1) / want.norm(dim=1)
        assert bool((err <= fp16acc.EXACT).all()) and layer.shift_max > 0 and layer.shifted_rows <= 32
        assert layer.weight16.dtype == torch.float16 and layer.unscale is not None
        x = torch.randn(5, 64).to(torch.bfloat16)
        assert layer(x).dtype == torch.bfloat16 and layer(x).shape == (5, 96)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        precision.reset()


@test
def the_loader_reads_a_checkpoint_with_several_readers_into_the_same_tensors() -> None:
    """(Last of the tests: what it imports - accelerate, safetensors - would slow every later collection,
    and the timed tests with it.) loader._read_parallel (the way onto the card; here forced onto the CPU): READERS threads read the file in
    ranges into slots and the copies are queued, and every tensor gets the bytes, the dtype and the shape the
    one-buffer way gives it - the copy and the original, tensors cast on the device, tensors larger than the
    buffer in pieces, ranges that end inside an element. The cancel is asked once per tensor; a copy that breaks
    while it is read gives way to the original; no reader thread outlives its load; close() frees the slots."""
    import json as json_module

    import torch
    import torch.nn as nn
    from safetensors.torch import save_file
    from pixal3d.staged import loader as L, stfile, weights as W
    from pixal3d.staged.types import Cancelled

    class Block(nn.Module):
        def __init__(self, width: int):
            super().__init__()
            self.mix = nn.Linear(width, width)
            self.norm = nn.LayerNorm(width)

    class Tiny(nn.Module):
        """A bf16 torso, fp32 ends and a complex buffer, as the flow models have."""

        def __init__(self, width: int = 24, depth: int = 3):
            super().__init__()
            self.first = nn.Linear(8, width)
            angles = torch.arange(24, dtype=torch.float32).reshape(4, 6)
            self.register_buffer("phases", torch.polar(torch.ones_like(angles), angles))
            self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
            for sub in self.blocks.modules():
                if isinstance(sub, nn.Linear):
                    for parameter in sub.parameters():
                        parameter.data = parameter.data.to(torch.bfloat16)

    folder = SCRATCH / "parallel-loader"
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(5)
    state = {key: (value if value.is_complex() else torch.randn(value.shape) * 0.1 + 1e-3)
             for key, value in Tiny().state_dict().items()}
    state["unused.weight"] = torch.randn(4)
    save_file(state, str(folder / "tiny.safetensors"))
    (folder / "tiny.json").write_text(json_module.dumps({"name": "Tiny", "args": {"width": 24, "depth": 3}}))
    ckpt = folder / "tiny"

    saved = (L._model_class, L.BUFFER_BYTES, L.CHUNK_BYTES, L.POOL_BYTES, L.PARALLEL_ON_CPU, L.READERS, stfile._fill)
    L._model_class = {"Tiny": Tiny}.__getitem__
    L.BUFFER_BYTES, L.CHUNK_BYTES, L.POOL_BYTES, L.PARALLEL_ON_CPU = 2048, 1003, 4 * 1003, True
    L._staging.clear()
    events: list[dict] = []
    loader = L.NetworkLoader("cpu", prefetch="off", on_event=events.append)
    loader.register_checkpoint("tiny", ckpt)

    def load(readers: int, cancelled: Any = None) -> tuple[dict, list[dict]]:
        L.READERS = readers
        events.clear()
        module = loader.load("tiny", cancelled)
        got = {name: value.clone() for name, value in module.state_dict().items()}
        del module
        loader.drop("tiny")
        return got, [event for event in events if event["kind"] != "net_drop"]

    def same(got: dict, want: dict) -> bool:
        return list(got) == list(want) and all(
            got[name].dtype == want[name].dtype and got[name].shape == want[name].shape
            and torch.equal(got[name].reshape(-1).view(torch.uint8), want[name].reshape(-1).view(torch.uint8))
            for name in want)

    def readers_left() -> list:
        return [thread for thread in threading.enumerate() if thread.name == "p3d-net-read" and thread.is_alive()]

    try:
        header = stfile.read_header(folder / "tiny.safetensors")
        assert any(info.nbytes > L.BUFFER_BYTES for info in header.values())        # pieces in a block of their own
        serial, told_serial = load(1)
        parallel, told = load(3)
        assert same(parallel, serial) and parallel["blocks.0.mix.weight"].dtype == torch.bfloat16
        assert parallel["phases"].dtype == torch.complex64 and "unused.weight" not in parallel
        assert [(event["kind"], event["bytes"]) for event in told] == \
            [(event["kind"], event["bytes"]) for event in told_serial], (told, told_serial)
        assert not readers_left() and loader.stats()["pinned_bytes"] == 0

        W.make_copy(ckpt)                                   # the copy: every tensor in the model's dtype already
        copied, told = load(3)
        assert same(copied, serial) and told[0]["bytes"] < told_serial[0]["bytes"]

        real_fill, calls = stfile._fill, []

        def breaking(handle: Any, view: Any, path: Any) -> None:
            if W.COPY_SUFFIX in str(path) and threading.current_thread().name == "p3d-net-read":
                calls.append(1)
                if len(calls) > 2:
                    raise OSError(22, "a bad sector")
            real_fill(handle, view, path)

        stfile._fill = breaking
        broke, told = load(3)
        stfile._fill = real_fill
        assert same(broke, serial) and len(calls) > 2, len(calls)
        assert [event["kind"] for event in told if event["kind"] == "net_ready" or event["bytes_read"] == 0] == \
            ["net_load", "net_load", "net_ready"], told
        assert not readers_left()

        asked: list[int] = []

        def after_three() -> bool:
            asked.append(1)
            return len(asked) > 3

        try:
            load(3, after_three)
        except Cancelled:
            pass
        else:
            raise AssertionError("the load was not cancelled")
        assert len(asked) == 4 and loader.loaded() == [] and not readers_left()
        assert same(load(3)[0], serial)
        loader.close()
        assert loader._pool is None and loader.stats()["pinned_bytes"] == 0
    finally:
        (L._model_class, L.BUFFER_BYTES, L.CHUNK_BYTES, L.POOL_BYTES, L.PARALLEL_ON_CPU, L.READERS,
         stfile._fill) = saved
        L._staging.clear()
        loader = None
        gc.collect()        # this test's models and tensors: not left to the first collection of a timed test


def prepare_fake(repo: Path, scratch: Path, real_store: bool = False, real_loader: bool = False) -> None:
    """This process made ready for the fake tests: the worktree as working folder and first import path, the
    stand-in modules in place, `scratch` an empty folder for the tests' files. Nothing here may touch the card."""
    global SCRATCH, REAL_STORE, REAL_LOADER
    REAL_STORE, REAL_LOADER = real_store, real_loader
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    SCRATCH = scratch
    shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    install_fakes()
    # The engine's RAM rules read the PC's free memory: on a PC where other programs hold most of it (the review of
    # round J: 2.5 GB free, 9 of 41 tests failed) the fakes would plan around a shortage the tests never meant.
    # Every test sees a PC with plenty, unless it sets its own figure (and puts this one back): run_fake and the
    # hub's pytest wrapper (code/tests/test_pixal3d_engine.py) alike.
    from pixal3d.staged import parts as staged_parts

    staged_parts.ram_available_mib = lambda: 60_000


def run_fake(args: Any) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"           # nothing here may touch the card
    repo = Path(args.repo)
    if not (repo / "pixal3d" / "staged" / "engine.py").is_file():
        print(f"{repo} has no pixal3d/staged/engine.py")
        return 1
    scratch = repo / "tmp" / "p3d-checks" / f"engine-fake-{os.getpid()}"
    try:
        import torch

        prepare_fake(repo, scratch, args.real_store, args.real_loader)       # (with the RAM figure: prepare_fake)
        results = []
        chosen = [name for name in TESTS if not args.only or args.only in name]
        for name in chosen:
            log = contextlib.redirect_stdout(open(os.devnull, "w")) if not args.verbose else contextlib.nullcontext()
            try:
                with log:
                    TESTS[name]()
                results.append(common.Result(name.replace("_", " "), True, "fake"))
            except Exception:
                trace = traceback.format_exc()
                last = [line for line in trace.strip().splitlines() if line.strip()][-1]
                results.append(common.Result(name.replace("_", " "), False, "fake", last))
                print(trace, flush=True)
        assert not torch.cuda.is_initialized(), "the fake tests initialised CUDA"
        for result in results:
            print(f"{'PASS' if result.ok else 'FAIL'}  {result.name}" + (f"\n      {result.detail}" if result.detail
                                                                        else ""), flush=True)
        failed = [result for result in results if not result.ok]
        print(f"{'FAILED' if failed or not results else 'PASSED'}: {len(results) - len(failed)} of {len(results)} "
              f"tests of the engine's logic on fakes" + (", with the worktree's own PropStore" if REAL_STORE else "")
              + (", with the worktree's own NetworkLoader" if REAL_LOADER else "") + ".", flush=True)
        return 1 if failed or not results else 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# =====================================================================================================================
# The golden mode: the engine with the worktree's own loader, store, conditioning and decoding code, on the card
# =====================================================================================================================

# What a part stores for a prop -> the golden tensor it must equal: (store key, tensor, golden file, golden tensor).
# A conditioning is stored as bfloat16; the golden one (float32, what the reference computed) is cast the same way.
COMPARED = (
    ("dino512", "z", "01-dino", "z512_a"), ("dino1024", "z", "01-dino", "z1024_a"),
    ("cond_ss", "global", "02-cond_ss", "global"), ("cond_ss", "proj", "02-cond_ss", "proj"),
    ("coords_ss", "coords", "03-ss", "coords"), ("rng_ss", "state", "03-ss", "rng_after"),
    ("cond_lr", "global", "04-cond_lr", "global"), ("cond_lr", "proj", "04-cond_lr", "proj"),
    ("lr_slat", "feats", "05-lr", "slat"), ("rng_lr", "state", "05-lr", "rng_after"),
    ("coords_hr", "coords", "06-upsample", "coords"), ("coords_hr", "res", "06-upsample", "res"),
    ("cond_hr", "global", "07-cond_hr", "global"), ("cond_hr", "proj", "07-cond_hr", "proj"),
    ("shape_slat", "feats", "08-hr", "slat"), ("rng_hr", "state", "08-hr", "rng_after"),
    ("cond_tex", "global", "09-cond_tex", "global"), ("cond_tex", "proj", "09-cond_tex", "proj"),
    ("tex_slat", "feats", "10-tex", "slat"),
)


class SpyStore:
    """The worktree's PropStore with a copy kept of everything the parts put into it."""

    def __init__(self, store: Any, kept: dict[str, dict]):
        self._store, self._kept = store, kept

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    def _keep(self, prop_id: str, key: str, value: Any) -> None:
        if isinstance(value, dict) and key in {entry[0] for entry in COMPARED}:
            self._kept.setdefault(prop_id, {})[key] = {name: tensor.detach().cpu().clone()
                                                       for name, tensor in value.items()}

    def put_small(self, prop_id: str, key: str, value: Any) -> None:
        self._keep(prop_id, key, value)
        self._store.put_small(prop_id, key, value)

    def put_device(self, prop_id: str, key: str, tensors: dict) -> None:
        self._keep(prop_id, key, tensors)
        self._store.put_device(prop_id, key, tensors)


class GoldenHooks:
    """Hooks that hand the engine what the reference path prepared for each golden case - the cut-out picture(s),
    the camera, the view bundle - and compare the decoded mesh instead of writing a file. A prop's id is its case."""

    def __init__(self, cases: dict[str, common.Case], notes: Any, die_in: str | None):
        self.cases, self.notes, self.die_in = cases, notes, die_in
        self.results: list[common.Result] = []
        self.draws = 0                      # draws of the sparse structure of the prop in part `ss`
        self.forced = False                 # the test guard rejects the first two draws of the prop in part `ss`

    def prepare(self, req: Any, matte: Any) -> Any:
        from PIL import Image
        from pixal3d.staged import Prepared

        case = self.cases[req.id]
        if not req.multi:
            return Prepared([Image.fromarray(case.tensor("00-input", "image_u8").numpy())], {})
        count = sum(1 for name in case.names("00-input") if name.startswith("view_") and name.endswith("_u8"))
        views = [Image.fromarray(case.tensor("00-input", f"view_{index}_u8").numpy()) for index in range(count)]
        assert all(view.mode == "RGBA" for view in views)
        return Prepared(views, {"azimuths": case.tensor("00-input", "azimuths").tolist()})

    def camera(self, req: Any, image: Any, moge: Any) -> dict:
        exact = self.cases[req.id].manifest["camera_hex"]       # the three floats bit for bit
        return {name: float.fromhex(exact[name]) for name in ("camera_angle_x", "distance", "mesh_scale")}

    def bundle(self, req: Any, images: list, meta: dict) -> dict:
        case = self.cases[req.id]
        return {"images": {512: case.tensor("00-input", "images_512"), 1024: case.tensor("00-input", "images_1024")},
                "camera_angle_x": case.tensor("00-input", "camera_angle_x"),
                "camera_distance": case.tensor("00-input", "camera_distance"),
                "transform_matrix": case.tensor("00-input", "transform_matrix"),
                "mesh_scale": float(case.manifest["camera"]["mesh_scale"])}

    @contextlib.contextmanager
    def prop_scope(self, req: Any, part: str) -> Iterator[dict]:
        self.notes.reset()
        self.draws = 0
        self.forced = bool(self.cases[req.id].manifest["capture_options"].get("test_guard"))
        found: dict = {}
        try:
            yield found
        finally:
            self.forced = False
        found.update(ss_retries=self.notes.ss_retries, ss_blocked=self.notes.ss_blocked)

    def finish(self, req: Any, mesh: Any, notes: dict) -> dict:
        import torch

        case, results = self.cases[req.id], []

        def compare(name: str, got: Any) -> None:
            try:
                golden = case.tensor("11-decode", name)
            except KeyError:        # the reference never got this far (big1536: out of memory in the texture decode)
                print(f"{req.id}: 11-decode/{name} is not in the reference, not compared", flush=True)
                return
            result = common.compare(f"11-decode/{name}", got, golden, case.spread)
            result.name = f"{req.id}: {result.name}"
            results.append(result)

        if "11-decode" in case.files():
            manifest = case.manifest
            compare("vertices_raw", mesh.vertices[:int(manifest["vertices_raw"])])
            compare("faces_raw", mesh.faces[:int(manifest["faces_raw"])])
            compare("tex_coords", mesh.coords)
            compare("tex_attrs", mesh.attrs)
            for what, tensor in (("vertices", mesh.vertices), ("faces", mesh.faces)):
                if f"{what}_sha" not in manifest:
                    print(f"{req.id}: the reference has no final mesh, {what} not compared", flush=True)
                    continue
                same = tensor.shape[0] == int(manifest[what]) and common.sha256_of(tensor) == manifest[f"{what}_sha"]
                results.append(common.Result(f"{req.id}: {what} after fill_holes", same, "sha256",
                                             f"{tensor.shape[0]} rows, the reference has {manifest[what]}"))
            results.append(common.Result(f"{req.id}: resolution", mesh.resolution == int(manifest["res"]), "integers",
                                         f"{mesh.resolution}, the reference used {manifest['res']}"))
            on_cpu = {tensor.device.type for tensor in (mesh.vertices, mesh.faces, mesh.coords, mesh.attrs)} == {"cpu"}
            kept = common.kept_on_card()
            allocated = torch.cuda.memory_allocated()
            if allocated - kept > common.LIBRARY_TABLES_DURING:
                for obj in gc.get_objects():
                    try:
                        if torch.is_tensor(obj) and obj.is_cuda:
                            holders = [type(ref).__name__ for ref in gc.get_referrers(obj)][:4]
                            print(f"{req.id}: on the card at the hook: {list(obj.shape)} {obj.dtype} "
                                  f"{obj.untyped_storage().nbytes()} B, held by {holders}", flush=True)
                    except Exception:
                        pass
            empty = 0 <= allocated - kept <= common.LIBRARY_TABLES_DURING
            results.append(common.Result(f"{req.id}: mesh on the CPU, card empty", on_cpu and empty,
                                         "form", f"{allocated} B allocated when the hook starts, {kept} B kept "
                                                 "on purpose (cuBLAS's work area, the projection grids)"
                                                 + ("" if empty else f"; {common.BOUNDS_HINT}")))
        self.results += results
        if self.die_in == req.id:
            print(f"[check_engine] dying inside the finish hook of {req.id}, as asked", flush=True)
            os._exit(3)
        return {"mode": "multi" if req.multi else "single", "views": len(case.request.get("views") or []) or 1,
                "warning": None, "ss_retries": notes.get("ss_retries", 0)}


def run_golden(args: Any) -> int:
    """The engine on golden cases, alone or as one batch. Written against the contracts of loader.py, store.py,
    proj_cond.py and decode.py: it needs the branch that has them all."""
    names = [name for name in (args.batch.split(",") if args.batch else [args.case]) if name]
    if args.reverse:
        names.reverse()
    common.boot(args.repo)
    cases = {name: common.golden(name) for name in names}
    with common.gpu_lock("WP6", f"check_engine {','.join(names)}", expected_minutes=4 * len(names) + 2):
        return common.report(_golden_batch(args, cases))


def _golden_batch(args: Any, cases: dict[str, common.Case]) -> list[common.Result]:
    import time

    import torch
    import pixal3d_guard
    import pixal3d_mv
    from pixal3d.staged import BatchBroken, EngineOptions, PropRequest, StagedEngine, runner
    from pixal3d.staged.store import PropStore

    srv = common.launcher()
    names = list(cases)
    notes = srv.RunNotes()
    hooks = GoldenHooks(cases, notes, args.die_in)
    kept: dict[str, dict] = {}
    options = EngineOptions(pipeline_dir=pixal3d_mv.snapshot_dir(srv.models_folder(args.repo)),
                            builders=common.builders(args.repo), device="cuda", max_vram_mib=args.cap_mib,
                            check_rng=True)
    cold = not torch.cuda.is_initialized()
    engine = StagedEngine(options, hooks, store_factory=lambda *a, **k: SpyStore(PropStore(*a, **k), kept))
    built_cold = not cold or not torch.cuda.is_initialized()
    srv.exact_hole_centres()                # the launcher's patch of Mesh.fill_holes: a batch decodes several meshes

    # The launcher's guard around the engine's patch point. For a case captured with the test guard its verdict
    # is "the first two draws are rejected", as in the capture.
    srv.guard_sparse_structure(engine, notes)
    verdict = pixal3d_guard.ss_blocked

    def ss_blocked(score: float, deep: float) -> bool:
        hooks.draws += 1
        return hooks.draws < 3 if hooks.forced else verdict(score, deep)

    pixal3d_guard.ss_blocked = ss_blocked

    # The noise of every draw of the sparse structure (it is stored nowhere), taken where the sampler gets it.
    noises: dict[str, list] = {}
    now: dict[str, Any] = {"part": "", "prop": None}
    for pipeline_args in engine.pipeline_args.values():
        sampler = pipeline_args.samplers["ss"]

        def recorded(model: Any, noise: Any, *a: Any, _sample: Any = sampler.sample, **k: Any) -> Any:
            noises.setdefault(now["prop"], []).append(noise.detach().cpu().clone())
            return _sample(model, noise, *a, **k)

        sampler.sample = recorded

    requests = []
    for name, case in cases.items():
        manifest = case.manifest
        passed = manifest["pipeline"]["sampler_params_passed"]
        requests.append(PropRequest(
            id=name, seed=int(manifest["seed"]), resolution=int(manifest["resolution"]),
            multi=manifest["kind"] == "multi", max_num_tokens=int(manifest["pipeline"]["max_num_tokens"]),
            sampler_params={"ss": passed["sparse_structure"], "shape": passed["shape_slat"], "tex": passed["tex_slat"]},
            request_hash=f"golden-{name}"))

    # --inject part:prop:step:what[:times] - what = oom | error | cuda | cancel, raised (or asked for) at that step
    # event; "cuda" is an error whose text makes the runner probe the card
    inject: dict[tuple, list] = {}
    cancel: dict[str, Any] = {"asked": False, "at": None}
    expected = {name: ("done",) for name in names}          # the states each prop may end in
    for words in args.inject or []:
        part, prop, step, what, *times = words.split(":")
        where, count = (part, prop, int(step)), int(times[0]) if times else 1
        if what == "cancel":
            cancel["at"] = where
            expected = {name: ("done", "cancelled") for name in names}
        elif what == "oom":                 # three in a row use up the ladder
            inject[where] = [torch.OutOfMemoryError("CUDA out of memory (injected by check_engine)")
                             for _ in range(count)]
            expected[prop] = ("failed",) if count >= 3 else expected[prop]
        else:
            inject[where] = [RuntimeError("CUDA error: unspecified launch failure (injected by check_engine)"
                                          if what == "cuda" else "injected by check_engine")]
            expected[prop] = ("failed",)
    touched = {where[1] for where in inject}
    if args.cancel_at_load:
        expected = {name: ("done", "cancelled") for name in names}
    if args.probe_fails:                    # the card "does not answer" after a CUDA error: the batch must break
        runner.probe = lambda device: False

    # --bump-ooms part:prop - PyTorch's count of failed allocations moves by one during that prop-part's first
    # attempt, as it does when cuDNN swallows an out-of-memory and takes another algorithm
    counted = {"extra": 0, "armed": False, "reads": 0, "at": tuple((args.bump_ooms or ":").split(":"))}
    real_ooms = runner.num_ooms

    def num_ooms(device: str) -> int:
        if counted["armed"]:
            counted["reads"] += 1
            if counted["reads"] == 2:       # the first read is the one before the attempt
                counted["extra"], counted["armed"] = 1, False
        return real_ooms(device) + counted["extra"]

    runner.num_ooms = num_ooms
    if args.bump_ooms:
        touched.add(counted["at"][1])

    peaks: list[tuple] = []                 # (part, prop, allocated MiB, reserved MiB, how it ended)
    top = {"allocated": 0, "reserved": 0}
    spilled: list[tuple] = []
    caps: list[tuple] = []                  # (part, prop, MiB allocated when the cap was set, the cap in MiB)
    set_cap = engine.loader.set_cap

    def watched_cap(*a: Any, **k: Any) -> int:
        limit = set_cap(*a, **k)
        caps.append((now["part"], now["prop"], torch.cuda.memory_allocated() // common.MIB, limit))
        return limit

    engine.loader.set_cap = watched_cap

    def on_event(event: Any) -> None:
        if event.kind == "prop_start":
            now.update(part=event.part, prop=event.prop_id)
            torch.cuda.reset_peak_memory_stats()
            if (event.part, event.prop_id) == counted["at"] and not counted["extra"]:
                counted.update(armed=True, reads=0)
        elif event.kind == "net_load" and event.detail.get("name") == args.cancel_at_load:
            cancel["asked"] = True
        elif event.kind in ("prop_rest", "prop_done", "prop_failed"):
            allocated = torch.cuda.max_memory_allocated() // common.MIB
            reserved = torch.cuda.max_memory_reserved() // common.MIB
            peaks.append((event.part, event.prop_id, allocated, reserved, event.kind))
            top.update(allocated=max(top["allocated"], allocated), reserved=max(top["reserved"], reserved))
        elif event.kind == "prop_spilled":
            spilled.append((event.part, event.prop_id))
        elif event.kind == "step":
            where = (event.part, event.prop_id, event.step)
            if cancel["at"] == where:
                cancel["asked"] = True
            if inject.get(where):
                raise inject[where].pop(0)

    work = Path(args.work) if args.work else args.repo / "tmp" / "p3d-checks" / "engine-work"
    work.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    try:
        answers = engine.run(requests, work, on_event=on_event, cancelled=lambda: cancel["asked"],
                             wave_size=args.wave_size, resume=args.resume)
    except BatchBroken as broken:           # nothing can be asked of the card any more: no clean-up, no comparisons
        return [common.Result("the batch broke, as the failing probe says it must", bool(args.probe_fails), "form",
                              f"{broken.kind}: {broken.detail}")]
    seconds = time.perf_counter() - began
    engine.close()
    if torch.cuda.memory_allocated():
        # Name what is left: every tensor still on the card and what holds it.
        gc.collect()
        for obj in gc.get_objects():
            try:
                if torch.is_tensor(obj) and obj.is_cuda:
                    holders = [type(ref).__name__ for ref in gc.get_referrers(obj)][:4]
                    print(f"left on the card: {list(obj.shape)} {obj.dtype} {obj.untyped_storage().nbytes()} B, "
                          f"held by {holders}", flush=True)
            except Exception:
                pass
    left = torch.cuda.memory_allocated()
    ooms = int(torch.cuda.memory_stats().get("num_ooms", 0))

    results = [common.Result("building the engine leaves CUDA alone", built_cold, "form"), *hooks.results]
    for name, case in cases.items():
        answer = answers[name]
        results.append(common.Result(f"{name}: state", answer["state"] in expected[name], "form",
                                     f"{answer['state']} {answer.get('error') or ''}".strip()))
        files = set(case.files())
        resumed = bool(answer.get("result", {}).get("resumed"))
        for key, tensor, file, golden_name in COMPARED:
            if resumed or key not in kept.get(name, {}) or file not in files or golden_name not in case.names(file):
                continue
            want = case.tensor(file, golden_name)
            if key.startswith("cond_"):
                want = want.type(torch.bfloat16)
            result = common.compare(f"{file}/{golden_name}", kept[name][key][tensor], want, case.spread)
            result.name = f"{name}: {result.name}"
            results.append(result)
        if "03-ss" in files and not resumed and name in noises:
            drawn = sorted(int(tensor.split("_")[1]) for tensor in case.names("03-ss") if tensor.startswith("noise_"))
            results.append(common.Result(f"{name}: draws of the sparse structure", len(noises[name]) == len(drawn),
                                         "integers", f"{len(noises[name])}, the reference made {len(drawn)}"))
            for index, noise in zip(drawn, noises[name]):
                result = common.compare(f"03-ss/noise_{index}", noise, case.tensor("03-ss", f"noise_{index}"),
                                        case.spread)
                result.name = f"{name}: {result.name}"
                results.append(result)
        if answer["state"] == "done":
            slow = answer["result"]["slow"]
            may_spill = int(case.manifest["resolution"]) != 1024 or name in touched
            results.append(common.Result(f"{name}: parts that needed the cap lifted", not slow or may_spill, "form",
                                         ", ".join(slow) or "none"))
    results.append(common.Result("card empty after the batch", left <= common.LIBRARY_TABLES_AFTER, "form",
                                 f"{left} B (libraries' own tables only up to {common.LIBRARY_TABLES_AFTER} B)"
                                 + ("" if left <= common.LIBRARY_TABLES_AFTER else f"; {common.BOUNDS_HINT}")))
    leftovers = sorted(path.name for path in work.iterdir())
    results.append(common.Result("work folder empty after the batch", not leftovers, "form", ", ".join(leftovers)))
    if not leftovers:
        shutil.rmtree(work, ignore_errors=True)

    print(f"\nwhole batch: peak {top['allocated']} MiB allocated, {top['reserved']} MiB reserved inside the "
          f"prop-parts, {seconds:.0f} s, {ooms} out-of-memory events counted by PyTorch", flush=True)
    print("peaks per prop-part (MiB allocated / reserved):", flush=True)
    for part, prop, allocated, reserved, ended in peaks:
        print(f"  {part:<9} {prop:<9} {allocated:>6} / {reserved:>6}  {ended}", flush=True)
    print("caps (part, prop, MiB allocated when the cap was set, MiB PyTorch may reserve):", flush=True)
    for entry in caps:
        print(f"  {entry}", flush=True)
    print(f"cap lifted for: {spilled or 'nothing'}", flush=True)
    return results


def main() -> int:
    parser = common.parser(__doc__.split("\n")[0])
    parser.add_argument("--fake", action="store_true", help="the engine's logic on fakes: CPU, no card, no lock")
    parser.add_argument("--only", default="", help="--fake: only the tests whose name contains this")
    parser.add_argument("--verbose", action="store_true", help="--fake: show what the engine prints")
    parser.add_argument("--real-store", action="store_true", help="--fake: use the worktree's own PropStore (CPU)")
    parser.add_argument("--real-loader", action="store_true", help="--fake: use the worktree's own NetworkLoader "
                                                                    "(CPU, stand-in networks)")
    parser.add_argument("--batch", default="", help="golden cases made as one batch, e.g. mv1024,sv1024 (else --case)")
    parser.add_argument("--reverse", action="store_true", help="the batch in reversed request order")
    parser.add_argument("--wave-size", type=int, default=None, help="props that go through the parts together")
    parser.add_argument("--cap-mib", type=int, default=None, help="behave as on a card of this size (7168)")
    parser.add_argument("--inject", action="append", metavar="PART:PROP:STEP:WHAT[:TIMES]",
                        help="at that step event raise an out-of-memory error (oom) or another one (error) TIMES "
                             "times, or ask for a cancel (cancel); e.g. hr:sv1024:3:oom")
    parser.add_argument("--cancel-at-load", default=None, metavar="NETWORK",
                        help="ask for a cancel when that network starts loading, e.g. hr_flow.sv")
    parser.add_argument("--bump-ooms", default=None, metavar="PART:PROP",
                        help="PyTorch's count of failed allocations moves during that prop-part, e.g. cond_hr:sv1024")
    parser.add_argument("--probe-fails", action="store_true",
                        help="the runner's probe of the card fails (with --inject ...:cuda: BatchBroken is expected)")
    parser.add_argument("--die-in", default=None, metavar="PROP", help="exit the process inside that prop's finish "
                                                                       "hook (then run again with --resume)")
    parser.add_argument("--resume", action="store_true", help="use the checkpoints a killed run left in --work")
    parser.add_argument("--work", default="", help="the batch's work folder (default: <repo>/tmp/p3d-checks/"
                                                   "engine-work)")
    args = parser.parse_args()
    return run_fake(args) if args.fake else run_golden(args)


if __name__ == "__main__":
    sys.exit(main())
