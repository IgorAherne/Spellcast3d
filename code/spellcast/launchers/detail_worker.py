"""The Omni-Texture stage's detail pass: a network makes a picture that went onto a model twice as large.

Runs in Pixal3D's venv (PyTorch, on the graphics card), started by the hub (adapters/omnitexture_detail.py) once
a job's props are painted and Qwen-Image has left the card. One request a line on stdin (JSON), one answer a line
on stdout ({"ok": true, ...} or {"error", "kind"}); its log goes to stderr.

    {"cmd": "prepare", "kind": "upscaled" | "detailed", "models": <paths.MODELS_DETAIL>}
        -> what "load" reads of that kind's code, read from the disk now; nothing on the card -> {"kind"}
           (optional, ahead of "load": while Qwen-Image still paints)
    {"cmd": "load", "kind": "upscaled" | "detailed", "models": <paths.MODELS_DETAIL>}
        -> that kind's network on the card -> {"kind", "half": whether it computes in half precision}
    {"cmd": "enlarge", "picture": <.png>, "depth": <the sheet's depth picture, black where no model>, "out": <.png>,
     "boldness": <optional, 0 .. 1: how freely the "detailed" kind redraws (lessened); 0 unless given>}
        -> the picture at twice its size, held to the one given (held) -> {"picture": out, "size": [w, h]}
    {"cmd": "quit"}

"upscaled" is 4xNomos2_hq_mosr (Philip Hofmann, CC BY 4.0; umzi2's MoSR network): it makes a picture four times
as large, of which half that size is kept - clean edges without the hatching an ESRGAN network makes of a painted
surface. It sharpens what is there and invents nothing a picture does not hint at.

"detailed" is SeedVR2-3B (ByteDance Seed, Apache-2.0), a one-step diffusion upscaler, run by numz's SeedVR2
runner (Apache-2.0; its code and two pure-Python packages beside the weights, models/qwen-image/detail/seedvr2):
it draws the picture again at twice the size - clean edges, flat plates, real bevels where the painting was
smeared. A whole 2048 sheet needs ~10 GB of the card, so it takes one figure of the sheet at a time (the
figures stand apart on black; the depth picture says where). The runner is made for videos: detail_seedvr2.py
has it compute a single picture without that work.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

# SeedVR2's runner sets this when it is imported; it must be set before torch is (else the process crashes).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

# code/ goes at the END of sys.path: the venv's own packages win.
_CODE = str(Path(__file__).resolve().parents[2])
if _CODE not in sys.path:
    sys.path.append(_CODE)
from spellcast import vram  # noqa: E402

UPSCALED, DETAILED, SCALE = "upscaled", "detailed", 2
UPSCALER, NET_SCALE = "4xNomos2_hq_mosr.safetensors", 4     # (the network's own enlargement: made SCALE by area)
# A picture goes through the network in tiles (the card's memory stays under 1 GB whatever the picture's size), each
# with this much of its surroundings: two tiles then agree within a level where they meet.
TILE, AROUND = 512, 64


class RequestError(Exception):
    """The hub asked for something that cannot be done (the artist's words)."""


class _Norm(nn.Module):
    """Each place's channels brought to mean 0 and spread 1, then scaled and shifted per channel."""

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight, self.bias, self.eps = nn.Parameter(torch.ones(width)), nn.Parameter(torch.zeros(width)), eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(1, keepdim=True)
        spread = (x - mean).pow(2).mean(1, keepdim=True)
        return self.weight[:, None, None] * ((x - mean) / torch.sqrt(spread + self.eps)) + self.bias[:, None, None]


class _Gated(nn.Module):
    """MoSR's block: a part of what the first convolution makes gates the rest, of which `width` channels go
    through a 7 x 7 convolution of their own first."""

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.norm = _Norm(width)
        self.fc1 = nn.Conv2d(width, hidden * 2, 3, 1, 1)
        self.conv = nn.Conv2d(width, width, 7, 1, 3, groups=width)
        self.fc2 = nn.Conv2d(hidden, width, 3, 1, 1)
        self.parts = [hidden, hidden - width, width]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, kept, own = torch.split(self.fc1(self.norm(x)), self.parts, dim=1)
        return F.mish(self.fc2(F.mish(gate) * torch.cat((kept, self.conv(own)), 1))) + (x - 0.5)


class _Short(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1), nn.Mish(), nn.Conv2d(width, width, 3, 1, 1), nn.Mish())
        self.conv11 = nn.Conv2d(3, width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.conv11(x)


class Upscaler(nn.Module):
    """MoSR (umzi2's "Mamba Out Super-Resolution") as 4xNomos2_hq_mosr has it, its layers named as the file names
    them: 24 gated blocks of 64 channels beside a short way round, then NET_SCALE times the size by pixel shuffle."""

    def __init__(self, width: int = 64, blocks: int = 24, hidden: int = 96) -> None:
        super().__init__()
        self.gblocks = nn.Sequential(
            nn.Conv2d(3, width, 3, 1, 1), *(_Gated(width, hidden) for _ in range(blocks)),
            nn.Conv2d(width, width * 2, 3, 1, 1), nn.Mish(), nn.Conv2d(width * 2, width, 3, 1, 1), nn.Mish(),
            nn.Conv2d(width, width, 1))
        self.shortcut = _Short(width)
        self.upsampler = nn.Sequential(nn.Conv2d(width, 3 * NET_SCALE ** 2, 3, 1, 1), nn.PixelShuffle(NET_SCALE))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsampler(self.gblocks(x) + (self.shortcut(x) - 0.5))

    @classmethod
    def from_file(cls, path: Path) -> "Upscaler":
        from safetensors.torch import load_file

        named = {key: tensor.float() for key, tensor in load_file(str(path)).items()}
        net = cls(blocks=sum(1 for key in named if key.endswith(".norm.weight")))
        net.load_state_dict(named, strict=True)
        return net.eval()


def half_precision() -> bool:
    """Whether the card computes right, and faster, in half precision: an RTX card (the GTX 16xx make NaNs of it,
    the GTX 10xx are slower in it)."""
    return torch.cuda.get_device_capability()[0] >= 7 and "GTX" not in torch.cuda.get_device_name().upper()


class Upscaled:
    """The "upscaled" kind."""

    @staticmethod
    def prepare(models: Path) -> None:
        """(its network is in this file)"""

    def __init__(self, models: Path) -> None:
        self.half = half_precision()
        net = Upscaler.from_file(models / UPSCALER).to("cuda", memory_format=torch.channels_last)
        self.net = net.half() if self.half else net

    def enlarge(self, picture: torch.Tensor) -> torch.Tensor:
        """The picture (1 x 3 x h x w on the card, 0..1; both sides even) at twice its size, tile by tile."""
        h, w = picture.shape[2:]
        x = picture.half() if self.half else picture
        made = torch.empty((1, 3, h * SCALE, w * SCALE), dtype=torch.float32, device=x.device)
        for top in range(0, h, TILE):
            for left in range(0, w, TILE):
                bottom, right = min(h, top + TILE), min(w, left + TILE)
                t, l = max(0, top - AROUND), max(0, left - AROUND)
                part = self.net(x[:, :, t:min(h, bottom + AROUND), l:min(w, right + AROUND)]
                                .contiguous(memory_format=torch.channels_last)).float()
                part = part[:, :, (top - t) * NET_SCALE:(bottom - t) * NET_SCALE,
                            (left - l) * NET_SCALE:(right - l) * NET_SCALE]
                made[:, :, top * SCALE:bottom * SCALE, left * SCALE:right * SCALE] = \
                    F.interpolate(part, scale_factor=SCALE / NET_SCALE, mode="area")
        return made

    def larger(self, small: torch.Tensor, given: np.ndarray, depth: Path | None,
               boldness: float = 0.0) -> torch.Tensor:
        return held(small, self.enlarge(small))


SEEDVR2 = "seedvr2"                                  # its folder in the models' (the hub's MODELS_DETAIL / SEEDVR2)
SEEDVR2_RUNNER = "runner"                            # numz's runner's code, unpacked there
SEEDVR2_WHEELS = ("omegaconf-2.4.0-py3-none-any.whl", "rotary_embedding_torch-0.9.2-py3-none-any.whl")
SEEDVR2_DIT, SEEDVR2_VAE = "seedvr2_ema_3b_fp8_e4m3fn.safetensors", "ema_vae_fp16.safetensors"
FIGURE_AROUND = 24      # px of the sheet kept around a figure's outline (the model's edge, and what Qwen painted past it)
FIGURE_STEP = 32        # a figure's crop has sides that are multiples of this: the runner gives back exactly twice that
FIGURE_SPECK = 400      # px: a speck of the depth picture smaller than this is no figure
FIGURE_FEATHER = 6.0    # px of the larger picture: a figure's edge blends into the sheet enlarged smoothly
FIGURE_MOST = 1_100_000     # px: the largest crop the card takes in one piece within 8 GB (6.1 GB at 1 MP)
TONE_REACH = 6.0        # px of the sheet: the detailed picture keeps the given one's tone at this reach and coarser
# The DiT's 32 blocks: as many as the card has room for stay on it in the precision it computes in (BLOCK_GB each),
# the rest are brought over from RAM as they are used (the runner's swapping; at least one, which also has it leave
# the model where it is between pictures). SEEDVR2_ROOM is what else the card must hold: the VAE at work on a tile,
# the DiT's own working memory for the largest figure, a block on its way, and some to spare (measured: 2.0 to 2.5 GB
# of the whole card's memory beyond the blocks that stay).
BLOCKS, BLOCK_GB = 32, 0.2125
SEEDVR2_ROOM = 3.0
RESIDENT_LEAST = 4
# The VAE works in tiles of this many pixels (under 1 GB at work on one), each sharing VAE_OVERLAP with the next.
VAE_TILE, VAE_OVERLAP = 512, 64
# The packages the runner is made of that take seconds to read from a disk and need no graphics card (prepare).
SEEDVR2_READS = ("diffusers.models.autoencoders.vae", "diffusers.loaders.single_file_utils", "torch._dynamo",
                 "torch.distributed.fsdp", "einops", "omegaconf", "rotary_embedding_torch", "safetensors.torch")
# The share of its size a figure is shrunk to before SeedVR2 draws it, at boldness 1: BOLDEST ** boldness, so each
# step of the slider shrinks it by the same factor (1/2 at 50 %, 1/4 at 100 %).
BOLDEST = 0.25
# The runner reads its weights tensor by tensor from the files' mapping, and the drive serves that unevenly: the DiT's
# 3.4 GB took 4 s on most passes and 33 s on some (~100 MB/s), while one sequential read stays near 1 GB/s. So
# "load" reads the files once, in the runner's order, while the first figure starts (read_ahead).
READ_CHUNK = 16 << 20


def read_ahead(paths: list[Path]) -> None:
    """Read the files once, one after another, so the runner finds them in Windows' file cache. Nothing waits for it."""
    started, total, buffer = time.monotonic(), 0, bytearray(READ_CHUNK)
    try:
        for path in paths:
            with open(path, "rb", buffering=0) as f:
                while got := f.readinto(buffer):
                    total += got
    except OSError as exc:
        print(f"Reading SeedVR2's files ahead stopped: {exc}", file=sys.stderr)
        return
    print(f"SeedVR2's files read ahead ({total / 2 ** 30:.1f} GB in {time.monotonic() - started:.1f} s)",
          file=sys.stderr)


def lessened(crop: np.ndarray, boldness: float) -> np.ndarray:
    """What SeedVR2 is given of a figure for `boldness` (0 .. 1): the crop itself at 0, smaller the bolder (BOLDEST
    of its size at 1). It draws the same size from less, so it invents more: new plates, rivets and wear on hard
    surfaces, and at the top of the range it redraws features too (a mouth, an eye's highlight) - which is why 0 is
    the stage's own. It takes no longer."""
    scale = BOLDEST ** min(1.0, max(0.0, boldness))
    if scale >= 1.0:
        return crop
    h, w = crop.shape[:2]
    return cv2.resize(crop, (max(16, round(w * scale)), max(16, round(h * scale))), interpolation=cv2.INTER_AREA)


def resident_blocks(free_gb: float) -> int:
    """How many of the DiT's blocks stay on a card with `free_gb` of its memory free."""
    return max(RESIDENT_LEAST, min(BLOCKS - 1, int((free_gb - SEEDVR2_ROOM) / BLOCK_GB)))


def card_room_gb() -> float:
    """GB of the card this process may plan for: the driver's count, other programs' use in it, less vram's margin;
    CUDA's figure where the driver cannot tell (under Windows it does not see other programs)."""
    room = vram.room_mb()
    return room / 1024 if room is not None else torch.cuda.mem_get_info()[0] / 2 ** 30


class Detailed:
    """The "detailed" kind: SeedVR2, one figure of the sheet at a time, its models loaded once and kept."""
    half = False

    @staticmethod
    def _runner(models: Path) -> Path:
        """The runner's folder, its code and its packages where Python finds them."""
        root = models / SEEDVR2
        missing = [name for name in (SEEDVR2_DIT, SEEDVR2_VAE, *SEEDVR2_WHEELS) if not (root / name).is_file()]
        if missing or not (root / SEEDVR2_RUNNER / "inference_cli.py").is_file():
            raise RequestError(f"SeedVR2's files are not all in {root} ({', '.join(missing) or SEEDVR2_RUNNER})")
        for folder in (*(root / wheel for wheel in SEEDVR2_WHEELS), root / SEEDVR2_RUNNER):
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
        # diffusers imports xformers when it is there, and Pixal3D's xformers refuses its flash-attn: the runner
        # does without either.
        sys.modules.setdefault("xformers", None)
        return root

    @classmethod
    def prepare(cls, models: Path) -> None:
        """The module doc's "prepare": SEEDVR2_READS, as far as they are there."""
        cls._runner(models)
        with contextlib.redirect_stdout(sys.stderr):
            for name in SEEDVR2_READS:
                with contextlib.suppress(Exception):
                    importlib.import_module(name)

    def __init__(self, models: Path) -> None:
        root = self._runner(models)
        threading.Thread(target=read_ahead, args=([root / SEEDVR2_VAE, root / SEEDVR2_DIT],),
                         name="seedvr2-read-ahead", daemon=True).start()
        room = card_room_gb()
        swapped = BLOCKS - resident_blocks(room)
        asked = sys.argv
        sys.argv = [asked[0], "picture.png", "--model_dir", str(root), "--dit_model", SEEDVR2_DIT, "--batch_size",
                    "1", "--vae_encode_tiled", "--vae_decode_tiled", "--vae_encode_tile_size", str(VAE_TILE),
                    "--vae_decode_tile_size", str(VAE_TILE), "--vae_encode_tile_overlap", str(VAE_OVERLAP),
                    "--vae_decode_tile_overlap", str(VAE_OVERLAP), "--color_correction", "lab", "--cache_dit",
                    "--cache_vae", "--dit_offload_device", "cpu", "--blocks_to_swap", str(swapped)]
        try:
            with contextlib.redirect_stdout(sys.stderr):     # (its log; stdout carries the answers)
                import inference_cli
                from src.core import generation_phases
                from src.core.infer import VideoDiffusionInfer
                from src.models.video_vae_v3.modules.attn_video_vae import VideoAutoencoderKL
                self.args = inference_cli.parse_arguments()
        finally:
            sys.argv = asked
        import detail_seedvr2

        detail_seedvr2.install(VideoAutoencoderKL, VideoDiffusionInfer, generation_phases)
        inference_cli.debug.enabled = False
        self.cli = inference_cli
        self.cache: dict[str, Any] = {}                      # the runner's models, loaded at the first figure
        print(f"SeedVR2: {BLOCKS - swapped} of its {BLOCKS} blocks stay on the card ({room:.1f} GB of it to plan for)",
              file=sys.stderr)

    def larger(self, small: torch.Tensor, given: np.ndarray, depth: Path | None,
               boldness: float = 0.0) -> torch.Tensor:
        """Each figure of the sheet through SeedVR2, laid over the sheet enlarged smoothly, in its tone."""
        h, w = given.shape[:2]
        fine = F.interpolate(small, scale_factor=SCALE, mode="bicubic", align_corners=False)
        if depth is None:
            raise RequestError("a detailed picture needs its sheet's depth picture (where the figures are)")
        with Image.open(depth) as opened:
            outline = np.asarray(opened.convert("L").resize((w, h), Image.Resampling.NEAREST)) > 0
        for left, top, right, bottom, mask in figures(outline):
            crop = given[top:bottom, left:right]
            if crop.shape[0] * crop.shape[1] > FIGURE_MOST:
                print(f"a figure of {crop.shape[1]}x{crop.shape[0]} px is more than the card takes in one piece: "
                      f"left as it is", file=sys.stderr)
                continue
            made = self._figure(crop, boldness)
            share = cv2.GaussianBlur(cv2.resize(mask.astype(np.float32), (made.shape[3], made.shape[2]),
                                                interpolation=cv2.INTER_LINEAR), (0, 0), FIGURE_FEATHER)
            share = torch.from_numpy(share).to("cuda")[None, None]
            part = fine[:, :, top * SCALE:bottom * SCALE, left * SCALE:right * SCALE]
            part.mul_(1 - share).add_(made * share)
        return toned(small, fine)

    def _figure(self, crop: np.ndarray, boldness: float = 0.0) -> torch.Tensor:
        """A figure's crop (h x w x 3 bytes) through SeedVR2 -> 1 x 3 x 2h x 2w on the card, 0..1."""
        frames = torch.from_numpy(lessened(crop, boldness).astype(np.float32) / 255.0)[None].to(torch.float16)
        self.args.resolution, self.args.max_resolution = min(crop.shape[:2]) * SCALE, 0
        with contextlib.redirect_stdout(sys.stderr):
            made = self.cli._process_frames_core(frames, self.args, "0", self.cli.debug, self.cache)
        made = made[:1].to("cuda", torch.float32).permute(0, 3, 1, 2)
        size = (crop.shape[0] * SCALE, crop.shape[1] * SCALE)
        return made if made.shape[2:] == size else F.interpolate(made, size=size, mode="bicubic", antialias=True)


def figures(outline: np.ndarray) -> list[tuple[int, int, int, int, np.ndarray]]:
    """The figures of a sheet (`outline`: where its depth picture shows the model), each its crop (left, top,
    right, bottom: FIGURE_AROUND beyond the outline, sides multiples of FIGURE_STEP) and its mask in the crop."""
    grown = cv2.dilate(outline.astype(np.uint8), np.ones((2 * FIGURE_AROUND // 3 + 1,) * 2, np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    h, w = outline.shape
    found = []
    for n in range(1, count):
        x, y, width, height, _area = stats[n]
        if np.count_nonzero(outline[y:y + height, x:x + width] & (labels[y:y + height, x:x + width] == n))                 < FIGURE_SPECK:
            continue
        sides = [-(-(min(full, start + size + FIGURE_AROUND) - max(0, start - FIGURE_AROUND)) // FIGURE_STEP)
                 * FIGURE_STEP for start, size, full in ((x, width, w), (y, height, h))]
        right, bottom = min(w, max(0, x - FIGURE_AROUND) + sides[0]), min(h, max(0, y - FIGURE_AROUND) + sides[1])
        left, top = max(0, right - sides[0]), max(0, bottom - sides[1])
        found.append((left, top, right, bottom, labels[top:bottom, left:right] == n))
    return found


KINDS = {UPSCALED: Upscaled, DETAILED: Detailed}
HOLDS = 2       # the steps `held` takes: after two, the picture made small again is the one given within a level


def held(small: torch.Tensor, fine: torch.Tensor) -> torch.Tensor:
    """A network's picture `fine` held to the picture `small` it was made from (1 x 3 x h x w each, 0..1):
    whatever a picture of the smaller size can show - a colour, a brightness, where a shape lies - is the smaller
    one's again, and only what is finer than its pixels stays the network's. So a view projected from it meets the
    views beside it as the smaller one did. Back-projection: what `fine` made that small lacks of `small`,
    enlarged smoothly, is added."""
    for _ in range(HOLDS):
        lacks = small - F.interpolate(fine, scale_factor=1 / SCALE, mode="area")
        fine = fine + F.interpolate(lacks, scale_factor=SCALE, mode="bicubic", align_corners=False)
    return fine


def toned(small: torch.Tensor, fine: torch.Tensor, reach: float = TONE_REACH) -> torch.Tensor:
    """`fine` in the broad tone of `small`: what it lacks of it, blurred over `reach` of the small picture's pixels,
    added - a drawing that redraws edges (SeedVR2) keeps them, and the colours stay where the views meet."""
    lacks = small - F.interpolate(fine, scale_factor=1 / SCALE, mode="area")
    radius = int(3 * reach)
    k = torch.exp(-torch.arange(-radius, radius + 1, device=small.device, dtype=torch.float32) ** 2 / (2 * reach ** 2))
    k = (k / k.sum())[None, None]
    lacks = F.conv2d(F.pad(lacks, (radius, radius, 0, 0), mode="replicate"), k[:, :, None].expand(3, 1, 1, -1), groups=3)
    lacks = F.conv2d(F.pad(lacks, (0, 0, radius, radius), mode="replicate"), k[..., None].expand(3, 1, -1, 1), groups=3)
    return fine + F.interpolate(lacks, scale_factor=SCALE, mode="bicubic", align_corners=False)


@torch.inference_mode()
def enlarge(network: Any, picture: Path, out: Path, depth: Path | None = None,
            boldness: float = 0.0) -> dict[str, Any]:
    with Image.open(picture) as opened:
        given = np.array(opened.convert("RGB"))
    h, w = given.shape[:2]
    if h % SCALE or w % SCALE:                       # (a sheet's sides are multiples of 32)
        given = np.pad(given, ((0, h % SCALE), (0, w % SCALE), (0, 0)), mode="edge")
    small = torch.from_numpy(given).to("cuda").permute(2, 0, 1)[None].float() / 255.0
    fine = network.larger(small, given, depth, boldness)
    made = (fine[0, :, :h * SCALE, :w * SCALE].clamp_(0, 1) * 255.0).round_().to(torch.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    # (the one wait for the card: the picture is needed now)
    Image.fromarray(made.permute(1, 2, 0).cpu().numpy()).save(out, compress_level=1)
    return {"picture": str(out), "size": [w * SCALE, h * SCALE]}


def _answer(stream, message: dict[str, Any]) -> None:
    stream.write(json.dumps(message) + "\n")
    stream.flush()


def main(stdin=sys.stdin, stdout=sys.stdout) -> int:
    for stream in (sys.stdout, sys.stderr):          # (a log line with a sign the console's code page lacks)
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")
    network: Any = None
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        started = time.perf_counter()
        try:
            request = json.loads(line)
            cmd = request.get("cmd") if isinstance(request, dict) else None
            if cmd == "quit":
                break
            kind = str(request.get("kind")) if cmd in ("prepare", "load") else ""
            if kind and kind not in KINDS:
                raise RequestError(f"unknown kind {kind!r}")
            if cmd == "prepare":
                KINDS[kind].prepare(Path(request["models"]))
                answer = {"kind": kind}
            elif cmd == "load":
                network = None                       # (the one before leaves the card first)
                torch.cuda.empty_cache()
                network = KINDS[kind](Path(request["models"]))
                answer = {"kind": kind, "half": network.half}
            elif cmd == "enlarge":
                if network is None:
                    raise RequestError("'enlarge' before 'load'")
                answer = enlarge(network, Path(request["picture"]), Path(request["out"]),
                                 Path(request["depth"]) if request.get("depth") else None,
                                 float(request.get("boldness") or 0.0))
            else:
                raise RequestError(f"unknown command {cmd!r}")
            _answer(stdout, {"ok": True, "seconds": round(time.perf_counter() - started, 2), **answer})
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            _answer(stdout, {"error": "The graphics card ran out of memory while the pictures were made larger. "
                                      "Close other programs that use it and try again.", "kind": "user"})
        except Exception as exc:  # a bug: the artist gets one line, the log the traceback
            traceback.print_exc(file=sys.stderr)
            _answer(stdout, {"error": f"The pictures could not be made larger ({type(exc).__name__}: {exc}). The "
                                      "details are in code/logs/hub.log.", "kind": "internal"})
    return 0


if __name__ == "__main__":
    import _stacks          # launchers/: the hub may ask for its threads' stacks (spellcast/toolwatch.py)
    _stacks.answer_requests()
    sys.exit(main())
