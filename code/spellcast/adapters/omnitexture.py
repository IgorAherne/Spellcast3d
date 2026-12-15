"""The Omni-Texture stage (stage 3): the 3D model's colour texture improved by Qwen-Image.

Run by the Qwen adapter (QwenAdapter.run_stage for ctx.stage == "omnitexture") with Qwen-Image's server up. Per prop,
launchers/omnitexture_worker.py (imesh venv, CPU) holds the 3D model and its texture. Of its 8 views (the front, the
back, the four diagonals between them, then from above and below) the first VIEW_COUNT are painted - all of them -;
a job's "views" asks for another count.

The views are painted together, so that they agree with each other: the worker lays them out by their outlines in
one square picture, a sheet, all at one scale, and Qwen-Image paints that picture once. A sheet is up to SHEET_MOST
a side and holds the views that each keep the size they have alone in a SIZE picture, or nearly (the worker's
layout): usually four to six, so a prop's eight views take two pictures. A job's "sheet_side" asks for another largest
side and its "together": false has every view painted alone (both the settings' test's).

For each picture - a view, or a sheet of several - Qwen-Image is given:

- picture 1, the model's depth map from there (white near) on black, its creases shaded by the model's ambient
  occlusion (the worker's): by the depth alone Qwen-Image placed a chest's lines by eye. Also the picture a view
  alone starts from (strength STRENGTH over all of it);
- picture 2, the example: the prop's own picture of its front, one of those its 3D model was made from, and as
  picture 3 its pictures of its back, left and right, as far as it has them (examples_of: EXAMPLES_MOST in all; a
  job's "examples" - the settings' test - shows fewer) - together in one picture (EXAMPLES_SHARED): every picture
  more makes Qwen-Image's steps longer, and on a sheet of 2048 px a fourth and a fifth nearly doubled them on a
  12 GB card. Both are the worker's ("together"): each figure cut out and as large as the picture lets it (the
  example: EXAMPLE_LARGE) - Qwen-Image sees them at EXAMPLE_COPY px, and the empty room round a figure shows it
  nothing. Not the model with the texture the 3D stage gave it: shown
  that, Qwen-Image copies it instead of painting a better one. A prop without pictures of its own, and a job's "example":
  "model" (the settings' test), still get that one;
- no mask: its job is a good render of the model. The mask is the worker's, which picks what of the painting
  goes onto the model;
- the words (words()): PROMPT, which names the view. A job's "prompt" replaces them (the settings' Omni-Texture
  test): "{view}" in it becomes that phrase, "{side}" the view's side. That test may also have picture 1 show the
  model in lit clay grey, with its own texture or as a normal map (a job's "show"), and send the prop's other
  pictures after picture 2, as they are or blurred (a job's "pictures").
A sheet of several views of a model with its own texture starts from that model, one step in (SHEET_STRENGTH):
the Turbo runs one step fewer, and the painting keeps the broad colours and shapes of a texture made from the same
pictures. A model made without its texture (projects.mesh_textured) is plain grey, which would stay in the
painting: its sheets are drawn from noise (STRENGTH), as every view painted alone is - Qwen-Image's own copy of
the depth map is large enough to place a sheet's figures by (copy_sides).

Each answer goes onto the model as albedo: the albedo add-on takes its lighting and shading off first (Qwen-Image's
server, POST /spellcast/albedo), so the next views are painted next to flat colour, not next to an earlier view's
shadows. The add-on's picture goes on as it is (ALBEDO_AS_IS), each picture after the first in the tone of those
before it (the worker's tone match). Without the add-on, and from the first view it fails on (stats "warning", which
the page shows), the answers go on as they are; a Qwen-Image that has to start again fails the prop, as for a
painting.

The worker projects that onto the surfaces each camera sees facing it, unless another of the job's cameras faces
them better; the seams are blended in 3D on the model's surface. Surfaces no camera saw squarely keep the 3D
model's own texture, retinted at the end to the paintings' tone. A view a better camera leaves next to nothing of
reports a "paint" under MIN_PAINT and is skipped. The result is the 3D model with the new texture as its base
colour (its other maps: below), omnitexture/ot_NNN/omnitexture.glb, and beside it:

- sheets/<n>/ for a sheet of several views: 1-render.png (picture 1), model.png (the model with its own texture
  from there: the start of a textured model's sheet, picture 2 of a prop without pictures, a "from_model" job's
  painting),
  2-mask.png (where the painting went onto the model, its weight in grey; never sent), request.json (the prompt,
  the settings, the pictures in the order Qwen-Image got them, each view's window), answer.png, and with the
  add-on albedo.png and projected.png (what went onto the model);
- views/<k>-<side>/ per view: its own cut of the painting (answer.png) and of what went onto the model
  (projected.png), and its layer.webp - its share of the texture alone, which the page puts on the model while
  the pointer is over the view's picture. A view painted alone has the sheet's files here too, and the test's
  blurred pictures 3-*.png, 4-*.png...

Within a prop the card does not wait for the worker either (run): the first picture is drawn as soon as the worker
has read the model - what Qwen-Image is given shows the model as the 3D stage made it, never a painting, and needs
no plan of which camera paints what; the mask does, and follows -, each next picture's inputs are made while the
one before it is drawn, and a picture goes onto the model while the next is drawn. The worker's commands keep the
order they are asked in (_Line), so the result is the same as one after the other; a picture that cannot go onto
the model stops the one being drawn behind it, and the prop fails with the worker's words.

Between two props of a job the card does not wait for the CPU: while the last view is painted, a second worker reads
the job's next prop's 3D model (a Spare, when the PC has the RAM free) and makes its views' depth maps - the
occlusion that shades them is most of the work for a first picture, so the load says they will be shown (_load) -,
and once the last answer is in the prop lets go of Qwen-Image (StageContext.release) so the next prop's first view
is drawn while this one's last projection and its GLB are written.

A repaint of what the artist masked (retouch) runs on the worker kept for the prop's repaints (FadeSession), which
has the model's surface loaded already - from the repaint before, or since the page showed the model or the artist
took up the mask marker (ready_to_repaint) - and stays for the next one: only the texture of the model shown is
read. The first repaint from a side takes the lighting
off its example picture on the card while the worker looks through the camera.

On the result the artist may mask a part and have it painted again through the page's camera (retouch), fade
such a repaint's edge further into what is around it or hide it for a while (refade), hide the painted views
(show_views), take a painted view or a repaint off the model again (take_off), and paint on a step's model by
hand (hand_paint); all but the first without Qwen-Image. What was painted by hand on a step is kept as a layer
beside its model, and goes on again over the step's repaint wherever the step is made again (a fade, a picture
hidden or taken off).

A prop may ask for more detail than Qwen-Image paints (its setting "detail"): once the job's props are painted, a
network makes each picture that went onto a model twice as large, and the result is composed again from those
(omnitexture_detail.py; enlarged). That is one more step after the result as painted, which Ctrl+Z shows again.

All of that also without an Omni-Texture job: begin_own makes a copy of the 3D model the first step of a result
without views (projects.omnitexture_own), for a prop the artist only wants to touch up. And whatever the artist
painted or had repainted stays on top when a job paints the prop (again): run lays the hand paint over its new
views and puts the repaints on again over that (_own_work, _carry_repaints) - or fails, leaving the prop as it
was, when they cannot be put on: a new result saved without them would have their folders tidied away.

Omni-Texture paints the base colour alone. Every model it makes - a job's result and the steps it carries, a
repaint, a fade, a picture hidden or taken off, the detail pass - holds the other maps of the model the prop shows
as they are (maps_model; the worker writes each model as that one with a new base colour): roughness, metallic,
occlusion, normal and emissive, painted by hand or not. A job onto a 3D model the result shown was not made from
takes the 3D model's own.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import json
import logging
import math
import os
import queue
import random
import re
import shutil
import struct
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Mapping

from .. import paths, procman, projects, toolwatch
from ..ram import free_mb as free_ram_mb
from .base import StageContext, StageError, ToolNeedsRestart

log = logging.getLogger(__name__)

FOLDER = projects.OMNITEXTURE_FOLDER
SIZE = 1024                     # the pictures' side (Qwen-Image's own)
MAX_VIEWS = 8                   # the worker's VIEWS
VIEW_COUNT = MAX_VIEWS          # the views painted, of the worker's in their order: all of them
# How much of the start picture is drawn anew. With the Turbo's 8 fixed steps anything from 0.875 up is ALL of it:
# the drawing starts from pure noise and the start picture does nothing; from 0.87 down it starts one step in and
# the start shows.
STRENGTH = 0.9
# A sheet of a model with its own texture starts from it, one step in (with the Turbo anything from 0.87 down to
# 0.75 is that step): 6 steps of 8 instead of 7 (a 2048 sheet 100 -> 89 s, a 1664 one 58 -> 49 s on an RTX 3060),
# its figures on the model's outline as from noise (a robot's 2048 sheet of six: 0.3-3.7 % of a figure outside it,
# 0.4-4.0 % from noise).
SHEET_STRENGTH = 0.85
MIN_PAINT = 0.01                # a view whose mask covers less of the model than this is skipped
MAX_PICTURES = 8                # the prop's own pictures the test may send along (Qwen-Image takes 10 with pictures 1-2)
CALL_TIMEOUT = 10 * 60.0        # one worker command: loading a big model takes the longest
# What a result's stats "albedo" say went onto the model with the albedo add-on: its picture as it is. Results
# made earlier say "painting": Qwen-Image's colour at the albedo's brightness - a painting's highlights are paler
# than what they lie on, so its lighting came back as pale patches, and the views agreed less in colour than their
# albedos do. Those are still composed again the way they were made (_painted_with).
ALBEDO_AS_IS, ALBEDO_IN_PAINTING_COLOUR = "albedo", "painting"
# The stage's words. They name the view: without it Qwen-Image paints the back as a front (the depth map cannot
# tell them apart). "Masked", never "the white mask": told that, it draws a white face mask on a character.
PROMPT = ("Make a 4K high-resolution and highly-detailed final render of the object ({view}). "
          "Strictly follow the {map} for the exact placement reference{masked} do not make any shape deviations.")
# {masked}: said only while the mask is one of the pictures Qwen-Image sees, which the stage never sends: the
# words end "... for the exact placement reference do not make any shape deviations."
MASKED = " and generate only where masked"
# {map}: what picture 1 is, by what it shows (SHOWN): the words name the picture Qwen-Image really gets. Told of a
# normal map, it tends to paint a normal map back.
MAP = {"depth": "depthmap", "normal": "normal map", "clay": "lit model", "texture": "textured model"}
# For every view after the front and the back, while Qwen-Image sees a mask with the earlier views' pictures
# around it (as MASKED: never in the stage).
PROMPT_MATCH = "Seamlessly match the surroundings that are outside the masked area."
# What picture 1 shows of the model (a job's "show"; the stage: depth). "normal", its normal map as the camera sees
# it, shows more of the shape (an eye socket is a grey level or three of the depth map), but Qwen-Image follows it
# no better.
SHOWN = ("depth", "clay", "texture", "normal")
PICTURE_SIZES = (512, 256, 128)  # the longest side the test may blur the prop's pictures to (a job's "pictures")
ALONE = ("front", "back")       # the views painted first, with nothing painted in their sight (the worker's VIEWS)
# Which of the prop's own pictures are the examples, by the side each shows, in order of choice - EXAMPLES_MOST of
# them at most; a picture of any other side (from above, from below) only when it has none of these.
EXAMPLE_SIDES = ("front", "back", "left", "right")
EXAMPLES_MOST = 4
EXAMPLE_LARGE = "2-example.png"         # the example, cut to its figure and as large as the picture lets it
EXAMPLES_SHARED = "3-examples.png"      # the examples after it, together in one picture (the worker's "together")
# How large Qwen-Image's own copies of a sheet's pictures are (the launcher's ref_sides). Left to the launcher they
# are alike, 427 px for a 2048 sheet: a figure of 200 px in the depth map's, too small to paint detail from, while
# the example can be small.
# So the depth map's copy is DEPTH_COPY of its sheet's side - 1280 px of a 2048 sheet; a view as large in the sheet
# as alone in a SIZE picture shows in it at 640 px, and the worker's layout lets none be much smaller - and every
# other picture's is EXAMPLE_COPY. The robot's four-view 2048 sheet sat on the model's outline 0.935 with the
# launcher's copies and 0.957 with a 1152 px depth map (painted outside it 2.4 -> 1.6 %). The price: on an 8 GB
# card's budget the prefix cache no longer fits and the sheet takes 118 s instead of 85, in the same video memory.
DEPTH_COPY = 5 / 8
EXAMPLE_COPY = 512
COPY_STEP = 32                  # a copy's sides are multiples of this (the launcher's REFERENCE_STEP), and so are
                                # the sides the lighting pass takes of an example
# A sheet's side: SIZE and up in SHEET_STEP steps (a cell of the worker's layout grid at SIZE, and the engine's 32),
# to SHEET_MOST or what the card draws. Several views are painted in one picture so that they agree with each
# other: painted one by one, the same surface comes out differently from view to view.
# The price is known: Qwen-Image's own copies of pictures 1 and 2 are what the video memory allows whatever the
# sheet (427 px a side for a 2048 one), so each figure in them is small and it follows the model's own texture
# less closely than in a picture of one view.
SHEET_STEP = 128
SHEET_MOST = 2048
# How a result's views lie in their sheets is the worker's word (its "layout", kept in the result's stats): the
# result is composed again with the same. One that names none was painted on the worker's grid, before results did.
LAID_OUT_BEFORE = "grid"
NOT_THERE = "The 3D model of this prop is missing. Make it again in the 3D stage, then Omni-Texture it."
# A job's "from_model": true has no view painted by Qwen-Image: the 3D model's own texture, as each camera sees it,
# is the painting, for the detail pass after the job to draw finer (omnitexture_detail.py) - the 3D stage's
# texture upscaled or detailed, with the prop's Detail saying which. The result is an Omni-Texture like any other.
FROM_MODEL = "from_model"
NO_KIND = ("Nothing to do: \"Detail\" is set to Original. Pick Upscaled or Detailed on the right first, then press "
           "the button again.")
NO_OWN_TEXTURE = ("This prop's 3D model was made without a texture, so there is none to make finer. Tick the prop "
                  "and press \"Omni-Texture the chosen\" to paint it.")
# A repaint of what the artist masked on the OmniTextured model (the page's mask marker and "Render Masked"):
# Qwen-Image gets the model as the page's camera sees it with the masked surface in magenta, the model's depth map
# from there, and - the example - the prop's own picture of the side that camera looks from most (example_from),
# its lighting taken off (_example_delit);
# it is told retouch_prompt. Nothing else shows it the model's texture: of the same view unmasked, or of a camera near it, it
# painted back what was under the mask. Its picture goes onto the masked surface as it was painted - no lighting
# taken off, no tone matched: it restores a view of the textured model, lit and toned as the model is already -,
# the edge blended in 3D. A job's "retouch": {"mask": the mask's file in the prop's folder (the texture's texels, white: masked),
# "eye", "forward", "up": the camera in the model's own space, "tan": the tangent of half the angle its square
# picture spans, "wide": only when the page's lens is bent (its "Inverse perspective": half the picture's side at
# depth z is wide + tan * z, tan then 0 or below as well - the worker's BentLens), "words": the artist's own about
# what is masked, only when they gave some (the page's box beside the mask), "smooth": true when that box's "No
# Facets" is on - the depth map is then blurred until the model's facets are gone from it (the worker's
# smooth_depth), so that Qwen-Image paints rounded what the model has in flat faces}. The result is a new ot_NNN
# folder beside the one it was made from, with what Qwen-Image was
# given and answered in its retouch folder, and joins the prop's "steps": the results Ctrl+Z and Ctrl+Y walk
# through (ProjectStore.omnitexture_step).
# The words (retouch_prompt): what to do, then the artist's own about it, then what the pictures are for.
RETOUCH_ASK = "restore the magenta-masked region."
RETOUCH_REFERENCE = "Use the depthmap and the example image as reference"
WORDS_MOST = 400
# The worker's pictures in the order Qwen-Image gets them, as its "look" names them -> their files in the result's
# retouch folder; the example follows them. The viewport first, the picture the words speak of: with the depth map
# first (the stage's own order) a patch of one colour is left where the mask was far more often.
RETOUCH_PICTURES = (("viewport", "1-viewport.png"), ("depth", "2-depth.png"))
# A repaint is drawn anew where the view is masked, from noise alone, and held to the view everywhere else (the
# engine's own mask: the worker's look_redrawn.png, kept as REDRAWN). Drawn free from the view, the model may give
# back its example picture in place of the view.
REDRAWN = "redrawn.png"
RETOUCH_STRENGTH = 1.0
EXAMPLE_MIRRORED = "3-example-mirrored.png"     # the example as given when the camera looks from behind it (behind)
# The example is the prop's own picture, lit as it was drawn, while the view it helps to restore is flat. So its
# lighting is taken off first, once per picture: kept in the prop's omnitexture/EXAMPLES for the repaints to come.
EXAMPLES = f"{FOLDER}/examples"
# The prop's views Images slices out of a sheet, each cut out once into a picture of its own (slice_file).
SLICES = f"{FOLDER}/slices"
# A retouch's camera, as the page sends it and the worker takes it ("wide": a bent lens alone has it).
CAMERA = ("eye", "forward", "up", "tan", "wide")
# Where the camera of each of the Images stage's views looks, in the 3D model's own space: the model faces +z, and
# "left" is the prop's own left side, seen from +x (the worker's cameras: front right, at +60 degrees, is on +x).
SIDE_FORWARD = {"front": (0.0, 0.0, -1.0), "back": (0.0, 0.0, 1.0), "left": (-1.0, 0.0, 0.0), "right": (1.0, 0.0, 0.0)}
# The worker's "left" says how much of the mask's shape a repaint's picture still has (such a patch of one colour
# where the magenta was: restored pictures read up to 10, patches from 25). The picture goes onto the model as it
# came, never drawn again; past MASK_LEFT the artist is told.
MASK_LEFT = 12.0
MASK_LEFT_WARNING = ("Qwen-Image kept the shape of your mask in its picture, so that part may look like a patch. "
                     "Press Ctrl+Z and render it again, or mask a little more around it.")
# The prop keeps a record of each repaint its models hold (omnitexture.repaints: projects.repaint_record): the
# model it made, the model it went onto ("under") and how many times as far as a seam its edge fades (the page's
# slider: refade), and "hidden" while the artist hides it (the page's eye on its picture). A model is the result
# its repaints lie on - the job's, or one made again from it (omnitexture.bases): composed from fewer of its views
# (a view taken off), or the 3D model's own texture while the artist hides the views (show_views) - and those
# repaints (parts_of). The records the kept steps' models are made of are kept (records_after), the others go.
MAX_FADE = 8.0                  # the page's slider ends there, and the worker's fades (tests hold the three together)
FADE_IDLE = 120.0               # s the kept worker stays loaded after a change, for the next one (RAM: 1-2 GB)
READY_MIN_RAM_MB = 4096         # free RAM it takes to start that worker ahead of a change (make_ready), for a 2048
READY_HOLDS_MB = 450            # texture; of it, what grows with the texels (ram_needed: its peak 0.6 GB, 1.9 at 4096)
KEEP_MIN_RAM_MB = 2048          # free RAM under which a repaint's worker is not kept for the next one (0.3-0.9 GB)
NO_FADE = ("That repaint cannot be faded again: the model it was painted onto is no longer kept. Mask the place "
           "and render it again.")
NO_HIDE = "That repaint cannot be hidden or shown again: the model it was painted onto is no longer kept."
NO_VIEWS = "The painted views cannot be hidden or shown again: {why}."
HIDDEN_VIEWS = "The painted views are hidden. Show them again first (click the middle of one), then take one off."
# A picture taken off the model shown (the page's × on a painted view or a repaint: take_off).
GONE = "That picture is no longer on the model shown. Reload the page and try again."
ONE_VIEW = ("This is the only view on the model, so it stays. To keep the 3D model's own texture, leave the prop "
            "unchosen.")
NOT_UNDER = "That repaint cannot be taken off: the model it was painted onto is no longer kept."
LATER_GONE = "That picture cannot be taken off: a repaint on the model can no longer be put on again."
NO_RECOMPOSE = "That view cannot be taken off: {why}. Omni-Texture the prop again instead."
MAX_STEPS = 12                  # the results kept for Ctrl+Z (each a 3D model's file)
# The detail pass (omnitexture_detail.py): a picture made larger is kept beside the one it was made from, under its
# kind's name (<kind>.png), DETAIL_SCALE times its sides (the detail worker's SCALE).
DETAIL_SCALE = 2
# A job's worker keeps its plan beside the model of a prop that asks for detail (its "keep_plan"): the pass's worker
# takes it and puts the larger pictures on without looking through a camera again. Gone once the pass has used it.
PLAN = "plan.npz"
NO_DETAIL = "The painted views are hidden, so there is nothing to make larger. Show them again first."
# Less than this share of the masked texels in the camera's sight (the rest hidden, turned away or off the picture):
# the artist is told, for those stay as they were.
OUT_OF_SIGHT = 0.5
OUT_OF_SIGHT_WARNING = ("Most of what you masked was not in sight from there, so it stayed as it was. Turn the view "
                        "to it, mask it and render again.")
NO_RESULT = "This prop has nothing to repaint yet. Reload the page and mask it again."
NOT_KEPT = ("The new Omni-Texture was painted, but what you had painted again on this prop could not be put onto "
            "it ({why}). The prop is as it was, repaints and all: Omni-Texture it again.")
LEFT_BEHIND = ("{count} of the repaints made on this prop before are not on its new Omni-Texture: their pictures "
               "were no longer kept.")
BAD_RETOUCH = "The repaint's request is incomplete (its mask or its camera is missing). Reload the page and try again."
FINISHING = "Writing the textured 3D model…"
SPARE_SECONDS = 180.0           # a worker started for the job's next prop, not taken this long after its prop's
                                # turn came, is stopped
SPARE_MIN_RAM_MB = 2560         # free RAM it takes to start one, for a 2048 texture; of it, what grows with the
SPARE_HOLDS_MB = 850            # texels (ram_needed: a worker's peak while it plans is 1.1 GB, 3.6 GB at 4096)


class Worker:
    """omnitexture_worker.py in the imesh venv, one command at a time (blocking: call it in a thread). A thread of its
    own reads its console (_read): its log lines go to the hub's log as they come, its answers to the command that
    waits for them, which watches the worker meanwhile (_call)."""
    venv = paths.IMESH                  # the launchers' program `script`, run in this venv
    script = "omnitexture_worker.py"
    does = "paints the texture"         # "the program that ...", in the words an error gives the artist
    uses_gpu = False                    # (the watch's proof of its work on the card: toolwatch.Silence)

    def __init__(self) -> None:
        try:
            env = {**paths.clean_env(self.venv), "PYTHONFAULTHANDLER": "1"}     # (its last words when it dies)
            self.proc = procman.spawn_in_job(self.argv(), paths.LAUNCHERS, env,
                                             getattr(subprocess, "CREATE_NO_WINDOW", 0), stdin=subprocess.PIPE)
        except OSError as e:
            raise StageError(f"Spellcast3D could not start the program that {self.does} ({e}). Run "
                             f"tools/{paths.UPDATER}, or download Spellcast3D again.") from e
        self._one = threading.Lock()            # a command and its answer: never two threads' at once
        self.interpreter = procman.Interpreter(self.proc)
        # Its silence watch, for its life: looked at by the command that waits (_call), one at a time
        self.clock = toolwatch.Silence(needs_card=self.uses_gpu)
        self._answers: queue.Queue[dict[str, Any] | None] = queue.Queue()      # None: its console ended
        self._lines: collections.deque[str] = collections.deque(maxlen=200)    # its last log lines (_read)
        self._fatal: toolwatch.FatalLines | None = None                         # the last fatal line among them
        threading.Thread(target=self._read, name=f"{self.script}-output", daemon=True).start()

    def argv(self) -> list[str]:
        return [str(paths.venv_python(self.venv)), str(paths.LAUNCHERS / self.script)]

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._one:
            return self._call(request)

    def _read(self) -> None:
        assert self.proc.stdout is not None
        try:
            for raw in self.proc.stdout:                 # its answers, and its log (stderr) between them
                line = raw.decode("utf-8", "replace").rstrip()
                try:
                    answer = json.loads(line) if line.startswith("{") else None
                except ValueError:
                    answer = None
                if isinstance(answer, dict) and {"ok", "error"} & answer.keys():
                    self._answers.put(answer)
                elif line:
                    log.info("%s: %s", self.script, line)
                    self._lines.append(line)
                    self._fatal = toolwatch.FatalLines.seen(self._fatal, line)
        except (OSError, ValueError):
            pass
        finally:
            self._answers.put(None)

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        """The command's answer. The worker is stopped, and StageError raised, when it takes longer than CALL_TIMEOUT,
        when it dies (procman.Interpreter: once faulthandler's stacks are in the log, its own words for it) or ends,
        or when it shows no sign of life for toolwatch.SILENCE_LIMIT seconds."""
        assert self.proc.stdin is not None
        began = time.monotonic()
        self.clock.look(False, None, began)              # (its silence counts from this command)
        self._lines.clear()                              # (its words for an end are this command's)
        self._fatal = None
        quoted = True                                    # an end is said in its own words (not after a timeout)
        card_idle_noted = False
        next_look = began + toolwatch.SAMPLE_INTERVAL
        try:
            self.proc.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except OSError:
            pass                                         # (it ended: its console says so)
        while True:
            try:
                answer = self._answers.get(timeout=procman.EXIT_POLL_INTERVAL)
            except queue.Empty:
                answer = {}
            if answer is None:                           # its console ended
                self._answers.put(None)                  # (for any command after this one)
                break
            if "error" in answer:
                log.log(logging.INFO if answer.get("kind") == "user" else logging.ERROR,
                        "%s: %s", self.script, answer["error"])
                raise StageError(str(answer["error"]))
            if answer:
                return answer
            now = time.monotonic()
            if self.interpreter.dying(self._fatal):
                time.sleep(procman.STACKS_WAIT)          # (its stacks into the log)
                break
            if now - began > CALL_TIMEOUT:
                quoted = False
                break
            if toolwatch.SUPPORTED and now >= next_look:
                next_look = now + toolwatch.SAMPLE_INTERVAL
                pid = self.proc.pid
                silent = self.clock.look(True, toolwatch.signs([pid, *procman.descendants(pid)]), now)
                toolwatch.trace(self.script, silent, self.clock)
                idle, cpu = self.clock.card_idle(now)
                if idle >= toolwatch.SILENCE_LIMIT and silent < toolwatch.SILENCE_LIMIT and not card_idle_noted:
                    card_idle_noted = True          # (procman._look: the same for the tools)
                    self._evidence(f"used no time on the graphics card for {idle:.0f} s while Spellcast3D waited for "
                                   f"it, its processor {cpu:.0f} s; it was NOT stopped")
                if silent >= toolwatch.SILENCE_LIMIT:
                    self._evidence(f"showed no sign of life for {silent:.0f} s while Spellcast3D waited for it")
                    self.stop()
                    raise StageError(f"{toolwatch.silent_words(f'The program that {self.does}', silent)}. Try again; "
                                     "the details are in code/logs/hub.log.")
        self.stop()
        block = procman.error_block(list(self._lines)) if quoted else []
        how = f"with an error ({block[0]})" if block else "unexpectedly"
        raise StageError(f"The program that {self.does} stopped {how}. Try again; the details are in "
                         "code/logs/hub.log.")

    def _evidence(self, why: str) -> None:
        toolwatch.keep_evidence(self.script, why, self.clock, self.interpreter.found(), paths.LOGS,
                                Path(self.script).stem)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def stop(self) -> None:
        try:
            if self.alive():
                procman.kill_tree(self.proc.pid)
        except OSError:
            pass


class _Line:
    """A worker's commands asked ahead of their answers: each begins when those asked before it are done (the
    worker takes one at a time), so they run in the order they were asked in. The first that fails breaks the
    line (`failed`): those asked after it fail the same way, unrun - what they build on is not there. One asked
    `apart` neither breaks it nor is anything built on: its failure is its asker's alone."""

    def __init__(self, worker: Worker) -> None:
        self.worker = worker
        self.failed: BaseException | None = None
        self._asked: list[asyncio.Future[dict[str, Any]]] = []

    def ask(self, request: dict[str, Any], apart: bool = False) -> asyncio.Future[dict[str, Any]]:
        before = self._asked[-1] if self._asked else None

        async def turn() -> dict[str, Any]:
            if before is not None:
                await asyncio.wait({before})
            if self.failed is not None:
                raise self.failed
            try:
                return await asyncio.to_thread(self.worker.call, request)
            except Exception as exc:
                if not apart and self.failed is None:
                    self.failed = exc
                raise

        answer = asyncio.ensure_future(turn())
        answer.add_done_callback(_quiet)        # (an error nobody waits for yet shows at check, or to who does)
        self._asked.append(answer)
        return answer

    def then(self, asked: asyncio.Future[dict[str, Any]],
             made: Callable[[dict[str, Any]], dict[str, Any]]) -> asyncio.Future[dict[str, Any]]:
        """`asked`'s answer as `made` shapes it."""
        async def shaped() -> dict[str, Any]:
            return made(await asked)

        answer = asyncio.ensure_future(shaped())
        answer.add_done_callback(_quiet)
        return answer

    def check(self) -> None:
        """Raises what broke the line, if anything has."""
        if self.failed is not None:
            raise self.failed

    def drop(self) -> None:
        """Nothing asked is wanted any more (the run failed or was cancelled): what has not begun never does."""
        for answer in self._asked:
            answer.cancel()

    async def call(self, request: dict[str, Any]) -> dict[str, Any]:
        """A command asked and its answer waited for."""
        return await self.ask(request)


@dataclasses.dataclass
class Spare:
    """A worker started for the job's next prop while this one's last view is painted, its load command under way
    (`loading`). That prop's run takes it when it asks for the same load of the same 3D model (signature)."""
    worker: Worker
    request: dict[str, Any]
    signature: tuple[int, int]
    loading: asyncio.Future[dict[str, Any]]
    timer: asyncio.TimerHandle | None = None


_spare: Spare | None = None                 # one job runs at a time: at most one worker waits for its prop
_stopping: set[asyncio.Future[Any]] = set()   # the stops under way (a reference keeps each running)


def _take_spare() -> Spare | None:
    global _spare
    spare, _spare = _spare, None
    if spare is not None and spare.timer is not None:
        spare.timer.cancel()
    return spare


def _stop_spare(spare: Spare | None) -> None:
    """Stop a spare's worker in the background (its load call then ends with an error nobody reads)."""
    if spare is None:
        return
    if spare.timer is not None:
        spare.timer.cancel()
    stop = asyncio.ensure_future(asyncio.to_thread(spare.worker.stop))
    _stopping.add(stop)
    stop.add_done_callback(_stopping.discard)


def _arm_spare(seconds: float | None = None) -> None:
    """The waiting spare, if any, is stopped `seconds` (SPARE_SECONDS) from now unless a run takes it first."""
    if _spare is None:
        return
    if _spare.timer is not None:
        _spare.timer.cancel()
    _spare.timer = asyncio.get_running_loop().call_later(SPARE_SECONDS if seconds is None else seconds,
                                                         _expire_spare, _spare)


def _expire_spare(spare: Spare) -> None:
    global _spare
    if _spare is spare:
        _spare = None
        log.info("Omni-Texture: the worker started for the next prop was not needed; stopped")
        _stop_spare(spare)


def _quiet(future: asyncio.Future[Any]) -> None:
    if not future.cancelled():
        future.exception()                  # read: an error shows to the run that takes the spare


def _picture_width(start: bytes) -> int | None:
    """The width of a PNG or WebP picture, from its first 32 bytes."""
    if start[:8] == b"\x89PNG\r\n\x1a\n":
        return int(struct.unpack_from(">I", start, 16)[0])
    if start[:4] == b"RIFF" and start[8:12] == b"WEBP" and len(start) >= 30:
        kind = start[12:16]
        if kind == b"VP8 ":                                     # with loss: 14 bits after the frame's start code
            return int(struct.unpack_from("<H", start, 26)[0]) & 0x3FFF
        if kind == b"VP8L":                                     # without: the width less one, 14 bits
            return (int(struct.unpack_from("<I", start, 21)[0]) & 0x3FFF) + 1
        if kind == b"VP8X":                                     # with an alpha chunk: the canvas's, less one
            return int.from_bytes(start[24:27], "little") + 1
    return None


def texture_side(glb: Path) -> int | None:
    """The side of a 3D model's texture: the width of the first picture in the GLB (the base colour in every model a
    stage writes), read from the file's headers alone, or None when it cannot be told."""
    try:
        with open(glb, "rb") as f:
            head = f.read(20)
            if head[:4] != b"glTF" or head[16:20] != b"JSON":
                return None
            length = int(struct.unpack_from("<I", head, 12)[0])
            gltf = json.loads(f.read(length))
            view = gltf["bufferViews"][gltf["images"][0]["bufferView"]]
            f.seek(20 + length + 8 + int(view.get("byteOffset", 0)))
            return _picture_width(f.read(32))
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error):
        return None


def ram_needed(base_mb: int, holds_mb: int, glb: Path) -> int:
    """The free RAM (MB) it takes to start a worker for the model `glb`: `base_mb` for a 2048 texture, of which
    `holds_mb` are what the worker holds per 2048 x 2048 texels - that part grows with the texture's texels (four
    times as much at 4096)."""
    side = texture_side(glb) or 2048
    return base_mb + round(holds_mb * max(0.0, (side / 2048) ** 2 - 1))


def detail_asked(params: Mapping[str, Any] | None) -> str | None:
    """The kind of detail a prop's settings ask for (omnitexture_detail.py), or None: as Qwen-Image paints it."""
    kind = (params or {}).get("detail")
    return kind if isinstance(kind, str) and kind in projects.OMNITEXTURE_DETAILS[1:] else None


def detail_here(params: Mapping[str, Any] | None) -> str | None:
    """The kind of detail the pass after the job gives the prop: the one its settings ask for, where that kind's
    network is on this PC (omnitexture_detail.available); else None."""
    from . import omnitexture_detail            # (it imports this module)

    kind = detail_asked(params)
    return kind if kind and omnitexture_detail.available(kind) else None


def detail_boldness(params: Mapping[str, Any] | None) -> float:
    """How freely the "detailed" kind redraws a prop's views: its settings' detail_boldness, 0 ..
    projects.OMNITEXTURE_BOLDEST (projects.OMNITEXTURE_BOLDNESS unless set)."""
    bold = (params or {}).get("detail_boldness")
    if not isinstance(bold, (int, float)) or isinstance(bold, bool):
        return projects.OMNITEXTURE_BOLDNESS
    return min(projects.OMNITEXTURE_BOLDEST, max(0.0, float(bold)))


def view_count(params: Mapping[str, Any] | None) -> int:
    """The views a job paints: its "views" (the settings' Omni-Texture test), else VIEW_COUNT."""
    try:
        asked = int((params or {}).get("views") or VIEW_COUNT)
    except (TypeError, ValueError):
        asked = VIEW_COUNT
    return max(1, min(MAX_VIEWS, asked))


def sheet_sides(params: Mapping[str, Any] | None, most: int | None) -> list[int] | None:
    """The sides a sheet of several views may have: SIZE and up in SHEET_STEP steps, to SHEET_MOST or a job's
    "sheet_side", and no larger than the largest picture the card draws (`most`: Qwen-Image's own word, its health
    "sheet_side"; unknown: SIZE alone). A job's "together": false has every view painted alone in its picture
    (None). Both params are the settings' Omni-Texture test's."""
    if (params or {}).get("together") is False:
        return None
    try:
        top = min(int((params or {}).get("sheet_side") or SHEET_MOST), int(most or SIZE), SHEET_MOST)
    except (TypeError, ValueError):
        top = SIZE
    return list(range(SIZE, max(SIZE, top) + 1, SHEET_STEP))


def _load(src: Path, work: Path, views: int, together: list[int] | None = None,
          layout: str | None = None, show: str | None = None) -> dict[str, Any]:
    """The worker's "load". layout: how the views lie in their sheets (None: the worker's own, for a new painting);
    show: what picture 1 of the pictures asked for after it shows (a job's; None: none are asked for) - depth maps
    are made from the load on, so the first picture does not wait for them."""
    load = {"cmd": "load", "glb": str(src), "work": str(work / "views"), "size": SIZE, "views": views}
    if together:
        load["together"] = together
    if layout:
        load["layout"] = layout
    if show == SHOWN[0]:
        load["depth"] = True
    return load


async def _start_spare(ctx: StageContext, views: int, together: list[int] | None, show: str,
                       after: asyncio.Future[Any] | None = None) -> None:
    """A worker for the job's next prop (ctx.upcoming), loading its 3D model while this prop's last view is painted
    (views, together, show: as this prop's, _load): its run takes it (_take_spare). Not without the RAM free for
    two workers at once; never raises.
    after: what this prop's own worker answers once its plan is made (a mask): the next one starts then - two
    workers planning at once are both at their peak of memory, which the RAM asked for does not count on."""
    global _spare
    if after is not None:
        await asyncio.wait({after})
        if after.cancelled() or after.exception() is not None:
            return
    if ctx.upcoming is None or ctx.cancelled():
        return
    try:
        upcoming = await ctx.upcoming()
        if upcoming is None:
            return
        prop, prop_dir = upcoming
        mesh_rel = (prop.get("mesh") or {}).get("glb")
        src = prop_dir / mesh_rel if mesh_rel else None
        if src is None or not src.is_file():
            return
        free = free_ram_mb()
        if free is not None and free < ram_needed(SPARE_MIN_RAM_MB, SPARE_HOLDS_MB, src):
            log.info("Omni-Texture: the next prop's 3D model is read at its turn (%d MB of RAM free)", free)
            return
        work = _next_folder(prop_dir / FOLDER)
        work = work.with_name(work.name + ".tmp")

        def prepare() -> None:              # as run() would: what an interrupted job left goes
            shutil.rmtree(work, ignore_errors=True)
            (work / "views").mkdir(parents=True)

        await asyncio.to_thread(prepare)
        if ctx.cancelled():                 # the job ends: nobody would take it
            return
        worker = await asyncio.to_thread(Worker)
    except Exception as exc:                # (the next prop's run reads its 3D model itself)
        log.info("Omni-Texture: the next prop's 3D model is read at its turn (%s)", exc)
        return
    request = _load(src, work, views, together, show=show)      # (one job: its props are painted alike)
    log.info("Omni-Texture: the next prop's 3D model is read now, while this prop's last view is painted (%s MB of "
             "RAM free)", free)
    loading = asyncio.ensure_future(asyncio.to_thread(worker.call, request))
    loading.add_done_callback(_quiet)
    old, _spare = _spare, Spare(worker, request, _signature(src), loading)
    _stop_spare(old)
    # Until this prop lets go of Qwen-Image (run's release() starts the SPARE_SECONDS), as long as its last picture
    # and albedo may take: a run that never gets that far still stops it.
    from .qwen import ALBEDO_TIMEOUT, IMAGE_TIMEOUT
    _arm_spare(IMAGE_TIMEOUT + ALBEDO_TIMEOUT + SPARE_SECONDS)


def own_views(ctx: StageContext, prop: Mapping[str, Any]) -> list[tuple[str, Path]]:
    """The pictures Omni-Texture goes by for the prop, each with the side it shows (pictures_of)."""
    return pictures_of(ctx.prop_dir, prop)


def pictures_of(prop_dir: Path, prop: Mapping[str, Any]) -> list[tuple[str, Path]]:
    """The pictures Omni-Texture is shown of the prop, each with the side it shows (sided_pictures): a slice as its
    cut-out copy (slice_file, made by the job: cut_slices)."""
    return [(side, slice_file(prop_dir, path, rect) if rect else path)
            for side, path, rect in sided_pictures(prop_dir, prop)]


def sided_pictures(prop_dir: Path, prop: Mapping[str, Any]) -> list[tuple[str, Path, list[int] | None]]:
    """The prop's own pictures, each with the side it shows and the part of it that shows that side (made_from),
    with a picture the artist gave Omni-Texture of a side (projects.give_omnitexture_example) in the place of the
    prop's own of that side, or after them when it has none of it: a model of the artist's own has pictures to go by
    this way, and a prop's own can be swapped for a better one."""
    given = {side: prop_dir / path for side, path in projects.omnitexture_given(prop).items()
             if (prop_dir / path).is_file()}
    own = [(side, given.pop(side), None) if side in given else (side, path, rect)
           for side, path, rect in made_from(prop_dir, prop)]
    return [*own, *((side, path, None) for side, path in given.items())]


def made_from(prop_dir: Path, prop: Mapping[str, Any]) -> list[tuple[str, Path, list[int] | None]]:
    """The prop's own pictures, each with the side it shows and the part of the picture that shows it ([x, y, w, h]
    in its pixels; None: all of it): the one picture its 3D model was made from, its front; else the views it was
    made from (mesh/views/<n>_<side>.png - never those an earlier model left there), and where it was made from the
    front view alone of the views the prop has now (projects.front_only) the prop's other views, as Images has them;
    else the pictures of its views (a model of the artist's own has no mesh/views), else its chosen picture."""
    images = prop.get("images") or {}
    alone = projects.made_from_one_picture(dict(prop))
    saw = [] if alone else [(path.stem.partition("_")[2], path, None)
                            for path in sorted((prop_dir / "mesh" / "views").glob("*.png"))]
    if projects.front_only(dict(prop)):     # (it saw the front alone)
        front = [view for view in saw if view[0] == "front"][:1]
        rest = [(str(v["view"]), prop_dir / v["src"], v.get("rect")) for v in projects.effective_views(images)
                if not (front and v.get("view") == "front") and isinstance(v.get("src"), str)]
        return [*front, *(view for view in rest if view[1].is_file())]
    if saw:
        return saw
    chosen = alone or images.get("chosen")
    listed = [] if alone else [(str(v.get("view") or ""), v.get("src")) for v in images.get("views") or []
                               if isinstance(v, dict)]
    if chosen not in [src for _side, src in listed]:     # the views count only while the chosen picture is one of theirs
        listed = [("front", chosen)]
    first: dict[str, str] = {}              # a picture sliced into several views counts once, as its first
    for side, src in listed:
        if isinstance(src, str) and src:
            first.setdefault(src, side)
    return [(side, path, None) for src, side in first.items() if (path := prop_dir / src).is_file()]


def slice_file(prop_dir: Path, picture: Path, rect: list[int]) -> Path:
    """Where the part `rect` of the prop's picture is kept cut out (SLICES): one file per picture and part."""
    return prop_dir / SLICES / f"{picture.stem}-{'_'.join(str(int(n)) for n in rect)}.png"


async def cut_slices(line: _Line, prop_dir: Path, prop: Mapping[str, Any]) -> None:
    """The cut-out copies pictures_of names for the prop's slices, made by the worker where there is none yet or the
    picture was written since."""
    for _side, path, rect in sided_pictures(prop_dir, prop):
        out = slice_file(prop_dir, path, rect) if rect else None
        if out is not None and not (out.is_file() and out.stat().st_mtime_ns >= path.stat().st_mtime_ns):
            await line.call({"cmd": "cut", "picture": str(path.resolve()), "rect": list(rect), "out": str(out)})


def examples_shown(prop_dir: Path, prop: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What the page's four slots show: the pictures the next painting goes by, one a side at most, each
    {"side", "path": in the prop's folder, "given": the artist gave it (else it is the prop's own)}, and "rect":
    the part of it that shows the side, where that is a slice of it."""
    given = projects.omnitexture_given(prop)
    shown: dict[str, dict[str, Any]] = {}
    for side, path, rect in sided_pictures(prop_dir, prop):
        rel = path.relative_to(prop_dir).as_posix()
        if side in projects.OMNITEXTURE_SIDES:
            shown.setdefault(side, {"side": side, "path": rel, "given": given.get(side) == rel,
                                    **({"rect": list(rect)} if rect else {})})
    return [shown[side] for side in projects.OMNITEXTURE_SIDES if side in shown]


def references(ctx: StageContext, prop: Mapping[str, Any]) -> list[Path]:
    """The prop's own pictures (own_views), as many as Qwen-Image takes."""
    return [path for _side, path in own_views(ctx, prop)][:MAX_PICTURES]


def examples_of(ctx: StageContext, prop: Mapping[str, Any], most: int = EXAMPLES_MOST) -> list[tuple[str, Path]]:
    """The prop's own pictures Qwen-Image is shown as pictures 2 and on, each with its side: of the sides in
    EXAMPLE_SIDES, in that order, `most` of them at most; of a prop with a picture of none of those sides, the first
    it has; none for a prop without pictures."""
    views = own_views(ctx, prop)
    sided = sorted((view for view in views if view[0] in EXAMPLE_SIDES), key=lambda view: EXAMPLE_SIDES.index(view[0]))
    return (sided or views[:1])[:max(1, most)]


def examples_asked(params: Mapping[str, Any] | None) -> int:
    """How many examples a job shows: its "examples" (the settings' Omni-Texture test), else EXAMPLES_MOST."""
    try:
        asked = int((params or {}).get("examples") or 0)
    except (TypeError, ValueError):
        return EXAMPLES_MOST
    return asked if 1 <= asked <= EXAMPLES_MOST else EXAMPLES_MOST


def example_of(ctx: StageContext, prop: Mapping[str, Any]) -> tuple[str, Path] | None:
    """The prop's own picture a repaint falls back on, with its side: the first of examples_of; None for a prop
    without pictures."""
    return next(iter(examples_of(ctx, prop, 1)), None)


def example_from(ctx: StageContext, prop: Mapping[str, Any], forward: list[float]) -> tuple[str, Path] | None:
    """The prop's own picture a repaint is shown, with its side: of the side the page's camera (looking along
    `forward`, in the model's space) looks from most, among those the prop has pictures of (the largest dot product
    with the front, back, left and right directions): the front says little about a part masked from behind. The
    stage's choice (example_of) when none of its pictures shows one of these sides."""
    views = [view for view in own_views(ctx, prop) if view[0] in SIDE_FORWARD]
    if not views:
        return example_of(ctx, prop)
    return max(views, key=lambda view: sum(a * b for a, b in zip(SIDE_FORWARD[view[0]], forward)))


def behind(side: str | None, forward: list[float]) -> bool:
    """The camera, looking along `forward`, is on the far side of the prop from where its picture of `side` was
    taken: it sees the prop facing the other way, as that picture mirrored shows it."""
    towards = SIDE_FORWARD.get(side or "")
    return towards is not None and sum(a * b for a, b in zip(towards, forward)) < 0


def _next_folder(root: Path) -> Path:
    numbers = [int(m.group(1)) for p in root.glob("ot_*") if (m := re.fullmatch(r"ot_(\d+)", p.name))]
    return root / f"ot_{max(numbers, default=0) + 1:03d}"


def model_of(prop: Mapping[str, Any]) -> str:
    """The prop's Qwen-Image model when it is one that draws from a start picture here (else the Turbo)."""
    chosen = ((prop.get("images") or {}).get("settings") or {}).get("qwen_model")
    return chosen if chosen == "full" else "turbo"


def _record(body: Mapping[str, Any], folder: Path, prop_dir: Path) -> dict[str, Any]:
    """request.json: the request as sent, its pictures named as they lie in `folder` (the render and the mask)
    or in the prop's folder (its own pictures), in the order the prompt numbers them."""
    def name(path: str) -> str:
        p = Path(path)
        for root, prefix in ((folder, ""), (prop_dir, "prop: ")):
            try:
                return prefix + p.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
        return p.name

    record = {key: value for key, value in body.items() if key not in ("ref_images", "init_image", "mask_image",
                                                                          "out_dir", "preview")}
    record["pictures"] = [f"picture {i}: {name(p)}" for i, p in enumerate(body["ref_images"], 1)]
    record["start_image"] = name(body["init_image"])
    if body.get("mask_image"):
        record["redrawn"] = name(body["mask_image"])
    record["answer"] = "answer.png"
    return record


def viewed_from(name: str) -> str:
    """How the words name a view: the user's three phrases - the front, the back, and the side for the cameras
    between them - and from above / below for the two slanted ones."""
    if name in ALONE:
        return f"viewed from the {name}"
    return {"top": "viewed from above", "bottom": "viewed from below"}.get(name, "viewed from the side")


def viewed_from_all(names: list[str]) -> str:
    """How the words name a sheet's views (in reading order): "viewed from the front, from the back and from the
    sides" - each phrase once, the side cameras together as "the sides"."""
    sides = sum(viewed_from(name) == "viewed from the side" for name in names)
    said = list(dict.fromkeys(viewed_from(name)[len("viewed "):] for name in names))
    if sides > 1:
        said = ["from the sides" if phrase == "from the side" else phrase for phrase in said]
    return "viewed " + (said[0] if len(said) == 1 else f"{', '.join(said[:-1])} and {said[-1]}")


def words(view: Mapping[str, Any] | list[Mapping[str, Any]], custom: str | None = None,
          mask_seen: bool = False, show: str = SHOWN[0]) -> str:
    """What Qwen-Image is told for a view, or for a sheet's views (a list, in reading order): the stage's words
    (PROMPT), or the job's own (`custom`), with the view named and picture 1 by what it shows (`show`: MAP);
    MASKED, and PROMPT_MATCH but for the front and the back, only when `mask_seen` (the mask is one of the pictures
    it gets)."""
    views = [view] if isinstance(view, Mapping) else list(view)
    names = [str(v.get("name") or "") for v in views]
    text = custom or (f"{PROMPT} {PROMPT_MATCH}" if mask_seen and not set(names) <= set(ALONE) else PROMPT)
    text = text.replace("{masked}", MASKED if mask_seen else "").replace("{map}", MAP.get(show, MAP[SHOWN[0]]))
    sides = [str(v.get("side") or "") for v in views]
    return text.replace("{view}", viewed_from_all(names)).replace("{side}", ", ".join(sides))


def shown(params: Mapping[str, Any] | None) -> str:
    """What picture 1 shows inside the mask: a job's "show" (the settings' Omni-Texture test), else the depth map."""
    asked = (params or {}).get("show")
    return asked if asked in SHOWN else SHOWN[0]


def own_pictures(params: Mapping[str, Any] | None) -> tuple[bool, int | None]:
    """Whether a job sends the prop's other pictures after picture 2, and the longest side they are blurred to: its
    "pictures" (the settings' Omni-Texture test) - "full" (as they are) or one of PICTURE_SIZES; else none are sent
    (the stage)."""
    asked = (params or {}).get("pictures")
    if asked == "full":
        return True, None
    try:
        side = int(asked or 0)
    except (TypeError, ValueError):
        return False, None
    return (True, side) if side in PICTURE_SIZES else (False, None)


def copy_sides(view: Mapping[str, Any], pictures: int) -> list[int] | None:
    """The side of Qwen-Image's own copy of each of a sheet's `pictures`: the depth map's DEPTH_COPY of the sheet's
    side, the others' EXAMPLE_COPY. None for a view alone: the launcher's own copies are larger."""
    if len(view.get("views") or []) < 2:
        return None
    depth = math.ceil(int(view["size"]) * DEPTH_COPY / COPY_STEP) * COPY_STEP
    return [depth, *[EXAMPLE_COPY] * (pictures - 1)]


def _body(prompt: str, pictures: list[str], start: str, size: int, out_dir: Path, model: str, seed: int,
          preview: bool, strength: float, sides: list[int] | None = None, redrawn: str | None = None) -> dict[str, Any]:
    """What Qwen-Image is asked for one picture of `size` px a side: the words, the pictures in the order it gets
    them (sides: how large its own copy of each is; None: the launcher's choice), and the one it starts from.
    redrawn: a picture, white where it draws anew - held to the start picture elsewhere; None: it paints the whole
    picture, the worker picks what goes onto the model (a view, a sheet)."""
    return {**({"mask_image": redrawn} if redrawn else {}),
            "prompt": prompt, "negative_prompt": "",
            "width": size, "height": size,
            "model": model, "steps": 25 if model == "full" else 8, "cfg_scale": 1.0, "sampler": "euler",
            "seed": seed, "batch_count": 1, "transparent": False, "first_block_cache": None,
            "ref_images": pictures, "ref_sides": sides,
            "init_image": start, "strength": strength,
            "out_dir": str(out_dir.resolve()), "preview": preview,
            # every picture's start is new, so its prefix never comes back: the engine frees it after the
            # drawing instead of keeping it (the decode and the albedo pass then have its room)
            "keep_prefix": False}


def _request(view: Mapping[str, Any], refs: list[Path], out_dir: Path, model: str, seed: int,
             preview: bool, strength: float | None = None, prompt: str | None = None,
             show: str = SHOWN[0], example: Path | None = None, own_texture: bool = False) -> dict[str, Any]:
    """The request for one picture: `view` holds its render (showing `show`), model and mask, and for a sheet its
    "size" and the "views" in it. example: picture 2 (None: the view's textured model); refs: the pictures after
    it. own_texture: the 3D model has a texture of its own (projects.mesh_textured). strength: a job's own; None:
    the stage's - a sheet of several views of such a model from that model at SHEET_STRENGTH, any other picture
    from noise at STRENGTH (its render the start picture in name alone)."""
    pictures = [view["render"], *(str(p.resolve()) for p in (example, *refs) if p is not None)]
    if example is None:
        pictures.insert(1, view["model"])
    from_texture = own_texture and len(view.get("views") or []) > 1
    return _body(words(view.get("views") or view, prompt, view.get("mask") in pictures, show), pictures,
                 view["model"] if from_texture else view["render"], int(view.get("size") or SIZE), out_dir, model,
                 seed, preview, strength if strength is not None else SHEET_STRENGTH if from_texture else STRENGTH,
                 copy_sides(view, len(pictures)) if example is not None else None)


@dataclasses.dataclass
class _Asked:
    """What a job asks of every picture of a prop."""
    model: str
    seed: int
    prompt: str | None                  # the job's own words (the settings' test), else the stage's
    show: str                           # what picture 1 shows (SHOWN)
    strength: float | None              # the job's own (the settings' test), else the stage's (_request)
    example: tuple[str, Path] | None    # picture 2: the prop's own picture and its side (None: the textured model)
    more: list[tuple[str, Path]]        # ... and after it the prop's pictures of its other sides (examples_of)
    refs: list[Path]                    # the prop's other pictures sent after it (the settings' test), else none
    blur: int | None                    # ... blurred to this longest side
    preview: bool
    from_model: bool = False            # the pictures are the model's own texture as the cameras see it (FROM_MODEL)
    own_texture: bool = True            # the 3D model has a texture of its own: its sheets start from it (_request)
    large: asyncio.Future[dict[str, Any]] | None = None     # `example` as large as its picture lets it, asked of the worker
    shared: asyncio.Future[dict[str, Any]] | None = None    # `more` in one picture, likewise


@dataclasses.dataclass
class _Painted:
    """What a run has kept so far (paths in its work folder), and whether the lighting still comes off."""
    albedo: bool
    pictures: list[Path] = dataclasses.field(default_factory=list)
    projected: list[Path] = dataclasses.field(default_factory=list)
    layers: list[Path] = dataclasses.field(default_factory=list)
    sheets: list[tuple[Path, list[Path]]] = dataclasses.field(default_factory=list)    # a sheet's folder, its views'
    warning: str | None = None


def _pictures_for(line: _Line, j: int, sheet: Mapping[str, Any],
                  show: str) -> tuple[asyncio.Future[dict[str, Any]], asyncio.Future[dict[str, Any]]]:
    """The worker asked for the job's j-th picture, a view alone or a sheet of several: for what Qwen-Image is
    given (as a sheet's answer: "render", "model", "size", "views"), then for its mask ("mask", and per view its
    "paint"), which waits for the worker's plan."""
    if len(sheet["views"]) > 1:
        given = line.ask({"cmd": "sheet", "index": j, "show": show, "mask": False})
    else:
        k = int(sheet["views"][0])
        given = line.then(line.ask({"cmd": "view", "index": k, "show": show, "mask": False}),
                          lambda made: {**made, "size": SIZE, "views": [{**made, "index": k}]})
    return given, line.ask({"cmd": "mask", "index": j})


async def _given(line: _Line, asked: _Asked, size: int, inputs: Path) -> list[Path]:
    """The prop's own pictures a picture is sent with: as they are, or the test's blurred copies, kept with the
    picture's other inputs."""
    if asked.blur is None or not asked.refs:
        return asked.refs
    blurred = await line.ask({"cmd": "blur", "pictures": [str(p) for p in asked.refs], "side": asked.blur,
                              "size": size, "out": str(inputs)})
    return [Path(p) for p in blurred["pictures"]]


async def _lighting_off(ctx: StageContext, keep: Path, inputs: Path, folders: dict[int, Path], model: str,
                        project: dict[str, Any], painted: _Painted, told: tuple[str, str, str]) -> None:
    """The albedo add-on takes the lighting off the painting `keep`, and `project` then puts that on. When it
    fails, this painting and the ones after it go on with their shading rather than the painted views be lost
    (an 8 GB card short of memory for the add-on's pass, say); told: how the warning names the picture."""
    from .qwen import albedo

    try:
        light_off = await albedo(ctx, keep, inputs / "albedo.png", model)
    except ToolNeedsRestart:
        raise
    except StageError as exc:
        what, it, them = told
        painted.warning = (f"Taking the lighting off stopped working at {what}, so {it} and the views after {them} "
                           f"went onto the model with their shading. {exc}")
        log.warning("Omni-Texture: %s", painted.warning)
        if ctx.warn is not None:
            ctx.warn(painted.warning)
        painted.albedo = False
        return
    project.update(picture=str(light_off), keep=str(inputs / "projected.png"))
    for part, own in zip(project.get("views") or [], folders.values()):
        part["keep"] = str(own / "projected.png")
    painted.projected += [own / "projected.png" for own in folders.values()]


async def _draw(ctx: StageContext, line: _Line, work: Path, j: int, total: int, made: dict[str, Any],
                asked: _Asked, painted: _Painted) -> tuple[dict[str, Any], Path]:
    """The job's j-th picture of `total` drawn by Qwen-Image and its lighting taken off: `made` holds the worker's
    pictures for it (_pictures_for). What Qwen-Image is given is kept beside its answer (views/<k>-<side>/,
    sheets/<n>/: the module doc) -> what the worker is asked to put it onto the model (its "project" or "paint"),
    and the folder those inputs are kept in."""
    from .qwen import generate

    views = made["views"]
    alone = len(views) == 1
    k = int(views[0]["index"])
    side = views[0]["side"]
    turn = f" ({j + 1} of {total})" if alone or total > 1 else ""
    them = f"the {side}" if alone else f"the {len(views)} views"
    folders = {int(v["index"]): work / "views" / f"{v['index']}-{v['name']}" for v in views}
    inputs = folders[k] if alone else work / "sheets" / str(j + 1)
    out_dir = inputs / "drawn"
    out_dir.mkdir(parents=True, exist_ok=True)
    for own in folders.values():
        own.mkdir(parents=True, exist_ok=True)
    for key, kept in (("render", "1-render.png"), ("model", "model.png")):      # (its mask follows: run)
        os.replace(made[key], inputs / kept)
        made[key] = str(inputs / kept)
    start = f"From {them}" if alone else f"{len(views)} views in one picture"
    keep = inputs / "answer.png"
    if asked.from_model:                    # the model's own texture from there is the painting
        record: dict[str, Any] = {"from_model": True, "painted_where": "2-mask.png"}
        ctx.report((j + 0.5) / total, f"{start}{turn}: its own texture…")
        shutil.copyfile(made["model"], keep)
    else:
        given = await _given(line, asked, made["size"], inputs)
        # Qwen-Image's own progress, as this picture's share of the prop's.
        sub = dataclasses.replace(ctx, report=lambda f, m: ctx.report(
            (j + 0.9 * max(0.0, min(1.0, f))) / total, f"{start}{turn}: {m}"))
        example = asked.example or (None, None)
        more = [path for _side, path in asked.more]
        if asked.large is not None:         # (kept with this picture's other inputs, as the page shows them)
            shutil.copyfile((await asked.large)["picture"], inputs / EXAMPLE_LARGE)
            example = (example[0], inputs / EXAMPLE_LARGE)
        if asked.shared is not None:
            shutil.copyfile((await asked.shared)["picture"], inputs / EXAMPLES_SHARED)
            more = [inputs / EXAMPLES_SHARED]
        body = _request(made, [*more, *given], out_dir, asked.model, asked.seed + k,
                        asked.preview, asked.strength, asked.prompt, asked.show, example[1], asked.own_texture)
        # (the page's captions follow "shown", "example" - the side picture 2 shows -, "examples" - the sides the
        # pictures after it show - and "pictures_size")
        record = {**_record(body, inputs, ctx.prop_dir), "shown": asked.show, "example": example[0],
                  "examples": [side for side, _path in asked.more],
                  "pictures_size": asked.blur, "painted_where": "2-mask.png"}
    if not alone:                           # where each view lies in the sheet
        record["views"] = [{"name": v["name"], "side": v["side"], "window": v["window"]} for v in views]
        record["scale"] = made.get("scale")
    (inputs / "request.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    if not asked.from_model:
        result = await generate(sub, body)
        drawn = [Path(p) for p in result.get("images") or [] if Path(p).is_file()]
        if not drawn:
            raise StageError(f"Qwen-Image made no picture of {them}. Try again.")
        os.replace(drawn[0], keep)
    shutil.rmtree(out_dir, ignore_errors=True)
    # (the model's own texture is in one tone from every side: it goes on as it comes)
    as_it_comes = {"agree": False} if asked.from_model else {}
    if alone:
        project = {"cmd": "project", "index": k, "picture": str(keep), "layer": str(inputs / "layer.webp"),
                   **as_it_comes}
    else:                                   # each view's own cut of the painting, and its layer
        project = {"cmd": "paint", "index": j, "picture": str(keep), "painting": str(keep), **as_it_comes,
                   "views": [{"index": i, "layer": str(own / "layer.webp"),
                              "answer": str(own / "answer.png")} for i, own in folders.items()]}
        painted.sheets.append((inputs, list(folders.values())))
    painted.pictures += [own / "answer.png" for own in folders.values()]
    painted.layers += [own / "layer.webp" for own in folders.values()]
    if painted.albedo:
        ctx.report((j + 0.92) / total, f"Taking the lighting off {them}{turn}…")
        await _lighting_off(ctx, keep, inputs, folders, asked.model, project, painted,
                            (f"the {side} view", "it", "it") if alone else (them, "they", "them"))
    return project, inputs


async def run(ctx: StageContext, prop: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """Omni-Texture one prop -> the patch for prop["omnitexture"] (paths relative to the prop folder):
    {"glb", "source_mesh", "views": [the pictures Qwen-Image painted], "projected": [what went onto the model with
    the albedo add-on], "layers": [each view's share of the texture, alone], "stats"}."""
    from .qwen import albedo_ready, sheet_side      # the Qwen adapter imports this module

    if (params or {}).get("retouch") is not None:
        return await retouch(ctx, prop, params)
    spare = _take_spare()               # the worker the job's prop before started for this one, if any
    try:
        mesh_rel = (prop.get("mesh") or {}).get("glb")
        src = ctx.abs(mesh_rel) if mesh_rel else None
        if src is None or not src.is_file():
            raise StageError(NOT_THERE)
        from_model = (params or {}).get(FROM_MODEL) is True
        if from_model and not detail_asked(params):
            raise StageError(NO_KIND)
        if from_model and not projects.mesh_textured(prop):
            raise StageError(NO_OWN_TEXTURE)
        send, blur = own_pictures(params)
        examples = [] if (params or {}).get("example") == "model" else examples_of(ctx, prop, examples_asked(params))
        others = [path for path in references(ctx, prop) if path not in [shown_ for _side, shown_ in examples]]
        asked = _Asked(model=model_of(prop), seed=int((params or {}).get("seed") or 0) or 1234,
                       prompt=str((params or {}).get("prompt") or "").strip() or None, show=shown(params),
                       strength=float((params or {}).get("strength") or 0) or None,
                       example=examples[0] if examples else None, more=examples[1:],
                       refs=others if send else [], blur=blur, preview=ctx.preview is not None,
                       from_model=from_model, own_texture=projects.mesh_textured(prop))
        started = time.monotonic()
        before = _signature(src)
        for used_up in (ctx.prop_dir / FOLDER).glob(f"ot_*/{PLAN}"):    # (of a job whose pass never ran)
            used_up.unlink(missing_ok=True)
        folder = _next_folder(ctx.prop_dir / FOLDER)
        work = folder.with_name(folder.name + ".tmp")
        count = view_count(params)
        together = sheet_sides(params, await sheet_side(ctx))
        load = _load(src, work, count, together, show=asked.show)
        if spare is not None and (spare.request != load or spare.signature != before):
            _stop_spare(spare)              # made for another model, or this one was made again since
            spare = None
        if spare is None:
            shutil.rmtree(work, ignore_errors=True)
            (work / "views").mkdir(parents=True)
        painted = _Painted(albedo=not from_model and await albedo_ready(ctx))
        if not painted.albedo and not from_model:   # the installer brings it: its files or the engine's pass are missing
            log.warning("Omni-Texture: without the albedo add-on, the painted pictures go onto the model with their "
                        "lighting")
        ctx.report(0.0, "Reading the 3D model…")
        worker = spare.worker if spare is not None else await asyncio.to_thread(Worker)
    except BaseException:
        _stop_spare(spare)              # (None when it was not taken)
        raise
    let_go = False
    line = _Line(worker)
    next_prop: asyncio.Future[None] | None = None       # the next prop's worker being started (_start_spare)

    def release() -> None:              # the last answer is in: the next prop may draw meanwhile
        nonlocal let_go
        if let_go:
            return
        let_go = True
        _arm_spare()                    # the next prop's turn comes now: its worker waits for it from here
        if ctx.release is not None:
            ctx.release(FINISHING)

    try:
        loaded = await (spare.loading if spare is not None else asyncio.to_thread(worker.call, load))
        # The pictures Qwen-Image paints: a view each, or several views together in a sheet (the worker's layout).
        sheets = loaded.get("sheets") or [{"size": SIZE, "views": [k]} for k in range(len(loaded["views"]))]
        total = len(sheets)
        if not asked.from_model:        # (ahead: the first picture's request finds them made)
            await cut_slices(line, ctx.prop_dir, prop)
            if asked.example is not None:
                asked.large = line.ask({"cmd": "together", "pictures": [str(asked.example[1])],
                                        "out": str(work / EXAMPLE_LARGE)})
            if asked.more:
                asked.shared = line.ask({"cmd": "together", "pictures": [str(path) for _side, path in asked.more],
                                         "out": str(work / EXAMPLES_SHARED)})
        if detail_here(params):         # (apart: without it the pass's worker makes the plan itself)
            line.ask({"cmd": "keep_plan", "out": str(work / PLAN)}, apart=True)     # (beside the model: kept_plan)
        # The worker beside Qwen-Image (the module doc): while a picture is drawn it makes that picture's mask
        # (which waits for its plan) and the next picture's inputs and mask, then puts the picture before onto
        # the model.
        ahead = _pictures_for(line, 0, sheets[0], asked.show) if sheets else None
        masks: list[tuple[asyncio.Future[dict[str, Any]], Path]] = []       # each kept picture's, and where
        # A picture that cannot go onto the model stops the one drawn behind it, as a cancel would.
        drawing = dataclasses.replace(ctx, cancelled=lambda: ctx.cancelled() or line.failed is not None)
        for j, sheet in enumerate(sheets):
            if ctx.cancelled():
                raise StageError("Cancelled.")
            last = j == total - 1
            given, mask = ahead
            made = await given
            ahead = None if last else _pictures_for(line, j + 1, sheets[j + 1], asked.show)
            if last:                    # the next prop's 3D model is read while this is painted
                reading = _start_spare(ctx, count, together, asked.show, after=mask)
                if j:                   # (this prop's plan was made a whole drawing ago)
                    await reading
                else:                   # its only picture: the plan is made behind the drawing
                    next_prop = asyncio.ensure_future(reading)
            if len(made["views"]) == 1 and (await mask)["views"][0]["paint"] < MIN_PAINT:
                continue
            try:
                project, kept_in = await _draw(drawing, line, work, j, total, made, asked, painted)
            except ToolNeedsRestart:
                raise
            except StageError:
                line.check()            # (the worker's failure is the prop's: not the "Cancelled." it drew to)
                raise
            line.check()                # ... nor does the card go to the next prop past it
            masks.append((mask, kept_in / "2-mask.png"))
            line.ask(project)           # onto the model, while the next picture is drawn
        if next_prop is not None:
            await next_prop             # (before release arms the spare's timer)
        for made, name in ((asked.large, EXAMPLE_LARGE), (asked.shared, EXAMPLES_SHARED)):
            if made is not None:        # (every picture's folder holds its own copy)
                await asyncio.wait({made})
                (work / name).unlink(missing_ok=True)
        ctx.report(0.98, FINISHING)
        release()
        for mask, kept_as in masks:
            os.replace((await mask)["mask"], kept_as)
        maps, hand, repaints, left_behind = _own_work(ctx.prop_dir, prop)
        finish = {"cmd": "finish", "out": str(work / "omnitexture.glb"), "maps": str(maps),
                  "debug": bool((params or {}).get("debug"))}
        if hand is not None:            # what the artist painted by hand before goes over the new views
            _link(hand, work / projects.HAND_PAINT)
            finish.update(hand_paint=str(hand), unpainted=str(work / projects.UNPAINTED_MODEL))
        finished = await line.ask(finish)
    except BaseException as exc:
        line.drop()
        if next_prop is not None:       # (a worker it has started is the spare dealt with below)
            await asyncio.wait({next_prop})
        await asyncio.to_thread(worker.stop)
        shutil.rmtree(work, ignore_errors=True)
        if ctx.cancelled() or isinstance(exc, asyncio.CancelledError):
            _stop_spare(_take_spare())  # the job ends (or the hub closes): nobody takes the next prop's worker
        else:
            _arm_spare()                # the next prop's turn comes now
        raise
    await asyncio.to_thread(worker.stop)
    for skipped in (work / "views").glob("*_*.png"):         # the pictures of views with nothing left to paint
        skipped.unlink(missing_ok=True)
    os.replace(work, folder)
    result = ctx.rel(folder / "omnitexture.glb")
    carried: dict[str, Any] = {"glb": result, "steps": [], "repaints": []}
    if repaints:                        # ... and the repaints go on again over that, each a step after the result
        try:
            carried = await asyncio.to_thread(_carry_repaints, ctx.prop_dir, result, repaints, maps)
        except BaseException as exc:
            # Saved without them, the new result would be the prop's only one, and the repaints' folders - the
            # artist's work - tidied away with the old one: the prop keeps what it had instead.
            shutil.rmtree(folder, ignore_errors=True)
            if isinstance(exc, StageError):
                raise StageError(NOT_KEPT.format(why=str(exc).rstrip("."))) from exc
            raise
    lost = LEFT_BEHIND.format(count=left_behind) if left_behind else None
    if lost:
        log.warning("Omni-Texture: %s", lost)
        if ctx.warn is not None:
            ctx.warn(" ".join(words for words in (painted.warning, lost) if words))
    ctx.report(1.0, "OmniTextured.")
    if ctx.cancelled():                 # a cancel after the last view: made in full all the same, and saved
        ctx.completed = True
        _stop_spare(_take_spare())      # the job ends: nobody takes the next prop's worker

    def kept(path: Path) -> str:        # (what lay in the work folder lies in the result's now)
        return ctx.rel(folder / path.relative_to(work))

    return {
        **carried,                      # the model shown, the steps Ctrl+Z walks and the repaints on them
        "source_mesh": mesh_rel,
        "views": [kept(p) for p in painted.pictures],
        "projected": [kept(p) for p in painted.projected],      # with the albedo add-on
        "layers": [kept(p) for p in painted.layers],
        # the views painted together: the sheet's folder (what Qwen-Image was given and answered), its views'
        "sheets": [{"folder": kept(sheet), "views": [kept(view) for view in views]}
                   for sheet, views in painted.sheets],
        "stats": {**finished.get("stats", {}),
                  **({FROM_MODEL: True} if asked.from_model else {"model": asked.model, "seed": asked.seed}),
                  "sheet_side": together[-1] if together else None,      # the largest side the layout could take
                  "albedo": ALBEDO_AS_IS if painted.projected else None,
                  "warning": " ".join(words for words in (painted.warning, lost) if words) or None,
                  "seconds": round(time.monotonic() - started, 1)},
        # The 3D model may have been made again while it was painted: then this is already out of date.
        "stale": _signature(src) != before,
        "bases": [],                    # an Omni-Texture made anew: none of its views taken off
    }


def begin_own(prop_dir: Path, prop: Mapping[str, Any]) -> dict[str, Any]:
    """The prop's 3D model as the first step of a result of its own texture, for the artist to paint on and to
    mask without an Omni-Texture job (the page asks when a tool is taken up on such a prop) -> the patch for
    prop["omnitexture"]: a result without views (projects.omnitexture_own). The model is copied, not linked:
    the 3D stage writes its file anew in place."""
    mesh_rel = (prop.get("mesh") or {}).get("glb")
    src = prop_dir / mesh_rel if isinstance(mesh_rel, str) else None
    if src is None or not src.is_file():
        raise StageError(NOT_THERE)
    folder = _next_folder(prop_dir / FOLDER)
    work = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        shutil.copyfile(src, work / "omnitexture.glb")
        os.replace(work, folder)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return {"glb": (folder / "omnitexture.glb").relative_to(prop_dir).as_posix(), "source_mesh": mesh_rel,
            "views": [], "projected": [], "layers": [], "sheets": [], "stats": None, "stale": False, "painted": False,
            "steps": [], "repaints": [], "bases": []}


def maps_model(prop_dir: Path, block: Mapping[str, Any]) -> Path:
    """The model whose maps other than the base colour - roughness, metallic, occlusion, normal, emissive, painted
    by hand or not - every model Omni-Texture makes of the prop holds as they are: it paints the base colour
    alone. That is the model the prop shows (a job's: _own_work)."""
    return prop_dir / block["glb"]


def _own_work(prop_dir: Path, prop: Mapping[str, Any]) -> tuple[Path, Path | None, list[dict[str, Any]], int]:
    """What the artist did on the prop's result before a job paints the prop anew, to stay on top of the job's
    views: the model whose other maps the job's models hold (maps_model), the hand paint on the result the
    repaints lie on (its layer's file, or None), those repaints' records, oldest first, as far as their pictures
    are kept, and how many repaints that leaves behind. Nothing of the result - the maps the 3D model's own - when
    it was made from another 3D model than the prop has now (another shape, another texture layout) or there is
    none; nothing but its maps when the result its repaints lie on is no longer known."""
    block = prop.get("omnitexture") or {}
    if not projects.omnitexture_fresh(dict(prop)):
        return prop_dir / prop["mesh"]["glb"], None, [], 0
    maps = maps_model(prop_dir, block)
    root, chain = parts_of(block, block["glb"])
    if root is None:
        return maps, None, [], 0
    kept: list[dict[str, Any]] = []
    for record in chain:
        if not _kept_pictures(prop_dir, record["glb"]):
            break                       # (the ones after it went onto a model with it)
        kept.append(record)
    hand = (prop_dir / root).with_name(projects.HAND_PAINT)
    return maps, (hand if hand.is_file() else None), kept, len(chain) - len(kept)


def _carry_repaints(prop_dir: Path, result: str, repaints: list[dict[str, Any]], maps: Path) -> dict[str, Any]:
    """The repaints a prop had before a job (_own_work) put on again over the job's new `result`, each with its
    fade and its step's hand paint (_put_on_again: the worker alone; the other maps those of `maps`, as the
    result's) -> the patch's "glb", "steps" and "repaints": the prop shows the last of them, and Ctrl+Z steps
    back through them to the result as the job made it. The worker is let go at once: a job's next prop needs the
    memory."""
    line = [result, *(record["glb"] for record in repaints)]
    how = {record["glb"]: _laid(record) for record in repaints}
    try:
        renamed = _put_on_again(prop_dir, line, 0, 1, how, None, maps, every=True)
    finally:
        with _fade_lock:
            _drop_session()
    return {"glb": renamed[line[-1]], "steps": [result, *(renamed[old] for old in line[1:])],
            "repaints": _remade(line, renamed, how)}


def retouch_camera(ask: Any) -> dict[str, Any]:
    """A job's "retouch" checked -> {"mask", "eye", "forward", "up", "tan"}, "wide" when the lens is bent, "words"
    when the artist gave some and "smooth" when they asked for no facets (BAD_RETOUCH when it is not one: a
    camera's picture spans an angle, a bent lens's a width at least)."""
    try:
        vectors = {key: [float(v) for v in ask[key]] for key in ("eye", "forward", "up")}
        tan, wide = float(ask["tan"]), float(ask.get("wide") or 0.0)
        mask, words, smooth = ask["mask"], ask.get("words") or "", ask.get("smooth") or False
    except (KeyError, TypeError, ValueError):
        raise StageError(BAD_RETOUCH) from None
    numbers = [v for vector in vectors.values() for v in vector] + [tan, wide]
    if any(len(vector) != 3 for vector in vectors.values()) or not all(math.isfinite(v) for v in numbers) \
            or not -10.0 < tan < 10.0 or wide < 0.0 or (tan <= 0.0 and not wide) \
            or not isinstance(mask, str) or not mask or not isinstance(words, str) or not isinstance(smooth, bool):
        raise StageError(BAD_RETOUCH)
    return {"mask": mask, **vectors, "tan": tan, **({"wide": wide} if wide else {}),
            **({"words": words} if words.strip() else {}), **({"smooth": True} if smooth else {})}


def retouch_prompt(words: str = "") -> str:
    """What Qwen-Image is told for a repaint: RETOUCH_ASK, the artist's own words as a sentence of their own (one
    line, WORDS_MOST characters at most), RETOUCH_REFERENCE."""
    said = " ".join(words.split())[:WORDS_MOST]
    if said and said[-1] not in ".!?":
        said += "."
    return " ".join(part for part in (RETOUCH_ASK, said, RETOUCH_REFERENCE) if part)


def _repaints(block: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The prop's repaint records by the model each made."""
    return {r["glb"]: r for r in block.get("repaints") or [] if isinstance(r, dict) and isinstance(r.get("glb"), str)}


def parts_of(block: Mapping[str, Any], glb: Any) -> tuple[str | None, list[dict[str, Any]]]:
    """What the model `glb` is made of: the result its repaints lie on (None: no longer known), and the records of
    those repaints, oldest first - each went onto the model of the one before it. rules.js madeOf reads the same."""
    records = _repaints(block)
    chain: list[dict[str, Any]] = []
    model = glb
    while model in records and len(chain) < len(records):
        chain.insert(0, records[model])
        model = records[model].get("under")
    return (model if isinstance(model, str) else None), chain


def _base_of(block: Mapping[str, Any], base: str | None) -> dict[str, Any] | None:
    """The record of the result `base` when it was made again from the job's (omnitexture.bases); None: the job's
    own."""
    return next((dict(made) for made in block.get("bases") or []
                 if isinstance(made, dict) and made.get("glb") == base), None)


def views_of(block: Mapping[str, Any], base: str | None) -> list[dict[str, Any]]:
    """The painted views of the result `base`, {"folder", "picture": what went onto the model, "layer"} each:
    those its record lists when it was made again (_base_of: the ones it holds, or - views_hidden - the ones
    hidden on it), else all of the job's."""
    made = _base_of(block, base)
    return _job_views(block) if made is None else [dict(view) for view in made.get("views") or []]


def views_hidden(block: Mapping[str, Any], base: str | None) -> bool:
    """Whether the result `base` is the 3D model's own texture, its painted views hidden (show_views)."""
    return (_base_of(block, base) or {}).get("hidden") is True


def _job_views(block: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The views the job painted, as views_of gives them."""
    def folder(path: str) -> str:
        return path.rsplit("/", 1)[0]

    projected = {folder(p): p for p in block.get("projected") or [] if isinstance(p, str)}
    layers = {folder(p): p for p in block.get("layers") or [] if isinstance(p, str)}
    return [{"folder": folder(v), "picture": projected.get(folder(v), v), "layer": layers.get(folder(v))}
            for v in block.get("views") or [] if isinstance(v, str)]


def records_after(steps: list[str], repaints: list[dict[str, Any]],
                  bases: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Of the records given, those the models of `steps` are made of - each step's repaints and the result they
    lie on -, in their order: the patch's "repaints" and "bases"."""
    held: set[str] = set()
    roots: set[str | None] = set()
    for step in steps:
        root, chain = parts_of({"repaints": repaints}, step)
        held.update(r["glb"] for r in chain)
        roots.add(root)
    return {"repaints": [dict(r) for r in repaints if r.get("glb") in held],
            "bases": [dict(b) for b in bases if isinstance(b, dict) and b.get("glb") in roots]}


def line_of(block: Mapping[str, Any]) -> list[str | None]:
    """What the model shown is made of, oldest first: the result its repaints lie on (parts_of), then the model
    each repaint made. A change of one repaint puts it and those after it on again."""
    root, chain = parts_of(block, block.get("glb"))
    return [root, *(r["glb"] for r in chain)]


class FadeSession:
    """A worker that keeps one of a prop's models loaded (`model`), for the repaints after it to be put on again
    (_put_on_again: the page's edge fade, its eye on a picture, a picture taken off): loaded once - another model
    of the same line takes its place by its texture alone (retexture) -, what each repaint lays worked out once
    per fade and ahead of the change that needs it (the worker's "fades"), so that a change costs laying the
    pictures on and writing the one model shown next. It holds memory of the PC alone, none of the graphics
    card's. Stopped after FADE_IDLE seconds unused."""

    def __init__(self, prop_dir: Path, model: str) -> None:
        self.prop_dir, self.model = prop_dir, model
        self.timer: threading.Timer | None = None
        self.scratch = prop_dir / FOLDER / "refade.tmp"
        shutil.rmtree(self.scratch, ignore_errors=True)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.worker = Worker()
        try:
            self.worker.call(_repaint_load(prop_dir / model, self.scratch))
        except BaseException:
            self.close()
            raise

    def retexture(self, model: str) -> None:
        """Another model of the prop takes the loaded one's place: the same surface with another texture (an
        earlier or later model of its line; the painted views hidden, or shown again), so only that is read (the
        worker's "texture")."""
        self.worker.call({"cmd": "texture", "glb": str(self.prop_dir / model)})
        self.model = model

    def busy(self) -> None:
        """In use: not stopped meanwhile."""
        if self.timer is not None:
            self.timer.cancel()

    def idle(self) -> None:
        """Unused from now: stopped after FADE_IDLE seconds, unless used again meanwhile."""
        self.busy()
        self.timer = threading.Timer(FADE_IDLE, _expire_session, args=(self,))
        self.timer.daemon = True
        self.timer.start()

    def close(self, scratch: bool = True) -> None:
        """Stopped. scratch False: its folder stays - another session of the prop writes there by now."""
        self.busy()
        self.worker.stop()
        if scratch:
            shutil.rmtree(self.scratch, ignore_errors=True)


# One session is kept, and one refade runs at a time: under this lock the session is chosen, used and left, so
# none is stopped under a call (another prop's fade, or the page readying another repaint, waits its turn).
_fading: FadeSession | None = None
_fade_lock = threading.Lock()


def _serves(prop_dir: Path, line: list[str | None], was: str | None = None) -> bool:
    """Whether the kept session can go on for `line`, under _fade_lock: it holds one of its models (or `was`: a
    model no longer in the line that had the same surface) - so another's texture can be read in its place and
    what the worker keeps of the repaints stays - and its worker still runs."""
    return (_fading is not None and _fading.prop_dir == prop_dir and _fading.model in (*line, was)
            and _fading.worker.alive())


def _session_for(prop_dir: Path, line: list[str | None], base: int, was: str | None = None) -> FadeSession:
    """The session with line[base] loaded, under _fade_lock: the one kept when it serves (_serves), else one made
    anew."""
    global _fading
    if not _serves(prop_dir, line, was):
        _drop_session()
    if _fading is not None and _fading.model != line[base]:
        try:
            _fading.retexture(line[base])
        except StageError:
            _drop_session()                     # (loaded anew below)
    if _fading is None:
        _fading = FadeSession(prop_dir, line[base])
    _fading.busy()
    return _fading


@contextlib.contextmanager
def _session_at(prop_dir: Path, line: list[str | None], base: int, was: str | None = None,
                changes: bool = True) -> Iterator[FadeSession]:
    """The kept session with line[base] loaded (_session_for) for one use, under _fade_lock; unused again after
    it. A use that fails lets the session go: what its worker holds is no longer known - nor, after a failed
    rename, which model: the caller deletes the one it wrote, and the next change writes another under that
    name. One that changes nothing (`changes` False: the worker is only made ready) lets it go only when the
    worker stopped."""
    session: FadeSession | None = None
    try:
        session = _session_for(prop_dir, line, base, was)
        yield session
    except BaseException:
        if session is not None and _fading is session and (changes or not session.worker.alive()):
            _drop_session()
        raise
    finally:
        if session is not None and _fading is session:
            session.idle()


def _one_surface(block: Mapping[str, Any]) -> list[str | None]:
    """The models of the prop's result that have one surface: the steps kept for Ctrl+Z and the line of the one
    shown (last). A worker that has any of them loaded serves a repaint of the one shown: it reads that one's
    texture (after a step back, the one shown is not in the line of the model the worker painted last)."""
    line = line_of(block)
    return [*(step for step in block.get("steps") or [] if step and step not in line), *line]


def _session_taken(prop_dir: Path, models: list[str | None], model: str) -> FadeSession:
    """The kept session out of keeping, for one repaint job of the prop, with `model` (the one shown) as its
    file holds it: the session that holds one of `models` (_one_surface) reads that model's texture in the place
    of whatever it held, else one is made anew. Nobody else uses or stops it meanwhile - a job is long, and
    _fade_lock is not held over it; _session_back keeps it again."""
    global _fading
    with _fade_lock:
        if not _serves(prop_dir, models):
            _drop_session()
        if _fading is not None:
            try:
                _fading.retexture(model)
            except StageError:
                _drop_session()                 # (loaded anew below)
        if _fading is None:
            _fading = FadeSession(prop_dir, model)
        session, _fading = _fading, None
        session.busy()
        return session


def _session_back(session: FadeSession, model: str | None) -> None:
    """A session taken for a repaint job kept again, with `model` read in the place of whatever its worker holds
    (what it painted is in that model's file now, as any later reader finds it) - or let go: no model is named
    (the job failed with its picture half on), another session was kept meanwhile, its worker stopped, or the PC
    has under KEEP_MIN_RAM_MB of RAM free."""
    global _fading
    with _fade_lock:
        free = free_ram_mb()
        if model is None or _fading is not None or not session.worker.alive() or (
                free is not None and free < KEEP_MIN_RAM_MB):
            # (a session of this prop kept meanwhile was given the same folder: FadeSession.scratch)
            session.close(scratch=_fading is None or _fading.scratch != session.scratch)
            return
        try:
            session.retexture(model)
        except (StageError, OSError):
            session.close()
            return
        _fading = session
        session.idle()


def _drop_session() -> None:
    """The kept session stopped, under _fade_lock."""
    global _fading
    session, _fading = _fading, None
    if session is not None:
        session.close()


def _let_go_of(prop_dir: Path, glb: str) -> None:
    """The kept session stopped when the model it holds is the prop's `glb` (a hand painting rewrites that file)."""
    with _fade_lock:
        if _fading is not None and _fading.prop_dir == prop_dir and _fading.model == glb:
            _drop_session()


def _expire_session(session: FadeSession) -> None:
    """A session's idle time is over: stopped, unless a refade is at work (it leaves the session idle again)."""
    if _fading is session and _fade_lock.acquire(blocking=False):
        try:
            if _fading is session:
                _drop_session()
        finally:
            _fade_lock.release()


def close_fades() -> None:
    """The edge fade's kept worker stopped (the hub shuts down): at once, whatever it is at."""
    session = _fading
    if session is not None:
        session.worker.stop()
    with _fade_lock:
        _drop_session()


def _link(source: Path, target: Path) -> None:
    """`source` at `target` too: a hard link where the drive allows (nothing is copied), else a copy."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _link_folder(source: Path, target: Path, leave: tuple[str, ...]) -> None:
    """`source`'s files in `target` (_link); the names in `leave` are left out (they are written anew - a link
    would write the source's file too)."""
    target.mkdir(parents=True)
    for file in source.iterdir():
        if file.is_file() and file.name not in leave:
            _link(file, target / file.name)


def _fade_of(value: Any) -> float:
    """A repaint's fade, within what the slider and the worker take."""
    return min(max(float(value or 1.0), 1.0), MAX_FADE)


def _laid(record: Mapping[str, Any]) -> dict[str, Any]:
    """How a repaint lies on its model, as its record says and the worker's "fades" takes it: its fade, and
    whether the artist hid it."""
    return {"fade": _fade_of(record.get("fade")), "hidden": record.get("hidden") is True}


def _kept_pictures(prop_dir: Path, step: str) -> bool:
    """Whether the repaint that made `step` still has what puts it on again: its picture, mask and camera."""
    folder = prop_dir / projects.retouch_folder(step)
    return all((folder / name).is_file() for name in (projects.REPAINT_PICTURE, projects.REPAINT_MASK, "request.json"))


def _kept_model(prop_dir: Path, model: Any) -> bool:
    return isinstance(model, str) and (prop_dir / model).is_file()


def _base_in(prop_dir: Path, line: list[str | None], first: int) -> int | None:
    """Where in `line` the model stands that the repaints from line[first] on are put onto again: the nearest
    before them whose file is kept (a repaint put on again for a later one's sake has none: _put_on_again), else
    None. Every repaint after it goes on again, so each of those needs its kept pictures (_kept_pictures)."""
    return next((base for base in range(first - 1, -1, -1) if _kept_model(prop_dir, line[base])), None)


@dataclasses.dataclass
class _Faded:
    """A step made again (put on again): its folder while it is written, the folder it becomes, and its
    request.json."""
    work: Path
    target: Path
    record: dict[str, Any]


def _lying(prop_dir: Path, old: str, how: Mapping[str, Any]) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """The repaint that made `old` -> (its folder, its request.json, what the worker's "fades" is asked of it: its
    mask, picture and camera, and `how` it lies: _laid)."""
    folder = prop_dir / projects.retouch_folder(old)
    record = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    camera = retouch_camera({**(record.get("retouch") or {}), "mask": projects.REPAINT_MASK})
    return folder, record, {"mask": str(folder / projects.REPAINT_MASK),
                            "picture": str(folder / projects.REPAINT_PICTURE), "size": SIZE, **how,
                            **{key: camera[key] for key in CAMERA if key in camera}}


def _earlier(prop_dir: Path, line: list[str], base: int,
             how: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The repaints up to line[base], as "fades" is asked to keep them ready: it lays none of them now - a later
    change from an earlier model may. One that can no longer be read is left out: it is no part of this change."""
    asked = []
    for old in line[1:base + 1]:
        try:
            if _kept_pictures(prop_dir, old):
                asked.append(_lying(prop_dir, old, how[old])[2])
        except (StageError, OSError, ValueError, KeyError):
            pass
    return asked


def _ask_fades(prop_dir: Path, line: list[str], base: int, first: int, how: Mapping[str, Mapping[str, Any]],
               picked: str | None, made: dict[str, _Faded],
               every: bool) -> tuple[list[dict[str, Any]], list[str | None]]:
    """What the worker's "fades" lays and writes for a change -> (every repaint after line[base] as it lies -
    `how`: _laid - with what was painted by hand on its step; the model to write for each, or None). Each repaint
    from line[first] on gets a new folder numbered after the prop's last, its pictures and its step's hand paint
    linked into it (`made`, filled as the folders are; the layer of the repaint `picked`, whose fade changes,
    written anew) - and the last of them its model: the one the prop shows next. The others are laid for that
    one's sake, and have no model unless `every` step is to have one."""
    asked: list[dict[str, Any]] = []
    outs: list[str | None] = []
    root = prop_dir / FOLDER
    number = int(_next_folder(root).name[3:])
    for old in line[base + 1:]:
        folder, record, ask = _lying(prop_dir, old, how[old])
        hand = (prop_dir / old).with_name(projects.HAND_PAINT)
        if hand.is_file():
            ask["hand_paint"] = str(hand)
        asked.append(ask)
        if line.index(old) < first:
            outs.append(None)
            continue
        target = root / f"ot_{number:03d}"
        number += 1
        work = target.with_name(target.name + ".tmp")
        made[old] = _Faded(work, target, {**record, "retouch": {**(record.get("retouch") or {}),
                                                                "fade": how[old]["fade"]}})
        shutil.rmtree(work, ignore_errors=True)
        anew = old == picked or not (folder / projects.REPAINT_LAYER).is_file()
        written_anew = ("request.json", projects.REPAINT_LAYER) if anew else ("request.json",)
        _link_folder(folder, work / projects.RETOUCH_FOLDER, written_anew)
        if anew:
            ask["layer"] = str(work / projects.RETOUCH_FOLDER / projects.REPAINT_LAYER)
        if hand.is_file():
            _link(hand, work / projects.HAND_PAINT)
        written = every or old == line[-1]
        if written and hand.is_file():
            ask["unpainted"] = str(work / projects.UNPAINTED_MODEL)
        outs.append(str(work / "omnitexture.glb") if written else None)
    return asked, outs


def _put_on_again(prop_dir: Path, line: list[str], base: int, first: int, how: Mapping[str, Mapping[str, Any]],
                  picked: str | None, maps: Path, was: str | None = None, every: bool = False) -> dict[str, str]:
    """The repaints of `line` - the model they lie on, then the model each made (line_of) - put on again from
    line[first] on, onto the kept model line[base] (_base_in), each as it lies (`how`: _laid - its fade; nothing
    of a hidden one) with its step's hand paint over it: by the worker alone, in a session kept for the next
    change (FadeSession) -> {model as it was: model as it is now}. Each model written holds the other maps of
    `maps` (maps_model). Qwen-Image is not asked: what went onto the model is kept with each repaint (in the
    texture's tone, with its mask and camera).
    Every repaint from line[first] on gets a new folder and name (a model's file is never written twice: the page
    keeps the ones it has shown), its pictures hard links; a model is written for the last alone - the one the
    prop shows next, whatever the number of repaints before it - or for `every` one of them (each a step Ctrl+Z
    walks: _carry_repaints). `picked`: the repaint whose fade the page's slider sets, its other fades worked out
    ahead. `was`: a model no longer in the line whose surface the kept worker may hold (_serves)."""
    made: dict[str, _Faded] = {}
    renamed: dict[str, str] = {}
    with _fade_lock:
        try:
            with _session_at(prop_dir, line, base, was) as session:
                asked, outs = _ask_fades(prop_dir, line, base, first, how, picked, made, every)
                session.worker.call({"cmd": "fades", "repaints": asked, "outs": outs, "maps": str(maps),
                                     "earlier": _earlier(prop_dir, line, base, how),
                                     "ahead": None if picked is None else first - base - 1})
                for old, new in made.items():
                    (new.work / projects.RETOUCH_FOLDER / "request.json").write_text(
                        json.dumps(new.record, indent=1), encoding="utf-8")
                    os.replace(new.work, new.target)
                    renamed[old] = (new.target / "omnitexture.glb").relative_to(prop_dir).as_posix()
        except BaseException as exc:
            for new in made.values():
                shutil.rmtree(new.work, ignore_errors=True)
            if isinstance(exc, (OSError, ValueError, KeyError)):
                raise StageError(f"That repaint could not be put on again ({type(exc).__name__}: {exc}).") from exc
            raise
    return renamed


def make_ready(prop_dir: Path, block: Mapping[str, Any], glb: Any = None, every: bool = False) -> bool:
    """The kept worker made ready ahead of a change of the shown model's repaints, so that the change finds its
    work done; nothing is written -> whether it was made ready. The page shows the model: what a click on the
    newest repaint lays at once, the earlier ones one at a time (nobody waits for them yet) - or at once too,
    `every` (the pointer is at the pictures). Each repaint as shown: a hidden one may be shown again. For the
    repaint that made `glb` (the pointer is at its slider): its other fades, and no earlier ones. Not when a
    worker would have to be started with less than READY_MIN_RAM_MB of RAM free.
    Whatever stands in a change's way stands in this one's: the change says what, this only answers False."""
    line = line_of(block)
    if glb is not None and glb not in line[1:]:
        return False
    first = len(line) - 1 if glb is None else line.index(glb)
    base = _base_in(prop_dir, line, first)
    if base is None or not all(_kept_pictures(prop_dir, old) for old in line[base + 1:]):
        return False
    records = _repaints(block)
    how = {old: {**_laid(records[old]), "hidden": False} for old in line[1:]}
    on_slider = glb is not None and records[glb].get("hidden") is not True
    try:
        with _fade_lock:
            free = None if _serves(prop_dir, line) else free_ram_mb()
            if free is not None and free < ram_needed(READY_MIN_RAM_MB, READY_HOLDS_MB, prop_dir / line[base]):
                return False
            with _session_at(prop_dir, line, base, changes=False) as session:
                session.worker.call({"cmd": "fades", "outs": None,
                                     "repaints": [_lying(prop_dir, old, how[old])[2] for old in line[base + 1:]],
                                     "earlier": _earlier(prop_dir, line, base, how) if glb is None else [],
                                     "gently": not every,
                                     "ahead": first - base - 1 if on_slider else None})
    except (StageError, OSError, ValueError, KeyError):
        return False
    return True


def ready_to_repaint(prop_dir: Path, block: Mapping[str, Any]) -> bool:
    """The kept worker made ready ahead of a repaint of the model shown (the artist took up the mask marker): the
    repaint's job then finds the model's surface loaded (_session_taken) -> whether one is ready. One that serves
    the prop already stays as it is, for FADE_IDLE more. Not when a worker would have to be started with less than
    READY_MIN_RAM_MB of RAM free. As make_ready: whatever is in its way, this only answers False."""
    models = _one_surface(block)
    shown = models[-1]
    if not _kept_model(prop_dir, shown):
        return False
    try:
        with _fade_lock:
            if _serves(prop_dir, models):
                _fading.idle()
                return True
            free = free_ram_mb()
            if free is not None and free < ram_needed(READY_MIN_RAM_MB, READY_HOLDS_MB, prop_dir / shown):
                return False
            with _session_at(prop_dir, models, len(models) - 1, changes=False):
                pass
    except (StageError, OSError, ValueError, KeyError):
        return False
    return True


def _remade(line: list[str], renamed: Mapping[str, str],
            how: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The records of the repaints put on again (`renamed`), each onto the model before it in `line` as that is
    now."""
    return [projects.repaint_record(renamed[old], under=renamed.get(before, before), **how[old])
            for before, old in zip(line, line[1:]) if old in renamed]


def _made_again(block: Mapping[str, Any], shown: Mapping[str, str], repaints: list[dict[str, Any]],
                bases: list[dict[str, Any]]) -> dict[str, Any]:
    """The patch for prop["omnitexture"] once the model shown was made again under a new name (`shown`: {as it
    was: as it is now}), with the records it is made of: "glb", "steps", "repaints", "bases", "stale" as it was.
    No step is added, and the other steps keep their models as they were made: Ctrl+Z shows each as it was."""
    steps = [shown.get(s, s) for s in block.get("steps") or [] if isinstance(s, str)]
    return {"glb": shown.get(block.get("glb"), block.get("glb")), "steps": steps,
            **records_after(steps, [*_repaints(block).values(), *repaints], [*(block.get("bases") or []), *bases]),
            "stale": block.get("stale") is True}


def refade(prop_dir: Path, block: Mapping[str, Any], glb: Any, fade: float | None,
           hidden: bool | None = None) -> tuple[dict[str, Any], dict[str, str]] | None:
    """The repaint that made the model `glb` goes onto the model again with its edge faded `fade` times as far
    (the page's slider on a repaint of the model shown) or - `hidden`, the page's eye on it - hidden or shown
    again, and the repaints after it onto that, each as it was (_put_on_again) -> (the patch for
    prop["omnitexture"]: _made_again; {the model shown as it was: as it is now}), or None when it is hidden or
    shown as asked already. NO_FADE / NO_HIDE when no model before it, or a repaint's kept pictures, are left."""
    line = line_of(block)
    records = _repaints(block)
    first = line.index(glb) if isinstance(glb, str) and glb in line else 0
    base = _base_in(prop_dir, line, first)
    if base is None or not all(_kept_pictures(prop_dir, old) for old in line[base + 1:]):
        raise StageError(NO_FADE if hidden is None else NO_HIDE)
    how = {old: _laid(records[old]) for old in line[1:]}
    if fade is None and hidden in (None, how[glb]["hidden"]):
        return None                             # (it is so already)
    if fade is not None:
        how[glb]["fade"] = _fade_of(fade)
    if hidden is not None:
        how[glb]["hidden"] = hidden
    renamed = _put_on_again(prop_dir, line, base, first, how, glb if fade is not None else None,
                            maps_model(prop_dir, block))
    shown = {line[-1]: renamed[line[-1]]}
    return _made_again(block, shown, _remade(line, renamed, how), []), shown


def _base_from(prop_dir: Path, made: Path, hand: Path | None, maps: Path) -> str:
    """A result in a folder of its own: the model `made` with the other maps of `maps` (maps_model: linked when
    it is that model, else the worker's "with_maps") and the paint layer `hand` over its texture (the worker's
    "hand_paint" without a patch; the model before it is then kept beside it as the model as made) -> its path."""
    folder = _next_folder(prop_dir / FOLDER)
    work = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        model = work / (projects.UNPAINTED_MODEL if hand else "omnitexture.glb")
        asked = []
        if made == maps:
            _link(made, model)
        else:
            asked.append({"cmd": "with_maps", "model": str(made), "maps": str(maps), "out": str(model)})
        if hand:
            _link(hand, work / projects.HAND_PAINT)
            asked.append({"cmd": "hand_paint", "model": str(model), "layer": str(hand),
                          "out": str(work / "omnitexture.glb")})
        _ask_alone(asked)
        os.replace(work, folder)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return (folder / "omnitexture.glb").relative_to(prop_dir).as_posix()


def _ask_alone(requests: list[dict[str, Any]]) -> None:
    """Commands that need no loaded model asked of a worker of their own, one after the other (none: no worker)."""
    if not requests:
        return
    worker = Worker()
    try:
        for request in requests:
            worker.call(request)
    finally:
        worker.stop()


def show_views(prop_dir: Path, prop: Mapping[str, Any],
               hidden: bool) -> tuple[dict[str, Any], dict[str, str]] | None:
    """The page's eye on the painted views of the model shown - all of them at once: they were painted to go
    together. Hidden, the result they lie on gives way to the 3D model's own texture; shown again, to the result
    as it was made. What was painted by hand on it, and the repaints after it - each as it lies, with its step's
    hand paint (_put_on_again) - go onto the other. As a fade, it is no step of its own -> (the patch for
    prop["omnitexture"]: _made_again; {model as it was: model as it is now}); None when the views are so already.
    Qwen-Image is not asked. NO_VIEWS when the 3D model was made again since, or what it takes is no longer kept."""
    block = prop.get("omnitexture") or {}
    line = line_of(block)
    root, base = line[0], _base_of(block, line[0]) or {}
    views = views_of(block, root)
    if root is None or not views:
        raise StageError(GONE)
    if hidden == (base.get("hidden") is True):
        return None
    records = _repaints(block)
    if not all(old in records and _kept_pictures(prop_dir, old) for old in line[1:]):
        raise StageError(NO_VIEWS.format(why="a repaint on the model can no longer be put on again"))
    hand = (prop_dir / root).with_name(projects.HAND_PAINT)
    record: dict[str, Any] = {"views": views}
    if hidden:
        if not projects.omnitexture_fresh(dict(prop)):
            raise StageError(NO_VIEWS.format(why="the 3D model was made again after this Omni-Texture"))
        # What comes back: the result as it was made (what is painted by hand goes over whichever is shown).
        as_made = (prop_dir / root).with_name(projects.UNPAINTED_MODEL)
        record.update(hidden=True, shown=(as_made if as_made.is_file() else prop_dir / root)
                      .relative_to(prop_dir).as_posix())
        source = prop_dir / str((prop.get("mesh") or {}).get("glb"))
    else:
        source = prop_dir / str(base.get("shown"))
    if not source.is_file():
        raise StageError(NO_VIEWS.format(why="the model that takes their place is no longer kept"))
    maps = maps_model(prop_dir, block)
    record["glb"] = _base_from(prop_dir, source, hand if hand.is_file() else None, maps)
    how = {old: _laid(records[old]) for old in line[1:]}
    over = [record["glb"], *line[1:]]
    renamed: dict[str, str] = {}
    try:
        if len(over) > 1:
            renamed = _put_on_again(prop_dir, over, 0, 1, how, None, maps, was=root)
    except BaseException:
        shutil.rmtree((prop_dir / record["glb"]).parent, ignore_errors=True)
        raise
    shown = {line[-1]: renamed.get(line[-1], record["glb"])}
    return _made_again(block, shown, _remade(over, renamed, how), [record]), shown


def _index_of(view: str) -> int:
    """A painted view's camera, by its folder's name (views/<k>-<name>)."""
    return int(view.rsplit("/", 1)[-1].split("-", 1)[0])


def went_on(folder: Path) -> Path:
    """The picture kept in `folder` (a sheet's, or that of a view painted alone) as it went onto the model: its
    lighting taken off and in the tone of the pictures before it, else - the add-on failed - the painting."""
    projected = folder / "projected.png"
    return projected if projected.is_file() else folder / "answer.png"


def painted_folders(prop_dir: Path, block: Mapping[str, Any], views: list[dict[str, Any]]) -> list[Path]:
    """The folders of the pictures Qwen-Image painted `views` in, each once: a sheet's for views painted together,
    else the view's own."""
    painted_in = {_index_of(view): sheet["folder"] for sheet in block.get("sheets") or [] for view in sheet["views"]}
    return list(dict.fromkeys(prop_dir / painted_in.get(_index_of(view["folder"]), view["folder"]) for view in views))


def kept_plan(prop_dir: Path, result: str) -> Path:
    """Where the job that made `result` kept its worker's plan for the detail pass (PLAN), if it did."""
    return (prop_dir / result).with_name(PLAN)


def _painted_with(folder: Path, albedo: Any, detail: str | None = None, from_model: bool = False) -> dict[str, Any]:
    """What the job put onto the model of the picture kept in `folder`: the albedo add-on's answer - in the
    painting's colour for a job that still put it on so (its stats "albedo") -, else the painting itself.
    With `detail` and that kind's larger picture kept there: that one, with all its pixels - made from the
    picture as it went on (went_on), so only a painting's is still brought to the tone of those before it."""
    larger = folder / f"{detail}.png" if detail else None
    if larger is not None and larger.is_file():
        return {"picture": str(larger), "scale": DETAIL_SCALE,
                "agree": not from_model and went_on(folder).name != "projected.png"}
    if albedo and (folder / "albedo.png").is_file():
        return {"picture": str(folder / "albedo.png"),
                **({"colour": str(folder / "answer.png")} if albedo == ALBEDO_IN_PAINTING_COLOUR else {})}
    return {"picture": str(folder / "answer.png"), **({"agree": False} if from_model else {})}


def _laid_out_otherwise(prop_dir: Path, block: Mapping[str, Any], loaded: Mapping[str, Any]) -> bool:
    """Whether the worker laid the views out otherwise than the job did (its sheets, their sides and each view's
    window in a sheet of several, as the job's stats and the sheets' request.json have them), or the texture is
    another size: the kept pictures would go onto the wrong surfaces."""
    stats = block.get("stats") or {}
    names = loaded.get("views") or []
    laid = [{"side": s["size"], "views": [names[k] for k in s["views"]]} for s in loaded.get("sheets") or []]
    if laid != [{"side": s.get("side"), "views": s.get("views")} for s in stats.get("sheets") or []] \
            or (loaded.get("texture") or [None])[0] != stats.get("texture"):
        return True
    folders = {frozenset(_index_of(v) for v in s["views"]): s["folder"] for s in block.get("sheets") or []}
    for sheet in loaded["sheets"]:
        if len(sheet["views"]) == 1:
            continue
        try:
            record = json.loads((prop_dir / folders[frozenset(sheet["views"])] / "request.json").read_text("utf-8"))
        except (KeyError, OSError, ValueError):
            return True
        if [view.get("window") for view in record.get("views") or []] != [loaded["windows"][k] for k in sheet["views"]]:
            return True
    return False


def _recompose(prop_dir: Path, prop: Mapping[str, Any], views: list[dict[str, Any]], base: str,
               detail: str | None = None, cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
    """The result `base` composed again from `views` alone (of the painted views it holds): the
    worker loads the 3D model as the job did - the job's cameras and sheets - and puts each of their pictures on
    as the job did, in the tone of the pictures before it; the views taken off paint nothing, as if their cameras
    were not there, so what only they painted goes to the next best camera, else keeps the model's own texture,
    retinted. What was painted by hand on `base` goes on over that; the other maps are the model shown's
    (maps_model), not the 3D model's. Qwen-Image is not asked -> the new result's
    record (omnitexture.bases): its model, and per view its folder, what of it went on now and its share of the
    texture now (layer).
    `detail`: from the larger pictures of that kind (_painted_with), as far as they are kept; a result that was
    composed from larger pictures is again. The record says so ("detail"), and its views keep the pictures they
    had: what went on is the same picture, only finer. `cancelled`: asked before each picture (StageError)."""
    block = prop.get("omnitexture") or {}
    detail = detail or (_base_of(block, base) or {}).get("detail")
    stats = block.get("stats") or {}
    sheets = stats.get("sheets")
    if not projects.omnitexture_fresh(prop):
        raise StageError(NO_RECOMPOSE.format(why="the 3D model was made again after this Omni-Texture"))
    if not isinstance(sheets, list) or not sheets:
        raise StageError(NO_RECOMPOSE.format(why="it was made by an older Spellcast3D"))
    job = {_index_of(view["folder"]): view["folder"] for view in _job_views(block)}
    keep = {_index_of(view["folder"]): view["folder"] for view in views}
    picture = {_index_of(view["folder"]): view.get("picture") for view in views}
    # the sides the job's layout could take (a job from before that was kept: its largest sheet's)
    most = int(stats.get("sheet_side") or max(int(sheet.get("side") or SIZE) for sheet in sheets))
    together = None if all(len(sheet.get("views") or []) == 1 for sheet in sheets) \
        else sheet_sides({"sheet_side": most}, most)
    painted_in = {_index_of(view): sheet["folder"] for sheet in block.get("sheets") or [] for view in sheet["views"]}
    if not all((prop_dir / painted_in.get(k, keep[k]) / "answer.png").is_file() for k in keep):
        raise StageError(NO_RECOMPOSE.format(why="its paintings are no longer kept"))
    folder = _next_folder(prop_dir / FOLDER)
    work = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(work, ignore_errors=True)
    (work / "views").mkdir(parents=True)

    def kept(path: Path) -> str:        # (what lies in the work folder lies in the result's at the end)
        return (folder / path.relative_to(work)).relative_to(prop_dir).as_posix()

    load = _load(prop_dir / str((prop.get("mesh") or {}).get("glb")), work,
                 sum(len(sheet.get("views") or []) for sheet in sheets), together,
                 stats.get("layout") or LAID_OUT_BEFORE)
    paintings = {source: _painted_with(source, stats.get("albedo"), detail, stats.get(FROM_MODEL) is True)
                 for source in painted_folders(prop_dir, block, views)}
    # Every view of the job, each from a larger picture that goes on as it comes: the job's own plan serves.
    if set(keep) == set(job) and kept_plan(prop_dir, base).is_file() \
            and all(painting.get("agree") is False for painting in paintings.values()):
        load["kept_plan"] = str(kept_plan(prop_dir, base))
    worker = Worker()
    try:
        loaded = worker.call({**load, "skip": sorted(set(job) - set(keep))})
        if _laid_out_otherwise(prop_dir, block, loaded):
            raise StageError(NO_RECOMPOSE.format(why="its views were laid out otherwise when it was painted"))
        own = {k: work / "views" / path.rsplit("/", 1)[-1] for k, path in keep.items()}
        larger = False
        for j, sheet in enumerate(loaded["sheets"]):
            mine = [k for k in sheet["views"] if k in keep]
            if not mine:
                continue
            if cancelled is not None and cancelled():
                raise StageError("Cancelled.")
            for k in mine:
                own[k].mkdir()
            painting = paintings[prop_dir / painted_in.get(mine[0], keep[mine[0]])]
            parts: list[dict[str, Any]] = [{"index": k, "layer": str(own[k] / "layer.webp")} for k in mine]
            if "scale" in painting:
                larger = True
            else:
                for part in parts:
                    picture[part["index"]] = kept(own[part["index"]] / "projected.png")
                    part["keep"] = str(own[part["index"]] / "projected.png")
            if len(sheet["views"]) > 1:
                worker.call({"cmd": "paint", "index": j, **painting, "views": parts})
            else:
                worker.call({"cmd": "project", **parts[0], **painting})
        finish = {"cmd": "finish", "out": str(work / "omnitexture.glb"), "maps": str(maps_model(prop_dir, block))}
        hand = (prop_dir / base).with_name(projects.HAND_PAINT)
        if hand.is_file():
            _link(hand, work / projects.HAND_PAINT)
            finish.update(hand_paint=str(hand), unpainted=str(work / projects.UNPAINTED_MODEL))
        worker.call(finish)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    finally:
        worker.stop()
    os.replace(work, folder)
    return {"glb": kept(work / "omnitexture.glb"),
            "views": [{"folder": path, "picture": picture[k], "layer": kept(own[k] / "layer.webp")}
                      for k, path in keep.items()],
            **({"detail": detail} if larger else {})}


def _copy(prop_dir: Path, block: Mapping[str, Any],
          model: str) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    """The model `model` once more, in a folder of its own (its model and its model as made with the other maps of
    the model shown - maps_model -, what was painted by hand on it and a repaint's pictures, linked) -> its path
    and its record: a repaint's like the one it copies, or a result's with the views of that one, held or hidden
    as there."""
    folder = _next_folder(prop_dir / FOLDER)
    work = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        if (prop_dir / model).with_name(projects.HAND_PAINT).is_file():
            _link((prop_dir / model).with_name(projects.HAND_PAINT), work / projects.HAND_PAINT)
        _ask_alone([{"cmd": "with_maps", "model": str((prop_dir / model).with_name(name)),
                     "maps": str(maps_model(prop_dir, block)), "out": str(work / name)}
                    for name in ("omnitexture.glb", projects.UNPAINTED_MODEL)
                    if (prop_dir / model).with_name(name).is_file()])
        record = _repaints(block).get(model)
        if record is not None:
            _link_folder(prop_dir / projects.retouch_folder(model), work / projects.RETOUCH_FOLDER, ())
        os.replace(work, folder)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    glb = (folder / "omnitexture.glb").relative_to(prop_dir).as_posix()
    if record is None:
        return glb, None, {**(_base_of(block, model) or {}), "glb": glb, "views": views_of(block, model)}
    layer = str(record.get("layer") or projects.REPAINT_LAYER).rsplit("/", 1)[-1]
    return glb, projects.repaint_record(glb, layer=layer, under=record.get("under"), **_laid(record)), None


def take_off(prop_dir: Path, prop: Mapping[str, Any], view: Any = None, repaint: Any = None,
             whole: bool = False) -> dict[str, Any]:
    """The page's × on a painted view (`view`: its folder) or on a repaint (`repaint`: the model it made) of the
    model shown: a model without that picture becomes one more step after the one shown (steps_after), so Ctrl+Z
    shows the picture again and nothing of it goes while that step is kept -> the patch for prop["omnitexture"]:
    "glb", "steps", "repaints", "bases", "stale" as it was. Qwen-Image is not asked.
    A repaint taken off: the repaints made after it are put on again (as a fade puts them on, each as it lies)
    onto the model it went onto. A view: the result composed again from the others (_recompose), and the
    repaints put on again onto that. With nothing to put on again, the model under the picture taken off is the
    new step, a copy of it in a folder of its own (_copy). GONE when the picture is not on the model shown;
    ONE_VIEW for the only view; HIDDEN_VIEWS for a view while the artist hides them.
    `whole`: the result itself is taken off (the x on its painted views as a whole). Nothing is made: the step
    that follows is projects.TAKEN_OFF, and the steps before it keep their models for Ctrl+Z."""
    block = prop.get("omnitexture") or {}
    records = _repaints(block)
    if whole:
        steps = steps_after(block, projects.TAKEN_OFF)
        return {"glb": projects.TAKEN_OFF, "steps": steps,
                **records_after(steps, [*records.values()], block.get("bases") or []),
                "stale": block.get("stale") is True}
    root, chain = parts_of(block, block.get("glb"))
    repaints = [r["glb"] for r in chain]
    held = views_of(block, root)
    # line: the model without the picture - the result its repaints lie on, then those; from line[first] on they
    # are put on again.
    of_view = repaint is None
    if not of_view and repaint in repaints:
        first = repaints.index(repaint) + 1
        line = [root, *repaints[:first - 1], *repaints[first:]]
    elif of_view and isinstance(view, str) and view in [v["folder"] for v in held]:
        if views_hidden(block, root):
            raise StageError(HIDDEN_VIEWS)
        if len(held) == 1:
            raise StageError(ONE_VIEW)
        return _composed_again(prop_dir, prop, [v for v in held if v["folder"] != view])
    else:
        raise StageError(GONE)
    # The newest repaint taken off: the model under it is the new step - put on again too when it has no file (it
    # was only ever laid for the sake of the repaint now taken off).
    if first == len(line) and not _kept_model(prop_dir, line[-1]):
        first -= 1
    base = _base_in(prop_dir, line, first)
    if base is None:
        raise StageError(NOT_UNDER)
    if not all(_kept_pictures(prop_dir, old) for old in line[base + 1:]):
        raise StageError(LATER_GONE)
    new: list[dict[str, Any]] = []
    bases: list[dict[str, Any]] = []
    if len(line) > first:
        how = {old: _laid(records[old]) for old in line[1:]}
        renamed = _put_on_again(prop_dir, line, base, first, how, None, maps_model(prop_dir, block), was=repaint)
        new, glb = _remade(line, renamed, how), renamed[line[-1]]
    else:
        glb, record, copied = _copy(prop_dir, block, line[-1])
        new, bases = [record] if record else [], [copied] if copied else []
    steps = steps_after(block, glb)
    return {"glb": glb, "steps": steps,
            **records_after(steps, [*records.values(), *new], [*(block.get("bases") or []), *bases]),
            "stale": block.get("stale") is True}


def _composed_again(prop_dir: Path, prop: Mapping[str, Any], views: list[dict[str, Any]], detail: str | None = None,
                    cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
    """The result the model shown lies on composed again from `views` of its painted views (_recompose), and the
    repaints on it put on again onto that: one more step after the model shown (steps_after) -> the patch for
    prop["omnitexture"]: "glb", "steps", "repaints", "bases", "stale" as it was."""
    block = prop.get("omnitexture") or {}
    records = _repaints(block)
    root, chain = parts_of(block, block.get("glb"))
    if root is None:                            # (the repaints under the oldest one known would be lost)
        raise StageError(NO_RECOMPOSE.format(why="the model's oldest repaints are no longer kept"))
    line = [root, *(r["glb"] for r in chain)]
    if not all(_kept_pictures(prop_dir, old) for old in line[1:]):
        raise StageError(LATER_GONE)
    composed = _recompose(prop_dir, prop, views, root, detail, cancelled)
    line[0] = glb = composed["glb"]
    new: list[dict[str, Any]] = []
    if len(line) > 1:
        try:
            how = {old: _laid(records[old]) for old in line[1:]}
            renamed = _put_on_again(prop_dir, line, 0, 1, how, None, maps_model(prop_dir, block), was=root)
        except BaseException:                   # (a result composed again for nothing: no step names it)
            shutil.rmtree((prop_dir / glb).parent, ignore_errors=True)
            raise
        new, glb = _remade(line, renamed, how), renamed[line[-1]]
    steps = steps_after(block, glb)
    return {"glb": glb, "steps": steps,
            **records_after(steps, [*records.values(), *new], [*(block.get("bases") or []), composed]),
            "stale": block.get("stale") is True}


def enlarged(prop_dir: Path, prop: Mapping[str, Any], detail: str,
             cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
    """The detail pass's end for a prop (omnitexture_detail.py): the result its model shows composed again from
    the larger pictures of kind `detail`, which lie beside the ones that went on (painted_folders, went_on) ->
    the patch, as take_off's: one more step, so Ctrl+Z shows the result as Qwen-Image painted it."""
    block = prop.get("omnitexture") or {}
    root, _chain = parts_of(block, block.get("glb"))
    if views_hidden(block, root):
        raise StageError(NO_DETAIL)
    return _composed_again(prop_dir, prop, views_of(block, root), detail, cancelled)


def hand_paint(prop_dir: Path, glb: str, patch: Path, width: int, height: int) -> None:
    """A hand painting of the step `glb` saved (the page's marker and clone stamp: PUT .../omnitexture/paint):
    `patch` - raw RGBA of the texture's size, alpha 0 where nothing changed since the page last saved - goes over
    the step's paint layer (projects.HAND_PAINT), and its model becomes the one as it was made
    (projects.UNPAINTED_MODEL, linked at the first save) with that layer over its texture: one decode, one
    composite, one model written, by the worker alone (its "hand_paint"). The model is rewritten in its own place
    (the page shows it); the kept worker (FadeSession) is let go when that is the model it loaded."""
    model = prop_dir / glb
    unpainted = model.with_name(projects.UNPAINTED_MODEL)
    _let_go_of(prop_dir, glb)
    if not unpainted.is_file():
        _link(model, unpainted)                 # (the painted model is written under a new name, then moved)
    worker = Worker()
    try:
        worker.call({"cmd": "hand_paint", "model": str(unpainted), "patch": str(patch), "width": width,
                     "height": height, "layer": str(model.with_name(projects.HAND_PAINT)), "out": str(model)})
    finally:
        worker.stop()
        _let_go_of(prop_dir, glb)               # (one that read the model meanwhile: a repaint's, kept again)


def hand_paint_map(prop_dir: Path, glb: str, painting: Path, width: int, height: int, kind: str) -> None:
    """A hand painting of another map than the base colour (`kind`: "orm", "normal", "emissive"; `painting` raw RGBA
    of the whole texture) saved into the step `glb`: into its model and into the model as it was made beside it
    (projects.UNPAINTED_MODEL, where the base colour's paint layer goes over again): every model Omni-Texture makes
    while the step is shown holds it (maps_model), a new job's too."""
    from .. import exports

    model = prop_dir / glb
    unpainted = model.with_name(projects.UNPAINTED_MODEL)
    _let_go_of(prop_dir, glb)
    exports.run_model_repaint_worker([model, *([unpainted] if unpainted.is_file() else [])], painting, width, height,
                                     kind)


def steps_after(block: Mapping[str, Any], glb: str) -> list[str]:
    """The prop's results to step through once `glb` follows the one it shows now: those up to that one (what was
    taken back with Ctrl+Z before is gone), then `glb`; the newest MAX_STEPS."""
    now = block.get("glb")
    steps = [s for s in block.get("steps") or [] if isinstance(s, str)]
    steps = steps[:steps.index(now) + 1] if now in steps else [now] if isinstance(now, str) else []
    return [*steps, glb][-MAX_STEPS:]


def _repaint_load(src: Path, work: Path) -> dict[str, Any]:
    """The worker's load for a repaint: it looks through the page's camera alone, so nothing is shared out
    between the stage's (one is named: a load has at least one)."""
    return {"cmd": "load", "glb": str(src), "work": str(work), "size": SIZE, "views": 1, "plan": False}


async def _restored(ctx: StageContext, worker: Worker, body: dict[str, Any], answer: Path) -> float:
    """Qwen-Image's picture of what the artist masked, as it comes (never drawn again), into `answer` -> how much
    of the mask's shape it still has (the worker's "left": over MASK_LEFT, the artist is told)."""
    from .qwen import generate

    sub = dataclasses.replace(ctx, report=lambda f, m: ctx.report(
        0.9 * max(0.0, min(1.0, f)), f"Painting what you masked\n{m}"))
    result = await generate(sub, body)
    drawn = [Path(p) for p in result.get("images") or [] if Path(p).is_file()]
    if not drawn:
        raise StageError("Qwen-Image made no picture of what you masked. Try again.")
    os.replace(drawn[0], answer)
    judged = await asyncio.to_thread(worker.call, {"cmd": "left", "picture": str(answer)})
    return judged["left"]


def _example_kept(prop_dir: Path, picture: Path) -> Path:
    """Where a prop's own picture is kept with its lighting taken off: one file per picture as it is now (its
    name, size and time of writing), so a picture drawn anew gets a file of its own - beside the one of the
    picture as it was, which the repaints made with it still name (what Qwen-Image was given)."""
    stat = picture.stat()
    return prop_dir / EXAMPLES / f"{picture.stem}-{stat.st_size:x}-{stat.st_mtime_ns:x}.png"


async def _example_delit(ctx: StageContext, line: _Line, picture: Path,
                         model: str) -> asyncio.Future[tuple[Path, bool]]:
    """A repaint's example - the prop's own picture `picture` - with its lighting taken off, so that it shows
    the prop as flat as the texture Qwen-Image restores -> under way: (the picture to show, whether its lighting
    is off). Made once per picture and kept (EXAMPLES): the next repaint from that side finds it, one from
    another side makes that side's. Without the add-on, or when the pass fails, the picture goes as it is (the
    artist is told of a failure; nothing is kept, so the next repaint tries again).
    What the worker does for it is asked before this returns: the pass then runs on the card while the worker
    takes the caller's next command."""
    from .qwen import albedo_ready              # the Qwen adapter imports this module

    answer: asyncio.Future[tuple[Path, bool]] = asyncio.get_running_loop().create_future()
    kept = _example_kept(ctx.prop_dir, picture)
    if kept.is_file():
        answer.set_result((kept, True))
    elif not await albedo_ready(ctx):
        answer.set_result((picture, False))
    else:
        ctx.report(0.02, "Taking the lighting off the example picture…")
        # Scratch files of this pass alone: one left at work behind a look that failed may still run when the
        # artist's next try asks for the same picture.
        own = f"{kept.stem}.{random.randrange(16 ** 8):08x}"
        ready, made = kept.with_name(own + ".fit.png"), kept.with_name(own + ".tmp.png")
        # (apart: a picture that cannot be fitted costs the repaint its example's lighting, not its look)
        fitted = line.ask({"cmd": "fit", "picture": str(picture.resolve()), "out": str(ready), "most": SIZE,
                           "step": COPY_STEP}, apart=True)
        answer = asyncio.ensure_future(_lighting_off_example(ctx, fitted, ready, made, kept, picture, model))
        answer.add_done_callback(_quiet)        # (behind a look that failed, nobody reads it)
    return answer


async def _lighting_off_example(ctx: StageContext, fitted: asyncio.Future[dict[str, Any]], ready: Path, made: Path,
                                kept: Path, picture: Path, model: str) -> tuple[Path, bool]:
    """_example_delit's pass: `ready` (the picture fitted, once `fitted` says so) through the albedo add-on into
    `made`, which becomes `kept`."""
    from .qwen import albedo

    try:
        await fitted
        await albedo(ctx, ready, made, model)
        os.replace(made, kept)
    except ToolNeedsRestart:
        raise
    except (StageError, OSError) as exc:
        words = f"The example picture's lighting could not be taken off, so it was shown as it is. {exc}"
        log.warning("Omni-Texture: %s", words)
        if ctx.warn is not None:
            ctx.warn(words)
        return picture, False
    finally:
        for scratch in (ready, made):
            scratch.unlink(missing_ok=True)
    return kept, True


async def retouch(ctx: StageContext, prop: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """What the artist masked on the model the prop shows (an Omni-Texture, or the 3D model's own texture:
    begin_own), painted again through the page's camera -> the patch for prop["omnitexture"]: the new "glb", "steps", "repaints" and "bases" (records_after), "stats" (the
    result's own, with "retouch": what was done), "stale" as it was."""
    block = prop.get("omnitexture") or {}
    glb_rel = block.get("glb")
    src = ctx.abs(glb_rel) if glb_rel else None
    if src is None or not src.is_file():
        raise StageError(NO_RESULT)
    ask = retouch_camera(params.get("retouch"))
    camera = {key: ask[key] for key in CAMERA if key in ask}
    mask = ctx.abs(projects.OMNITEXTURE_MASK)
    if ask["mask"] != projects.OMNITEXTURE_MASK or mask is None or not mask.is_file():
        raise StageError(BAD_RETOUCH)
    started = time.monotonic()
    folder = _next_folder(ctx.prop_dir / FOLDER)
    work = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(work, ignore_errors=True)
    inputs = work / projects.RETOUCH_FOLDER
    out_dir = inputs / "drawn"
    out_dir.mkdir(parents=True)
    model = model_of(prop)
    # A seed of its own each time: masked and rendered again, the same place comes out another way.
    seed = int((params or {}).get("seed") or 0) or random.randrange(1, 2 ** 31)
    ctx.report(0.0, "Reading the 3D model…")
    try:
        session = await asyncio.to_thread(_session_taken, ctx.prop_dir, _one_surface(block), glb_rel)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    worker, line = session.worker, _Line(session.worker)
    laid = False                        # (its picture on what the worker holds: no longer the model shown)
    try:
        shutil.copyfile(mask, inputs / projects.REPAINT_MASK)
        # (a prop without pictures of its own: no example)
        await cut_slices(line, ctx.prop_dir, prop)
        example = example_from(ctx, prop, camera["forward"]) or (None, None)
        # The example's lighting comes off on the card - once per picture - while the worker looks. A look that
        # fails is told at once: the pass ends behind it, and what it made is kept for the next try.
        showing = await _example_delit(ctx, line, example[1], model) if example[1] is not None else None
        look = await line.call({"cmd": "look", "mask": str(inputs / projects.REPAINT_MASK), "size": SIZE, **camera,
                                "smooth": "smooth" in ask})
        given = {}
        for key, kept in RETOUCH_PICTURES:
            os.replace(look[key], inputs / kept)
            given[key] = str((inputs / kept).resolve())
        os.replace(look["redrawn"], inputs / REDRAWN)
        shown, delit = await showing if showing is not None else (None, False)
        mirrored = shown is not None and behind(example[0], camera["forward"])
        if mirrored:
            flipped = await line.call({"cmd": "mirror", "picture": str(shown.resolve()),
                                       "out": str(inputs / EXAMPLE_MIRRORED)})
            shown = Path(flipped["picture"])
        body = _body(str((params or {}).get("prompt") or "").strip() or retouch_prompt(ask.get("words", "")),
                     [*given.values(), *([str(shown.resolve())] if shown else [])],
                     given["viewport"], SIZE, out_dir, model, seed,
                     ctx.preview is not None, RETOUCH_STRENGTH, redrawn=str((inputs / REDRAWN).resolve()))
        answer = inputs / "answer.png"
        left = await _restored(ctx, worker, body, answer)
        shutil.rmtree(out_dir, ignore_errors=True)
        # ("tries": the pictures made, as older repaints made several; the page reads it)
        record = {**_record(body, inputs, ctx.prop_dir),
                  "retouch": {**camera, "masked": look["masked"], "seen": look["seen"], "from": glb_rel,
                              "example": example[0], "mirrored": mirrored, "delit": delit,
                              "tries": [{"seed": seed, "left": left}],
                              **({"smooth": True} if "smooth" in ask else {})}}
        (inputs / "request.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        project = {"cmd": "repaint", "picture": str(answer), "keep": str(inputs / projects.REPAINT_PICTURE),
                   "layer": str(inputs / projects.REPAINT_LAYER)}
        warnings = [words for told, words in ((look["seen"] < OUT_OF_SIGHT * look["masked"], OUT_OF_SIGHT_WARNING),
                                              (left > MASK_LEFT, MASK_LEFT_WARNING)) if told]
        for words in warnings:
            if ctx.warn is not None:
                ctx.warn(words)
        warning = " ".join(warnings) or None
        ctx.report(0.95, "Painting it onto the model…")
        if ctx.release is not None:
            ctx.release(FINISHING)          # the last answer is in: the next job may draw meanwhile
        laid = True
        painting = line.ask(project)
        finishing = line.ask({"cmd": "finish", "out": str(work / "omnitexture.glb"),
                              "maps": str(maps_model(ctx.prop_dir, block)), "tone": False})
        painted = await painting
        ctx.report(0.98, FINISHING)
        await finishing
        os.replace(work, folder)
        new_glb = ctx.rel(folder / "omnitexture.glb")
    except BaseException:
        line.drop()
        # The worker stays for the artist's next try while it still holds the model shown (a mask out of sight,
        # a cancel while Qwen-Image drew); with its picture half on, it goes.
        await asyncio.to_thread(_session_back, session, None if laid else glb_rel)
        shutil.rmtree(work, ignore_errors=True)
        raise
    # The worker stays for the next repaint or fade, holding the model it just made (read behind the answer).
    kept_again = asyncio.get_running_loop().run_in_executor(None, _session_back, session, new_glb)
    _stopping.add(kept_again)
    kept_again.add_done_callback(_stopping.discard)
    kept_again.add_done_callback(_quiet)
    mask.unlink(missing_ok=True)
    ctx.report(1.0, "Painted again.")
    if ctx.cancelled():                 # a cancel after the picture: made in full all the same, and saved
        ctx.completed = True
    stats = dict(block.get("stats") or {})
    stats["retouch"] = {"folder": ctx.rel(folder / projects.RETOUCH_FOLDER), "painted": painted.get("painted"),
                        "masked": look["masked"], "seen": look["seen"], "seed": seed,
                        "seconds": round(time.monotonic() - started, 1),
                        "warning": warning}
    steps = steps_after(block, new_glb)
    held = [*_repaints(block).values(), projects.repaint_record(new_glb, under=glb_rel)]
    return {"glb": new_glb, "steps": steps, **records_after(steps, held, block.get("bases") or []),
            "stats": stats, "stale": block.get("stale") is True}


def _signature(path: Path) -> tuple[int, int]:
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return 0, -1
