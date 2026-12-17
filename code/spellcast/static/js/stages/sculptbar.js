// The sculpting brushes of the 3D stage's viewport (sculpt3d.js puts them on the model, sculpt.js moves its
// vertices): Smooth rounds off the flat facets a generated model sometimes has, Sharpen makes a soft edge crisp. In
// the viewport's bottom-right corner, laid out as the painting tools of Projection are (paintbar.js, whose looks it
// shares): on a glass the brush's size and strength; rising from its right end the tools - Orbit (no brush: the left
// button turns the view again), Light, Smooth, Sharpen; to the glass's left, in two lines, how to use the tool that
// is up. While a brush is up the left button sculpts; Alt + left, the middle and the right button still move the
// camera. Shift + moving sideways over the model sizes the brush, as it does the painting brushes and the Images
// picture's. The light goes round the model with the pointer while the Light tool is up and the left button down,
// and with any tool while Ctrl is held and the pointer moves (raking light shows what a brush did); where the
// artist left it, it stays from prop to prop in this stage, and the other stages have their light as ever. The tool
// stays from prop to prop too, until a job makes 3D models: what it makes comes up under Orbit.
// Ctrl+Z / Ctrl+Y take strokes back and bring them back; the shape is saved into the model's file a moment after
// each change, and "Reset shape" gives the model back the shape it was made with.

import { ApiError, api, propApi, putBytes } from '../api.js';
import { replaceProp } from '../actions.js';
import { h, isTextField } from '../dom.js';
import { icon } from '../icons.js';
import { pending } from '../pending.js';
import { ACTIVE_JOB, bump, on, projectId, store } from '../store.js';
import { confirmDialog, dialogOpen, toast } from '../ui.js';
import { isNewest, isUndoKey, undoList } from '../undo.js';
import { ringCursor } from './marks.js';
import { DEFAULT_SIZE, dragSize, posToSize, sizeToPos } from './paintstroke.js';
import { undoKey } from './strokes.js';

const SAVE_DELAY = 1500;         // ms of quiet after a change before the shape is saved
const RETRY = [3000, 30000];     // a save refused for now (the prop at work, the hub away) is tried again: first after, at most every
const FOR_NOW = (e) => e instanceof ApiError && (e.status === 423 || e.status === 0 || e.status >= 500);
const MAX_CURSOR = 120;          // browsers draw a cursor up to 128 px; a bigger brush gets a drawn ring
const NAV = ['Orbit: middle or left drag · Pan: right drag', 'Zoom: wheel · F: frame · Ctrl + move: turn the light'];
const KEYS = 'Shift + move sideways: brush size · Ctrl + move: light · Alt or middle drag: orbit · Ctrl+Z: undo · Esc: put it down';
export const HINTS = {
  light: ['Light: drag over the model to turn the light round it', 'Ctrl + move does the same with any tool · Alt or middle drag: orbit · Esc: put it down'],
  smooth: ['Smooth: drag over flat facets to round them · a larger brush rounds larger facets', KEYS],
  sharpen: ['Sharpen: drag along a soft edge to make it crisp · a large brush also closes narrow faces beside it', KEYS],
};
const RESET = 'Reset shape: the model gets back the shape it was made with';
const LIGHT = 'Light: drag over the model to turn the light round it (Ctrl + move does it with any tool; double-click: the light as it was)';
const LIGHT_SLACK = 3;           // px the pointer goes with Ctrl held before the light follows (Ctrl+Z with a restless hand)

// The tool that is up ('light', a brush - 'smooth', 'sharpen' - or none) and the brush as the artist set it, and how
// far they turned the light ([x, y, z, w]; none: not at all): kept from prop to prop while the page is open.
const brush = { tool: null, size: DEFAULT_SIZE * 2, strength: 0.5 };
const light = { turned: null };

// A job that makes 3D models - the 3D stage's, a refinement - puts the tool down: no model shows while it works, and
// the one it makes comes up under Orbit, whatever was up on the model before.
on('jobs', () => {
  if (store.jobs.some((job) => job.stage === 'mesh' && ACTIVE_JOB.has(job.status))) brush.tool = null;
});

// Saves under way, and (pending.js) models with changes still to save: closing the page then asks first.
const saving = new Set();
globalThis.addEventListener?.('beforeunload', (e) => {
  if (!saving.size && !pending.size) return;
  pending.flushAll();
  e.preventDefault();
});

/** A stroke is being saved or waits to be: no moment to load a whole model beside it (thumbs.js). */
export const sculptingNow = () => saving.size > 0 || pending.size > 0;

/**
 * Saves one model's shape: a moment after each change (schedule), or at once (flush). One save at a time; a model
 * made again meanwhile, or gone, is given up (the hub says so once); a save refused only for now - a job of the prop
 * at work, the hub not answering - is tried again by itself, said once. Exported for the tests.
 * put({project, propId, glb}, shape) -> the prop as the hub has it after the save; say(words): a save that failed.
 */
export function createShapeSaver({ project, propId, glb, session, put = putShape, say = (words) => toast(words, 'error') }) {
  let timer = 0;
  let running = null;
  let gaveUp = false;
  let wait = 0;                       // ms until the next try of a save refused for now (0: none was)
  const saver = { done: null };       // done(): called after each save, for whoever shows "Saving..."
  const dirty = () => !gaveUp && !session.dead && session.version !== session.saved;

  async function save() {
    while (dirty()) {
      const version = session.version;
      try {
        const prop = await put({ project, propId, glb }, session.shape());
        session.saved = version;
        wait = 0;
        if (prop && projectId() === project) replaceProp(prop);
      } catch (e) {
        console.warn(e);
        if (!FOR_NOW(e)) gaveUp = true;
        if (gaveUp || !wait) say(e?.message || String(e));
        if (!gaveUp) {
          pending.add(flush);       // still to save, however the save was asked for
          wait = Math.min(RETRY[1], wait ? wait * 2 : RETRY[0]);
          clearTimeout(timer);
          timer = setTimeout(flush, wait);
        }
        break;
      }
    }
    if (!dirty()) pending.delete(flush);
    saver.done?.();
  }

  function flush() {
    clearTimeout(timer);
    timer = 0;
    if (!running) {
      running = save().finally(() => {
        saving.delete(running);
        running = null;
      });
      saving.add(running);
    }
    return running;
  }

  saver.schedule = () => {
    if (!dirty()) return;
    pending.add(flush);
    clearTimeout(timer);
    timer = setTimeout(flush, SAVE_DELAY);
  };
  saver.flush = () => (dirty() || running ? flush() : Promise.resolve());
  return saver;
}

function putShape({ project, propId, glb }, shape) {
  const query = `glb=${encodeURIComponent(glb)}&vertices=${shape.vertices}`;
  return putBytes(`${propApi(project, propId)}/mesh/shape?${query}`, shape.data);
}

/**
 * busy() -> true while the stage works on the model: no stroke begins, Ctrl+Z / Ctrl+Y wait. brushUp() follows a
 * click on Smooth or Sharpen that takes the brush up (the stage shows the bare shape: the map view None).
 * Returns {el (the layer over the viewport), bind({viewer, project, propId, glb, sculpted}), unbind(), flush(),
 * forget(), destroy()}.
 */
export function createSculptBar({ busy = () => false, brushUp = () => {} } = {}) {
  let viewer = null;
  let sculptor = null;      // sculpt3d.js's, once a brush was taken up on this viewer
  let binding = null;       // {project, propId, glb, sculpted}
  let loading = null;       // sculpt3d.js on its way
  let pointer = null;       // the pointer over the model (client px), for the drawn ring
  let cursorSize = 0;
  let resetting = false;    // "Reset shape" is on its way: no stroke, no Ctrl+Z until the model is shown anew
  let sizing = null;        // {x, start} while Shift is held over the model
  let lighting = null;      // {x, y, going} while Ctrl is held over it: where the pointer was, and that the light follows

  const slider = (key, toPos, fromPos, title, text) => {
    const input = h('input', { type: 'range', class: 'range pt-size', min: 0, max: 1000, value: toPos(brush[key]), title, 'aria-label': title.split(':')[0] });
    const show = () => {
      input.value = toPos(brush[key]);
      input.style.setProperty('--fill', `${input.value / 10}%`);
      input.setAttribute('aria-valuetext', text(brush[key]));
      setCursor();
    };
    input.addEventListener('input', () => {
      brush[key] = fromPos(+input.value);
      show();
    });
    input.addEventListener('pointerup', () => input.blur());   // Ctrl+Z belongs to the viewer again
    show.el = input;
    input.style.setProperty('--fill', `${input.value / 10}%`);
    input.setAttribute('aria-valuetext', text(brush[key]));
    return show;
  };
  const showSize = slider('size', sizeToPos, posToSize, 'Brush size', (v) => `${v} pixels`);
  const showStrength = slider('strength', (v) => Math.round(v * 1000), (pos) => pos / 1000,
    'Strength: how much one pass of the brush does', (v) => `${Math.round(v * 100)} percent`);
  const status = h('span', { class: 'pt-status', hidden: true }, 'Saving…');
  const reset = h('button', { type: 'button', class: 'pt-flag sc-reset', hidden: true, title: RESET, 'aria-label': RESET, onclick: () => resetShape() },
    icon('reset'));
  const bar = h('div', { class: 'pt-bar' }, status, h('span', { class: 'sc-label' }, 'Size'), showSize.el,
    h('span', { class: 'sc-label' }, 'Strength'), showStrength.el, reset);

  const tool = (name, glyph, title) => h('button', {
    type: 'button', class: 'pt-tool', title, 'aria-label': title.split(':')[0], onclick: () => pick(brush.tool === name ? null : name),
  }, icon(glyph));
  const orbit = h('button', {
    type: 'button', class: 'pt-tool', title: 'Orbit: put the brush down, so the left button turns the view again (Esc)',
    'aria-label': 'Orbit', onclick: () => pick(null),
  }, icon('orbit'));
  const lamp = tool('light', 'light', LIGHT);
  lamp.addEventListener('dblclick', () => turnedTo(null));
  const smooth = tool('smooth', 'smooth', 'Smooth: round off flat facets and steps');
  const sharpen = tool('sharpen', 'sharpen', 'Sharpen: make a soft edge crisp');
  const tools = h('div', { class: 'pt-tools' }, orbit, lamp, smooth, sharpen);
  const lines = [h('span'), h('span')];
  const hint = h('div', { class: 'pt-hint' }, ...lines);
  const ring = h('div', { class: 'pt-ring', hidden: true });
  const el = h('div', { class: 'pt-layer', hidden: true }, ring, h('div', { class: 'pt-dock' }, tools, h('div', { class: 'pt-row sc-row' }, hint, bar)));

  /** The brush up on the model bound here (none while its code loads or the model cannot be sculpted). */
  const toolUp = () => (sculptor && binding && brush.tool !== 'light' ? brush.tool : null);
  const lightUp = () => !!binding && brush.tool === 'light';

  /** The light as far round the model as `turn` says (none: as it was made), here and for the props to come. */
  function turnedTo(turn) {
    light.turned = turn;
    viewer?.setLightTurn(turn);
  }
  const session = (make = false) => (binding ? sculptor?.session(make) || null : null);

  /** The model's saver (one for as long as the model is in the viewer), telling this bar of its saves. */
  function saver(s) {
    s.saver ||= createShapeSaver({ ...binding, session: s });
    s.saver.done = sync;
    return s.saver;
  }

  function changed() {
    const s = session();
    if (!s) return;
    saver(s).schedule();
    sync();
  }

  /** Takes a brush up (null: puts it down). The first one loads the brushes' code and readies the model. */
  async function pick(name) {
    brush.tool = name;
    if (name === 'light') return sync();
    if (name && viewer && !sculptor) {
      loading ||= import('../sculpt3d.js');
      const mine = viewer;
      const { createSculptor } = await loading;
      if (viewer !== mine || sculptor) return sync();
      sculptor = createSculptor(viewer, {
        tool: () => toolUp(), size: () => brush.size, strength: () => brush.strength, busy: () => busy() || resetting,
        strokeStart: () => el.classList.add('working'), strokeEnd: () => el.classList.remove('working'), changed,
      });
    }
    if (name && sculptor && !sculptor.session(true)) {      // a model the brushes cannot move
      toast(sculptor.why, 'warn');
      brush.tool = null;
    }
    if (toolUp()) brushUp();
    sync();
  }

  function sync() {
    const up = toolUp() || (lightUp() ? 'light' : null);
    for (const [button, name] of [[lamp, 'light'], [smooth, 'smooth'], [sharpen, 'sharpen']]) {
      button.classList.toggle('on', up === name);
      button.setAttribute('aria-pressed', String(up === name));
    }
    orbit.setAttribute('aria-pressed', String(!up));
    const words = up ? HINTS[up] : NAV;
    lines.forEach((line, i) => { line.textContent = words[i] || ''; });
    hint.classList.toggle('active', !!up);
    if (viewer) {
      viewer.holdLight = !!up;                // a light circling the model while it is sculpted, or placed, only distracts
      viewer.lightDrag = up === 'light';
    }
    const s = session();
    status.hidden = !s || s.version === s.saved;
    reset.hidden = !binding?.sculpted && !(s && s.version);
    cursorSize = 0;
    setCursor();
  }

  // ---- the cursor: a ring of the brush's size ------------------------------------------------------------
  function setCursor() {
    const canvas = viewer?.renderer?.domElement;
    if (!canvas) return;
    if (!toolUp()) {
      canvas.style.cursor = lightUp() ? 'move' : '';
      ring.hidden = true;
      return;
    }
    const d = Math.max(6, Math.round(brush.size));
    if (d === cursorSize) return;
    cursorSize = d;
    canvas.style.cursor = d <= MAX_CURSOR ? ringCursor(d) : 'crosshair';
    ring.style.setProperty('--d', `${d}px`);
    place();
  }

  /** The drawn ring (a brush too big for a cursor) follows the pointer. */
  function place() {
    const box = ring.parentElement?.getBoundingClientRect();
    ring.hidden = !(toolUp() && pointer && box) || cursorSize <= MAX_CURSOR;
    if (!ring.hidden) ring.style.transform = `translate(${pointer.x - box.left}px, ${pointer.y - box.top}px)`;
  }
  const onMove = (e) => {
    pointer = e.target === viewer?.renderer?.domElement ? { x: e.clientX, y: e.clientY } : null;
    // Shift + moving sideways over the model: the brush's size (no button down: a drag with Shift moves the camera).
    if (pointer && e.shiftKey && !e.buttons && toolUp() && !sculptor.sculpting()) {
      sizing ||= { x: e.clientX, start: brush.size };
      brush.size = dragSize(sizing.start, e.clientX - sizing.x);
      showSize();
    } else {
      sizing = null;
    }
    // Ctrl + moving over the model: the light goes round it (no button down: a drag with Ctrl zooms).
    if (pointer && e.ctrlKey && !e.buttons && viewer && binding && !sculptor?.sculpting()) {
      lighting ||= { x: e.clientX, y: e.clientY, going: false };
      lighting.going ||= Math.hypot(e.clientX - lighting.x, e.clientY - lighting.y) >= LIGHT_SLACK;
      if (lighting.going) {
        viewer.turnLight(e.clientX - lighting.x, e.clientY - lighting.y);
        lighting.x = e.clientX;
        lighting.y = e.clientY;
      }
    } else {
      lighting = null;
    }
    // Where the light is now is kept for the props to come (the Light tool's own drag is the viewer's: lightDrag).
    if (viewer && binding && (lighting?.going || (lightUp() && e.buttons))) light.turned = viewer.lightTurn.toArray();
    place();
  };

  function onKey(e) {
    if (e.key === 'Shift') {
      if (e.type === 'keyup') sizing = null;
      return;
    }
    if (e.type !== 'keydown' || !binding || dialogOpen() || isTextField()) return;
    if (e.key === 'Escape' && (lightUp() || (toolUp() && !sculptor.sculpting()))) {
      pick(null);
      e.preventDefault();
      return;
    }
    if (!sculptor) return;
    const which = isUndoKey(e) ? 'undo' : undoKey(e) === 'redo' ? 'redo' : null;
    const s = session();
    if (!which || !s || sculptor.sculpting() || busy() || resetting) return;
    if (which === 'undo' ? !isNewest(s.newest()) : !s.redone.length) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    if (s.step(which)) {
      viewer.redraw();
      changed();
    }
  }

  /** The model's file holds another shape than the one on screen now: nothing of this one is ever saved again. */
  function forget() {
    const s = session();
    if (s) s.dead = true;
  }

  async function resetShape() {
    const mine = binding;
    if (!mine || busy() || resetting || sculptor?.sculpting()) return;
    if (!(await confirmDialog({
      title: 'Give the model back the shape it was made with?', ok: 'Reset shape',
      message: 'Everything the Smooth and Sharpen brushes did to this model goes.',
    })) || binding !== mine) return;
    resetting = true;
    const s = session();
    try {
      // What the brushes did last goes into the file first: the hub then has the shape it was made with beside it.
      await s?.saver?.flush();
      const prop = await api('DELETE', `${propApi(mine.project, mine.propId)}/mesh/shape?glb=${encodeURIComponent(mine.glb)}`);
      forget();                       // the model on screen holds the sculpted shape, ...
      bump('mesh', mine.propId);      // ... and the stage loads the file anew (bind() ends the reset)
      if (prop && projectId() === mine.project) replaceProp(prop);
    } catch (e) {
      resetting = false;
      toast(e?.message || String(e), 'error');
    }
  }

  const stopList = undoList(() => session()?.newest() || 0);
  document.addEventListener('keydown', onKey, true);
  document.addEventListener('keyup', onKey, true);
  document.addEventListener('pointermove', onMove);

  return {
    el,
    /** The model `glb` of the prop is on `viewer` (binding.sculpted: its file holds a sculpted shape). */
    bind(next) {
      const { viewer: v, ...rest } = next;
      if (viewer && viewer !== v) this.unbind();
      viewer = v;
      binding = rest;
      resetting = false;
      el.hidden = false;
      viewer.setLightTurn(light.turned);
      if (brush.tool && !sculptor) pick(brush.tool);      // the brush kept from the prop before
      else if (brush.tool && sculptor && !sculptor.session(true)) brush.tool = null;
      sync();
    },
    unbind() {
      const s = session();
      if (s) saver(s).flush();
      sculptor?.detach();
      sculptor = null;
      if (viewer) {
        viewer.holdLight = viewer.lightDrag = false;
        viewer.setLightTurn(null);              // the other stages have their light as ever
        viewer.renderer.domElement.style.cursor = '';
      }
      viewer = binding = pointer = sizing = lighting = null;
      el.hidden = true;
    },
    /** Resolves once the shape on screen is in its file (before a save into the export folder, or a job). */
    flush() {
      const s = session();
      return s ? saver(s).flush() : Promise.resolve();
    },
    /** The stage put another model into the file (3D-Refine: another of the prop's kept models) and loads it anew. */
    forget,
    destroy() {
      this.unbind();
      stopList();
      document.removeEventListener('keydown', onKey, true);
      document.removeEventListener('keyup', onKey, true);
      document.removeEventListener('pointermove', onMove);
    },
  };
}
