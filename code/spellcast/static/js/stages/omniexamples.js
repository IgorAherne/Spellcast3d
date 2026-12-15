// The pictures Omni-Texture goes by for one prop, at the top of the stage's right panel: four slots - Front, Back,
// "← Left", "Right →", as Images' Multi-view has them (importpanel.js), smaller. A slot shows what the next painting
// is shown of that side: the prop's own picture (one its 3D model was made from, or for a model made from the front
// view alone the prop's view of that side; a slice as that part of its sheet), or one the artist gave here in
// its place - for a model of their own, which has no pictures, or because another says more. A picture given here
// leaves the prop's pictures, its 3D model and what was made from them as they are. 3D-Refine's panel shows the Front
// and Back slots (its own words): the same pictures, which Hi3D reads a refined shape by in turn (rules.js refineSide),
// the one whose turn is next marked. The hub says what the slots show (GET .../omnitexture/examples:
// adapters/omnitexture.py examples_shown) and keeps what is given (PUT / DELETE .../omnitexture/examples/<side>).

import { api, propApi, putBytes } from '../api.js';
import { replaceProp } from '../actions.js';
import { dropTarget, h } from '../dom.js';
import { icon } from '../icons.js';
import { getProp, jobFor, projectId } from '../store.js';
import { attempt, toast } from '../ui.js';
import { SLOTS, choosePicture, facingIcon, notAnImage, pastePicture, thumb } from './importpanel.js';
import { REFINE_SIDES, viewsSignature } from './rules.js';

const TITLE = 'Will use these for inspiration when omni-texturing:';
const HINT = 'At least the front is needed: click or drag-drop an image. Front will be shown in full res, if you give only 3 images';
const NEEDS_FRONT = 'Add the Front picture: Omni-Texture needs that one at least to go by.';
const PAINTING = 'This prop is being painted: its pictures can be changed once that is done.';
const MAKING = 'This prop’s 3D model is being made or refined, by its Front or Back picture: those can be changed once that is done.';
const SAVING = 'Wait a moment: the last picture is still being added.';
/** Who goes by a picture given for `side`: 3D-Refine too has Hi3D read a shape by the Front and Back ones. */
const usedBy = (side) => (REFINE_SIDES.includes(side) ? 'Omni-Texture and 3D-Refine' : 'Omni-Texture');

/** What the hub is asked anew for: the prop's own pictures, its 3D model and what was given here, as one text. */
const examplesKey = (p) => JSON.stringify([p.images?.chosen, viewsSignature(p.images?.views), p.mesh?.glb,
  p.mesh?.source, !!jobFor('mesh', p.id), p.omnitexture?.settings?.examples]);

/**
 * The box for the prop `propId`. Nothing of a side changes while the hub would refuse it (held), nor while busy()
 * (what the stage alone knows of: a job it is about to start). sides: the slots shown (all four at first); title,
 * hint, note: the box's words (Omni-Texture's at first; the note shows while there is no Front picture). next(p):
 * the side whose slot is marked as the one read next, with nextHint as the mark's tooltip (none at first); onShown():
 * the hub said anew what the slots show. Returns {el, shows(side): that slot holds a picture, update(p): follows the
 * prop, destroy()}.
 */
export function createExamplesBox(propId, {
  busy = () => false, sides = SLOTS.map((slot) => slot.view), title = TITLE, hint = HINT, note: needsFront = NEEDS_FRONT,
  next = () => null, nextHint = '', onShown = () => {},
} = {}) {
  const project = projectId();
  const url = `${propApi(project, propId)}/omnitexture/examples`;
  let shown = [];        // what the hub says the slots show: [{side, path, given}]
  let asked = null;      // examplesKey() of the prop when the hub was last asked
  let reading = 0;       // the newest reading (an older answer is dropped)
  let working = false;   // a picture is on its way to the hub, or out of it
  let drawn = null;
  let dead = false;

  const slots = h('div', { class: 'ot-slots' });
  const note = h('p', { class: 'ip-note warn', hidden: true }, icon('alert'), needsFront);
  const el = h('div', { class: `ot-given${sides.length === 2 ? ' two' : ''}` },
    h('div', { class: 'ot-given-title' }, title), h('div', { class: 'hint' }, hint), slots, note);
  const shows = (side) => shown.some((e) => e.side === side);

  /** The hub's answer to a reading or a change: the slots follow, and the prop when the change made it anew. */
  function took(said) {
    reading += 1;
    shown = Array.isArray(said?.examples) ? said.examples : [];
    if (said?.prop && projectId() === project) {
      asked = examplesKey(said.prop);      // (what follows from it is on screen already)
      replaceProp(said.prop);
    }
    draw();
    onShown();
  }

  async function read() {
    const mine = ++reading;
    let said = null;
    try {
      said = await api('GET', url);
    } catch {
      return;                              // (the next change of the prop asks again)
    }
    if (!dead && mine === reading) took(said);
  }

  /**
   * Why the picture of `side` cannot change now ('' when it can), as the hub refuses it (server.py check_steps_stay,
   * check_shape_pictures_stay): the prop is being painted, or - the Front and Back ones - a 3D job of the prop reads
   * a shape by one of them.
   */
  const held = (side) => (jobFor('omnitexture', propId) || busy() ? PAINTING
    : REFINE_SIDES.includes(side) && jobFor('mesh', propId) ? MAKING : '');

  /** One change of the picture given for `side`: the slots wait for it, a failure shows as a toast. */
  async function change(side, fn) {
    const why = working ? SAVING : held(side);
    if (dead || why) {
      if (why) toast(why, 'warn');
      return;
    }
    working = true;
    draw();
    const said = await attempt(fn);
    working = false;
    if (dead) return;
    if (said) took(said);
    else draw();
  }
  const give = (side, file) => change(side, () => putBytes(`${url}/${side}`, file));
  const take = (side) => change(side, () => api('DELETE', `${url}/${side}`));

  function card(p, slot, off, marked) {
    const have = shown.find((e) => e.side === slot.view);
    const use = (file) => give(slot.view, file);
    const zone = h('button', {
      type: 'button', class: 'ot-slot-zone', disabled: off, onclick: () => choosePicture(use),
      title: !have ? `${slot.label}: choose a picture, or drop one here`
        : have.given ? `${slot.label}: the picture you gave. Click to use another.`
          : `${slot.label}: the prop’s own picture. Click to give ${usedBy(slot.view)} another in its place.`,
      'aria-label': have ? `${slot.label}: use another picture` : `${slot.label}: choose a picture`,
    }, have
      ? thumb(p, have.path, Array.isArray(have.rect) ? have.rect : null, have.path.split('/')[0])
      : slot.view === 'left' || slot.view === 'right' ? facingIcon(slot.view) : icon('upload'));
    const out = `Take your ${slot.label} picture out (the prop’s own comes back, when it has one)`;
    const el = h('div', { class: `ot-slot${have ? ' filled' : ''}${marked ? ' next' : ''}`, 'data-view': slot.view },
      zone,
      have?.given ? h('span', { class: 'ot-slot-tag', title: `You gave this picture, for ${usedBy(slot.view)} alone` }, 'yours') : null,
      have?.given ? h('button', { type: 'button', class: 'ip-x', title: out, 'aria-label': out, disabled: off, onclick: () => take(slot.view) },
        icon('x')) : null,
      h('span', { class: 'ot-slot-name', title: slot.hint }, slot.label,
        marked ? h('span', { class: 'ot-slot-next', title: nextHint }, 'next') : null),
      h('button', {
        type: 'button', class: 'btn ghost small ip-paste', disabled: off, onclick: () => pastePicture(use),
        title: `Use the picture you copied as the ${slot.label} one`,
      }, 'Paste'));
    dropTarget(el, use, notAnImage);
    return el;
  }

  function draw() {
    const p = getProp(propId);
    if (dead || !p) return;
    const mine = SLOTS.filter((slot) => sides.includes(slot.view));
    const off = mine.map((slot) => working || !!held(slot.view));
    const marked = next(p);
    const key = JSON.stringify([off, shown, marked]);
    if (key === drawn) return;
    drawn = key;
    slots.replaceChildren(...mine.map((slot, i) => card(p, slot, off[i], slot.view === marked)));
    note.hidden = shows('front');
  }

  return {
    el,
    shows,
    update(p) {
      const key = examplesKey(p);
      if (key !== asked) {
        asked = key;
        read();
      }
      draw();
    },
    destroy() {
      dead = true;
    },
  };
}
