// Hi3D on this PC, for the two stages that work with it: 3D (a prop's Shape "Hi3D") and 3D-Refine. Its AI models
// (/api/status "hi3d") come with the installation - the hub fetches them once the installer is through, and at its
// next start where an older installation lacks them (server.py); Hi3D's convolutions are then measured once
// ("finishing"). Here: how far that is and the button that starts the download again where it stopped (hi3dNote,
// hi3dDownloadNote), the questions before a stage counts on models that are not here (agreeToHi3d, hi3dHere), and
// the credit Hi3D's licence (section 7) asks for in the interface of a product that uses it (poweredByHi3d).

import { h } from '../dom.js';
import { icon } from '../icons.js';
import { store } from '../store.js';
import { downloadHi3d } from '../actions.js';
import { progressBar } from '../controls.js';
import { attempt, confirmDialog, modal } from '../ui.js';

export const POWERED_BY_HI3D = 'Powered by Hi3D 1.0';
export const HI3D_SITE = 'http://hi3d.ai/';
const HI3D_BYTES = 11_364_913_260;     // its AI models (install/models.py HI3D_BYTES), until the hub says
const sizeOf = (hi3d) => `${((hi3d?.total_bytes || HI3D_BYTES) / 1e9).toFixed(1)} GB`;

/** "Powered by Hi3D 1.0", a chip that opens Hi3D's site. */
export const poweredByHi3d = () => h('a', {
  class: 'chip hi3d', href: HI3D_SITE, target: '_blank', rel: 'noopener noreferrer',
  title: 'Hi3D’s website (opens in your browser)',
}, POWERED_BY_HI3D);

/**
 * What a stage says while Hi3D cannot work yet (`status`: /api/status), or null when it can, or the hub says nothing
 * of it: {text, button (its words, or null: none), failed, fraction (the download's, or null)}. without: what the
 * stage adds where Hi3D's code is not part of this Spellcast3D (no download makes it work then).
 */
export function hi3dNote(status, without) {
  const hi3d = status?.hi3d;
  if (!hi3d || (hi3d.available && !hi3d.finishing)) return null;
  if (hi3d.code === false) {
    return { text: `Hi3D is not part of this Spellcast3D yet. ${without}`, button: null, failed: false, fraction: null };
  }
  if (hi3d.finishing) {
    return { text: 'Hi3D’s AI models are here. Measuring its convolutions on the graphics card (a few minutes; keep heavy programs closed)…',
      button: null, failed: false, fraction: null };
  }
  const size = sizeOf(hi3d);
  if (hi3d.downloading) {
    const f = hi3d.total_bytes ? hi3d.done_bytes / hi3d.total_bytes : null;
    return { text: hi3d.waiting ? 'Hi3D’s AI models wait while Direct3D-V3’s download brings a file both use…'
      : `Downloading Hi3D’s AI models (${size})…${f == null ? '' : ` ${Math.round(f * 100)}%`}`,
    button: null, failed: false, fraction: f };
  }
  if (hi3d.error) return { text: hi3d.error, button: 'Try again', failed: true, fraction: null };
  return { text: `Hi3D needs a one-time ${size} download of its AI models.`, button: `Download (${size})`,
    failed: false, fraction: null };
}

/**
 * The note a stage's panel shows while Hi3D (or Direct3D-V3: direct3d.js) cannot work yet: hi3dNote's words, the
 * download's progress, and the button that starts the download (again): `start`, Hi3D's unless given. sync(note): what
 * to show, or null to hide it. changed(): after the button was pressed and the hub has answered.
 */
export function hi3dDownloadNote(changed = () => {}, start = downloadHi3d) {
  const text = h('span');
  const bar = progressBar(0);
  const words = h('span');
  let asking = false;       // until the hub has started the download: a double click asks once
  const btn = h('button', {
    class: 'btn ghost small',
    title: 'Spellcast3D downloads them once, in the background, into its models folder. You can go on working meanwhile.',
    onclick: async () => {
      if (asking) return;
      asking = btn.disabled = true;
      await attempt(() => start());
      asking = false;
      changed();
    },
  }, icon('download'), words);
  const el = h('div', { class: 'sv-mv-note', hidden: true }, icon('info'), h('div', { class: 'sv-mv-body' }, text, bar, btn));
  el.sync = (note) => {
    el.hidden = !note;
    if (!note) return;
    text.textContent = note.text;
    btn.hidden = !note.button;
    btn.disabled = asking;
    words.textContent = note.button || '';
    bar.hidden = note.fraction == null;
    if (note.fraction != null) bar.set(note.fraction);
    el.classList.toggle('failed', note.failed);
  };
  return el;
}

/** Hi3D's code is not part of this Spellcast3D: said once, with what the stage does without it. */
async function notHere(without) {
  await confirmDialog({ title: 'Hi3D is not here', message: `Hi3D is not part of this Spellcast3D yet. ${without}`, cancel: null });
  return false;
}

/**
 * The artist picks Hi3D for a prop. With its AI models on this PC (or their download running) nothing is asked.
 * Without them, a question first - the download, slower, the front picture alone, the project's Shape from then on -
 * and, agreed, the download starts. Resolves whether Hi3D is to be set.
 */
export async function agreeToHi3d() {
  const hi3d = store.status?.hi3d;
  if (!hi3d || hi3d.available || hi3d.downloading) return true;
  if (hi3d.code === false) return notHere('Pick Pixal3D.');
  const size = sizeOf(hi3d);
  const m = modal({
    title: 'Use Hi3D for this prop?',
    body: h('div', { class: 'modal-text' },
      h('p', null, 'Hi3D carves finer detail than Pixal3D. Before it runs:'),
      h('ul', null,
        h('li', null, `Its AI models are a one-time ${size} download, into the models folder, in the background.`),
        h('li', null, 'It is slower than Pixal3D.'),
        h('li', null, 'It works from the front picture alone: a prop’s other views are not used.'),
        h('li', null, 'It becomes this project’s Shape for new props, until you pick Pixal3D again.'))),
    actions: [{ label: 'Cancel', value: false }, { label: `Download ${size} and use Hi3D`, kind: 'primary', value: true }],
  });
  if ((await m.done) !== true) return false;
  await attempt(() => downloadHi3d());
  return true;
}

/**
 * A 3D model is to be refined now. With Hi3D's AI models on this PC nothing is asked; while they download the artist
 * is told to wait; where the download stopped or never began, a question starts it. Resolves whether a refinement
 * can start now.
 */
export async function hi3dHere() {
  const hi3d = store.status?.hi3d;
  if (!hi3d || hi3d.available) return true;
  if (hi3d.code === false) return notHere('Models cannot be refined without it.');
  const size = sizeOf(hi3d);
  if (hi3d.downloading) {
    await confirmDialog({
      title: 'Hi3D is still downloading',
      message: `Its AI models (${size}) are on their way into the models folder. Refine once the download is through.`, cancel: null,
    });
    return false;
  }
  const m = modal({
    title: 'Download Hi3D to refine 3D models?',
    body: h('div', { class: 'modal-text' },
      h('p', null, 'Refining is done by Hi3D, whose AI models are not on this PC yet:'),
      h('ul', null,
        h('li', null, `They are a one-time ${size} download, into the models folder, in the background.`),
        h('li', null, 'Refine once the download is through.'))),
    actions: [{ label: 'Cancel', value: false }, { label: `Download ${size}`, kind: 'primary', value: true }],
  });
  if ((await m.done) === true) await attempt(() => downloadHi3d());
  return false;
}
