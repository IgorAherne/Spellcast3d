// Direct3D-V3 on this PC: 3D-Refine's second refiner, the project's pick (refine.js). Its AI models (/api/status
// "direct3d") and the stage its Bold way starts from ("direct3d_bold") are downloads of their own, asked for at the
// artist's first pick of each (agreeToDirect3d), never at install. Here: how far they are (direct3dNote, shown in
// hi3d.js's note), whether a refinement can start now (direct3dHere), and its credit (poweredByDirect3d).

import { h } from '../dom.js';
import { store } from '../store.js';
import { downloadDirect3d } from '../actions.js';
import { attempt, confirmDialog, modal } from '../ui.js';

export const POWERED_BY_DIRECT3D = 'Powered by Direct3D-V3';
export const DIRECT3D_SITE = 'https://github.com/DreamTechAI/Direct3D-V3';
// Their whole sizes (install/models.py direct3d_manifest), until the hub says what is missing.
const DIRECT3D_BYTES = { direct3d: 5_197_277_741, direct3d_bold: 1_403_609_414 };
const NOT_HERE = 'Direct3D-V3 is not part of this Spellcast3D yet. Refine with Hi3D.';

const key = (bold) => (bold ? 'direct3d_bold' : 'direct3d');
// What is downloaded, and its verbs: the AI models (plural), or Bold's part (one).
const WHAT = {
  false: { name: 'Direct3D-V3’s AI models', needs: 'need', waits: 'wait', coming: 'are on their way' },
  true: { name: 'Bold’s part of Direct3D-V3', needs: 'needs', waits: 'waits', coming: 'is on its way' },
};
const sizeOf = (bold, state) => `${((state?.total_bytes || DIRECT3D_BYTES[key(bold)]) / 1e9).toFixed(1)} GB`;

/** "Powered by Direct3D-V3", a chip that opens its site. */
export const poweredByDirect3d = () => h('a', {
  class: 'chip hi3d', href: DIRECT3D_SITE, target: '_blank', rel: 'noopener noreferrer',
  title: 'Direct3D-V3’s website (opens in your browser)',
}, POWERED_BY_DIRECT3D);

/**
 * What 3D-Refine says while Direct3D-V3 (bold: its Bold way too) cannot work yet (`status`: /api/status), or null when
 * it can or the hub says nothing of it: hi3dNote's shape {text, button, failed, fraction}.
 */
export function direct3dNote(status, bold) {
  for (const part of bold ? [false, true] : [false]) {
    const state = status?.[key(part)];
    if (!state || state.available) continue;
    if (state.code === false) return { text: NOT_HERE, button: null, failed: false, fraction: null };
    const size = sizeOf(part, state);
    if (state.downloading) {
      const f = state.total_bytes ? state.done_bytes / state.total_bytes : null;
      return { text: state.waiting ? `${WHAT[part].name} ${WHAT[part].waits} while Hi3D’s download brings a file both use…`
        : `Downloading ${WHAT[part].name} (${size})…${f == null ? '' : ` ${Math.round(f * 100)}%`}`,
      button: null, failed: false, fraction: f, bold: part };
    }
    if (state.error) return { text: state.error, button: 'Try again', failed: true, fraction: null, bold: part };
    return { text: `${WHAT[part].name} ${WHAT[part].needs} a one-time ${size} download.`,
      button: `Download (${size})`, failed: false, fraction: null, bold: part };
  }
  return null;
}

/** Starts the download direct3dNote's button is for (store.status says which part is missing). */
export const downloadMissing = (bold) => downloadDirect3d(!!direct3dNote(store.status, bold)?.bold);

/**
 * The artist picks Direct3D-V3 (bold false) or its Bold way (true). With what that needs on this PC (or on its way)
 * nothing is asked; without, a question with its size first, and, agreed, the download starts. Resolves whether the
 * pick is to be kept.
 */
export async function agreeToDirect3d(bold) {
  const state = store.status?.[key(bold)];
  if (!state || state.available || state.downloading) return true;
  if (state.code === false) {
    await confirmDialog({ title: 'Direct3D-V3 is not here', message: NOT_HERE, cancel: null });
    return false;
  }
  const size = sizeOf(bold, state);
  const m = modal({
    title: bold ? 'Refine Bold with Direct3D-V3?' : 'Refine with Direct3D-V3?',
    body: h('div', { class: 'modal-text' },
      h('p', null, bold ? 'Bold starts from a coarser drawing of the shape, which needs one more part of Direct3D-V3:'
        : 'Direct3D-V3 refines models with AI models of its own:'),
      h('ul', null,
        h('li', null, `A one-time ${size} download, into the models folder, in the background.`),
        h('li', null, 'Refine once the download is through.'),
        h('li', null, 'It stays this project’s choice until you pick another.'))),
    actions: [{ label: 'Cancel', value: false }, { label: `Download ${size}`, kind: 'primary', value: true }],
  });
  if ((await m.done) !== true) return false;
  await attempt(() => downloadDirect3d(bold));
  return true;
}

/**
 * A 3D model is to be refined by Direct3D-V3 now (bold: in its Bold way). With what that needs here nothing is asked;
 * while it downloads the artist is told to wait; where the download stopped or never began, a question starts it.
 * Resolves whether a refinement can start now.
 */
export async function direct3dHere(bold) {
  const note = direct3dNote(store.status, bold);
  if (!note) return true;
  const state = store.status?.[key(note.bold)];
  if (state?.code === false) {
    await confirmDialog({ title: 'Direct3D-V3 is not here', message: NOT_HERE, cancel: null });
    return false;
  }
  if (state?.downloading) {
    await confirmDialog({ title: 'Direct3D-V3 is still downloading',
      message: `${WHAT[note.bold].name} ${WHAT[note.bold].coming} into the models folder. Refine once the `
        + 'download is through.',
      cancel: null });
    return false;
  }
  await agreeToDirect3d(note.bold);
  return false;
}
