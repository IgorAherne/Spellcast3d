// "3D-Refine All": a second pass over the 3D models the artist chooses. Direct3D-V3 - or Hi3D, the project's pick
// under "Global Refine Settings" at the panel's foot (project.refine: the refiner, Direct3D-V3's way, Faithful or
// Bold, whether what the picture does not show is kept as the model has it or redrawn, and the refined part's
// triangles; sent with every refine job; and the refiner's Think Steps, project.steps.refine, which the hub adds to every
// refine job) - takes a model that exists and carves it finer by the prop's picture - cleaner surfaces, crisper
// edges -, then the model's texture is made again on the new shape. It is the 3D stage's work with one parameter
// more (a 3D job with `refine`; adapters/pixal3d.py), so its jobs, their progress and their errors are the 3D
// stage's. The panel's Front and Back slots (omniexamples.js,
// the pictures Omni-Texture's slots hold too) show the pictures the refiner reads the shape by: the prop's own, or ones
// the artist gives in their place. It reads one picture, the model's front: so a model refined once more is read by the
// picture of its back where the prop has one - the 3D generator turns it round for that -, then by its front again
// (rules.js refineSide); the slot whose turn is next says so. The artist's own imported model has no picture: it is
// refined only once a Front one is given, and its texture is painted from a drawing of it that the 3D generator makes
// - from the front, or from all four sides where the artist picks that under the slots ("Texture from": SIDES).
// Nothing is refined by arriving here: on each prop's tile in the props column the artist picks "Skip | 1024 | 1536"
// (tileChoice: whether it is chosen, mesh.settings.refine_chosen, and the grid of its pass, refine_passes - 1024 only
// where its model may take it, rules.js refineChoices), and "3D-Refine the chosen" in the viewport's lower-left corner
// ("... the chosen more" where one of them was refined before: goWords) refines
// the chosen props' models as they are now - a refined one once more - with "Textures now: NO" to its right, their shapes
// alone (plain grey maps: quicker, for props Omni-Texture paints anyway). The workbench shows the prop's model, and
// "Original | Refined 1 | Refined 2 | …" - in the viewport's upper-right corner, and again in the panel's foot - says
// which of its kept models that is: the model as it was made and the one each refinement made are all kept
// (rules.js refinedModels), the one with the green tick is the prop's own, which the next stages work with, and a
// click makes another one that (modelSwitch; the hub swaps the files: POST .../mesh/refinement). A refinement refines
// the prop's own model, whichever it is. The Smooth and Sharpen brushes of the 3D stage (sculptbar.js) work on it.

import { api, propApi } from '../api.js';
import { formatCount, h, plural } from '../dom.js';
import { icon } from '../icons.js';
import { boxesOf, bump, getProp, jobFor, projectId, store } from '../store.js';
import { downloadHi3d, queueSettings, replaceProp, setRefine, setSteps, startForAll, startJob } from '../actions.js';
import { countInput, rowField, segmented, sliderField } from '../controls.js';
import { attempt } from '../ui.js';
import {
  afterMove, boxFile, boxHeading, busyLayer, donateCorner, emptyState, errorLine, fadeIn, focusBox, forOneShows,
  gateLine, gateOpen, jobState, modelHeld, popStageButton, stageButton, stageJob, statsBlock,
  texturesBox, texturesOn, thumbUrl, toolGate,
} from './common.js';
import { hi3dDownloadNote, hi3dHere, hi3dNote, poweredByHi3d } from './hi3d.js';
import { agreeToDirect3d, direct3dHere, direct3dNote, downloadMissing } from './direct3d.js';
import { DEFAULT_VIEW, modelPane, rememberWireframe, wireframeOn } from './preview.js';
import {
  DEFAULT_REFINER, DEFAULT_REFINE_FACES, REFINE_FACES_MAX, REFINE_FACES_MIN, REFINE_SIDES, STEPS, STEPS_TITLE,
  frontGiven, meshFresh, meshGrid, refineChoices, refinePasses, refineSide, refineTextured, refinedBy, refinedCurrent,
  refinedModels, refinedSides, refinedUnseen, stepsOf, tileable,
} from './rules.js';
import { createExamplesBox } from './omniexamples.js';
import { createSculptBar } from './sculptbar.js';

// The words of the button for the chosen props, and - `go` - of the texts that name it (goWords).
const GO = '3D-Refine the chosen';
const GO_MORE = '3D-Refine the chosen more';
// The choice on a prop's tile: left out, or refined at one of the grids its model may take.
const SKIP = 'skip';
const choiceDo = (go) => ({
  skip: `Left out: “${go}” does not refine it.`,
  1024: `Refined at the 1024 grid by “${go}”: the quicker.`,
  1536: `Refined at the 1536 grid by “${go}”: finer, two to four times as long as at 1024.`,
});
const choiceTitle = (go) => `Whether “${go}” refines this 3D model, and at which grid`;
const pickHint = (go) => `Pick 1024 or 1536 on a prop’s tile on the left to choose it, then press “${go}”.`;
// What a button of the models' switch says (modelSwitch).
const USE = {
  mine: 'The prop’s 3D model: the one the next stages work with.',
  original: 'Use the model as it was made, before any refinement. The refined ones stay kept.',
  refined: (n) => `Use the model refinement ${n} made. The others stay kept.`,
};
const SWITCHING = 'Wait a moment: the model you picked is being put in place.';
const NO_TEXTURE = 'Your model has no texture, and a refinement gives it none: its shape alone is refined.';
// The Front and Back slots (omniexamples.js, the pictures Omni-Texture's slots hold too); the hint as the unseen side
// is kept or redrawn.
const PICTURES = {
  note: 'Add the Front picture: your own model is refined by it.',
  nextHint: 'The next refinement of this model reads its shape by this picture.',
};
const PICTURES_HINT = {
  keep: 'The first refinement uses Front and refines the side it shows. The second uses Back (if provided) and refines '
    + 'the back, then the Front again.',
  redraw: 'The first refinement uses Front. The second uses Back (if provided), then the Front again.',
};
const GIVE_PICTURES = ' Click or drag-drop an image to give your own; Omni-Texture’s Front and Back will use the same '
  + 'ones.';
const SIDE_NAME = { front: 'Front', back: 'Back' };
// "Texture from: Front | All sides", under the Front slot of the artist's own model that has a texture, where
// Pixal3D's multi-view models are on this PC (mesh.settings.refine_all_round; the front at first).
const SIDES = {
  front: 'The new texture is painted by a drawing of your model seen from the front: its colours stay closest to '
    + 'yours; the sides and the back are painted to match.',
  all: 'The new texture is painted by drawings of your model from all four sides, so your own texture guides every '
    + 'side. Light colours can come out paler: the multi-view AI models paint them so.',
  paler: 'From all sides, light colours can come out paler than yours.',
};
// What holds for the whole stage, the project's (project.refine), at the panel's foot as Omni-Texture's settings are.
const GENERAL = 'Global Refine Settings';
const GENERAL_HINT = 'Used the next time models are refined.';
const REFINER_NAME = { hi3d: 'Hi3D', direct3d: 'Direct3D-V3' };
const REFINER_CHOICES = [
  { value: 'hi3d', label: 'Hi3D', title: 'Hi3D carves the model finer, keeping to it closely.' },
  { value: 'direct3d', label: 'Direct3D-V3', title: 'Direct3D-V3 carves the model finer: its edges and surfaces come '
    + 'out otherwise than Hi3D’s.' },
];
// Direct3D-V3's ways, said as the unseen side is kept or redrawn.
const WAYS = [{ value: 'faithful', label: 'Faithful' }, { value: 'bold', label: 'Bold' }];
const FAITHFUL = {
  keep: 'Stays on your model: its shape is sharpened, not changed.',
  redraw: 'Stays on your model where the picture shows it: its shape is sharpened there, not changed.',
};
const BOLD = {
  keep: 'Bold redraws the side the picture shows: crisper, but its shapes there may change.',
  redraw: 'Bold redraws the shape: crisper on the front, but what the front picture does not show - the back, '
    + 'straps, hair - may change.',
};
// What a refinement does with the side its picture does not show, whoever refines (project.refine.unseen).
const UNSEEN_CHOICES = [
  { value: 'keep', label: 'Keep', title: 'What the picture does not show stays as your model has it: only the side it '
    + 'shows is refined.' },
  { value: 'redraw', label: 'Redraw', title: 'The refiner redraws what the picture does not show by guesswork: it '
    + 'usually comes out smoother.' },
];
const UNSEEN_DONE = { keep: 'Kept', redraw: 'Redrawn' };
// How finely the refined part is reduced (project.refine.faces: a whole model's triangles at that density; the hub
// gives the refined part its share of them by area), on a log scale as the 3D stage's High-poly detail.
const FACES = 'Refined detail';
const FACES_HINT = 'Higher values accept finer detail and take longer: a few minutes more per model at 4M.';
const FACES_SAVE_MS = 400;      // (a drag saves once, when it rests)
/**
 * The open project's refiner, Direct3D-V3's way and what is done with the unseen side (project.refine, the hub's:
 * projects.refine_settings, which also holds the defaults).
 */
const refinerOf = () => store.project?.refine?.refiner ?? DEFAULT_REFINER;
const boldOf = () => refinerOf() === 'direct3d' && store.project?.refine?.way === 'bold';
const unseenOf = () => store.project?.refine?.unseen;
const keepOf = () => unseenOf() === 'keep';
const facesOf = () => store.project?.refine?.faces;
/** The words of `texts` ({keep, redraw}) for the project's unseen side. */
const asUnseen = (texts) => texts[keepOf() ? 'keep' : 'redraw'];

// Over a prop that has its 3D model while models are being refined: the card is the job's (as in 3D).
const HELD = 'Its 3D model shows once all are made';
const WORKED_ON = 'This prop is being worked on: its 3D model cannot change until that is done.';

/**
 * Why this prop's 3D model cannot be refined ('' when it can): none yet, a tileable texture, one made from another
 * picture than the prop has now (the refiner carves a model by its picture: 3D makes it again first), or the artist's
 * own without a Front picture to be refined by (the panel's slot). As the hub's adapters/pixal3d.py _refining: a model
 * made from the front view alone is refined as it is, whether the multi-view models have arrived since or not.
 */
export function cannotRefine(prop) {
  if (tileable(prop)) return 'A tileable texture: it has no 3D model';
  if (!prop.mesh?.glb) return 'No 3D model yet: it is made in 3D first';
  if (!meshFresh(prop)) return 'Made from an older picture: make it again in 3D first';
  if (prop.mesh.imported && !frontGiven(prop)) return 'Your own model needs a Front picture to be refined by';
  return '';
}

/** The artist picked a grid on the prop's tile: "3D-Refine the chosen" refines it. */
export const refineChosen = (prop) => prop?.mesh?.settings?.refine_chosen === true;

/** The prop's tile offers the pick: it has a 3D model that this computer could refine and no 3D job has it. */
const canChoose = (prop) => !prop.draft && !unsupported() && !!prop.mesh?.glb && !tileable(prop) && !jobFor('mesh', prop.id);

/**
 * The props "3D-Refine the chosen" works on: every chosen model that can be refined and is in no 3D job, as it is now
 * - a refined one is refined once more.
 */
export const refineBatch = (boxes) => boxes.filter((p) => refineChosen(p) && !cannotRefine(p) && !jobFor('mesh', p.id));

/**
 * What the button for the chosen props says: "3D-Refine the chosen", and "... the chosen more" where one of them was
 * refined before - it is refined further. `also`: the prop a text is about, counted as chosen (what the button says
 * once it is).
 */
const goWords = (also = null) => ([...refineBatch(boxesOf()), also].some((p) => p && refinedModels(p).length > 0)
  ? GO_MORE : GO);

/**
 * Asks the 3D generator to refine these props' models, each in its own passes (a 3D job with the parameter
 * `refine`), by the project's refiner (and Direct3D-V3's way), the unseen side kept or redrawn as the project says.
 * textured false: their shapes alone, no texture made on them (the job's "textured": false: "Textures now: NO").
 * forAll: asked by the stage's own button (actions.js startForAll), not for one prop.
 */
export async function refine(ids, textured = true, forAll = false) {
  const refiner = refinerOf();
  if (!ids.length || !(await (refiner === 'direct3d' ? direct3dHere(boldOf()) : hi3dHere()))) return;
  const params = { refine: true, refiner,
    ...(refiner === 'direct3d' ? { refine_way: boldOf() ? 'bold' : 'faithful' } : {}),
    ...(unseenOf() ? { refine_unseen: unseenOf() } : {}),
    ...(facesOf() ? { refine_faces: facesOf() } : {}),
    ...(textured ? {} : { textured: false }) };
  await (forAll ? startForAll('refine', [['mesh', ids]], params) : startJob('mesh', ids, { params }));
}

/** What the refiner does to a prop's model at `grid`, by the picture of `side` (a button's title). */
const refinesWords = (grid, side) => (boldOf()
  ? `Direct3D-V3 redraws this model up to the ${grid} grid, by its ${side} picture`
  : `${REFINER_NAME[refinerOf()]} refines this model at the ${grid} grid, by its ${side} picture`)
  + (keepOf() ? ': what that picture does not show stays as it is.' : '.');

/** The artist picks the refiner, or Direct3D-V3's way: asked first where its AI models are not here (direct3d.js). */
async function pickRefine(patch) {
  const next = { ...store.project?.refine, ...patch };
  if (next.refiner === 'direct3d'
      && !((await agreeToDirect3d(false)) && (next.way !== 'bold' || (await agreeToDirect3d(true))))) {
    render();                   // (declined: the switch shows the project's pick again)
    return;
  }
  await setRefine(patch);
}

let host = null;
let ctx = null;
let view = null;         // the prop view on screen: {key, el, update(prop), destroy()}
let shownId = null;      // the prop shown last, kept while nobody picks another
let lastView = DEFAULT_VIEW;

const unsupported = () => toolGate('mesh').kind === 'unsupported';
/** The grid the prop's refinement `index` ran at (its pass's; the model's own where the record does not say). */
const refinedGrid = (prop, index) => prop.mesh.refined.passes?.[index - 1] ?? meshGrid(prop);

function status(prop) {
  const job = jobState('mesh', prop);
  if (job) return job;
  const why = cannotRefine(prop);
  if (why) return { state: 'unreachable', message: why };
  const current = refinedCurrent(prop);
  if (current) return { state: 'done', message: `Refined ${current}, at ${refinedGrid(prop, current)}` };
  return { state: 'idle', message: refineChosen(prop) ? `Chosen: waits for “${goWords(prop)}”`
    : refinedModels(prop).length ? 'The original, as it was made' : 'Not chosen: stays as it was made' };
}

// ---- "3D-Refine the chosen" and "Textures now: YES | NO", in the viewport's lower-left corner (as the 3D stage's)

/**
 * The button that starts the job for the chosen props (refineBatch) - each model as it is now, a refined one refined
 * once more -, and to its right whether their texture is made again on the new shapes (common.texturesBox; OFF: their
 * shapes alone, about a fifth quicker). Hidden where this computer makes no 3D models. (What the brushes did last is
 * in the model's file before any job reads it: actions.js startJob.)
 */
function goButtons() {
  let starting = false;
  const btn = stageButton('ms-go', () => go(), {
    // None of the chosen can be refined, a tile still offers its pick, and nothing else holds it (a job at work, its
    // tool): the pointer on it rings the tiles.
    waitsForTiles: () => !starting && !stageJob('mesh') && gateOpen(toolGate('mesh'))
      && !refineBatch(boxesOf()).length && boxesOf().some((p) => canChoose(p) && !refineChosen(p)),
  });
  const textures = texturesBox('refine', () => sync());
  const el = h('div', { class: 'ms-go-row' }, btn, textures);

  async function go() {
    const ids = refineBatch(boxesOf()).map((p) => p.id);
    if (starting || !ids.length) return;
    starting = true;
    sync();
    await attempt(() => refine(ids, texturesOn('refine'), true));
    starting = false;
    render();
  }

  function sync() {
    el.hidden = unsupported();
    if (el.hidden) return;
    const n = refineBatch(boxesOf()).length;
    const busy = starting || (!n && !!stageJob('mesh'));
    btn.disabled = busy || !n || !gateOpen(toolGate('mesh'));
    textures.sync();
    btn.show({ words: busy ? 'Refining…' : goWords(), icon: 'sparkles', count: n, busy });
    const refused = [...new Set(boxesOf().filter(refineChosen).map(cannotRefine).filter(Boolean))];
    btn.title = busy ? 'The 3D models are being made. The props’ tiles say how far each one is.'
      : n ? `${REFINER_NAME[refinerOf()]} refines the 3D model of ${plural(n, 'chosen prop')} as it is now (a refined `
        + 'one once more), one after '
        + `the other${texturesOn('refine') ? '.' : ': their shapes alone, with plain grey maps in place of a texture (Textures now: NO).'}`
        : refused.length ? `The chosen props cannot be refined yet. ${refused.join('. ')}.` : pickHint(goWords());
  }
  el.sync = sync;
  return el;
}

// ---- "Original | Refined 1 | Refined 2 | …" --------------------------------------------------------------------

/**
 * The models kept of a prop, one button each: as it was made, and as each refinement made it (rules.js refinedModels:
 * a pass whose model is not kept has no button). The one with the green tick is the prop's own - the model the next
 * stages work with -, and a click makes another one that: use(index), 0 for the original. sync(models, current, off):
 * the models, which is the prop's own, and why none can be picked now ('' when one can).
 */
function modelSwitch(use) {
  const el = h('div', { class: 'rf-sides' });
  let drawn = null;
  el.sync = (models, current, off) => {
    const pick = models.length ? '' : pickHint(goWords());
    const key = JSON.stringify([models, current, off, pick]);
    if (key === drawn) return;
    drawn = key;
    const kept = models.map((file, i) => ({ value: i + 1, file })).filter((o) => o.file);
    const options = [{ value: 0, label: 'Original', title: USE.original }, ...(models.length
      ? kept.map(({ value }) => ({ value, label: `Refined ${value}`, title: USE.refined(value) }))
      : [{ value: 1, label: 'Refined 1', title: `Not refined yet. ${pick}` }])];
    const seg = segmented(options, current, (index) => {
      seg.set(current);         // (the tick moves once the hub has made that model the prop's)
      use(index);
    });
    seg.buttons.forEach((button, i) => {
      const mine = options[i].value === current;
      button.disabled = !models.length ? i > 0 : !!off && !mine;
      if (mine) {
        button.title = USE.mine;
        button.append(h('span', { class: 'rf-used', 'aria-label': 'The prop’s 3D model' }, icon('check')));
      } else if (off && models.length) button.title = off;
    });
    el.replaceChildren(seg);
  };
  return el;
}

// ---- one prop -------------------------------------------------------------------------------------------------

function buildProp(prop) {
  const id = prop.id;
  const cur = () => getProp(id) || prop;
  // Another kept model is on its way to being the prop's own: no stroke begins, nothing is asked twice.
  let changing = false;
  /** The kept model `index` (0: the original, n: the n-th refinement's) becomes the prop's own; the viewport loads it. */
  async function use(index) {
    const now = cur();
    if (changing || modelHeld(id) || index === refinedCurrent(now)) return;
    changing = true;
    render();
    try {
      await sculpt.flush();       // (no save of the shape on screen is under way when the file becomes another model's)
      const prop = await api('POST',
        `${propApi(projectId(), id)}/mesh/refinement?glb=${encodeURIComponent(now.mesh.glb)}&use=${index}`);
      sculpt.forget();
      bump('mesh', id);
      replaceProp(prop);
    } finally {
      changing = false;
      render();
    }
  }
  // The switch, twice: over the viewport, and in the panel's foot.
  const sides = modelSwitch((index) => attempt(() => use(index)));
  const sidesFoot = modelSwitch((index) => attempt(() => use(index)));
  const pane = modelPane({ tools: [sides], onView: (mode) => { lastView = mode; } });
  pane.maps.offerWireframe(wireframeOn('refine', false), (on) => rememberWireframe('refine', on));
  const busy = busyLayer('mesh');
  const sculpt = createSculptBar({
    busy: () => changing || modelHeld(id),
    brushUp: () => pane.maps.select('none', true),
  });
  const go = goButtons();
  pane.stage.append(busy, go, sculpt.el);

  let shown = null;
  let framed = false;         // after the first model, the switch keeps the camera: the artist compares up close
  function renderMedia(p) {
    const made = p.mesh || {};
    const models = refinedModels(p);
    const current = refinedCurrent(p);
    const off = changing ? SWITCHING : modelHeld(p.id) ? WORKED_ON : '';
    sides.sync(models, current, off);
    sidesFoot.sync(models, current, off);
    sides.hidden = !made.glb || (!models.length && !!cannotRefine(p));      // (nothing to pick from)
    sidesFoot.hidden = !models.length;
    const file = made.glb;
    const chosen = refineChosen(p);
    pane.badges(
      cannotRefine(p) || unsupported() || jobFor('mesh', p.id) ? null
        : !chosen ? h('span', { class: 'chip', title: pickHint(goWords(p)) }, icon('info'),
          current ? 'Not chosen: stays as it is' : 'Not chosen: stays as it was made')
          : h('span', { class: 'chip ot-chosen' }, icon('sparkles'), `Chosen: waits for “${goWords(p)}”`));
    const held = !!file && !!stageJob('mesh');
    const key = held ? 'held' : file ? boxFile(p, file, 'mesh') : 'none';
    if (key === shown) return;
    shown = key;
    sculpt.unbind();
    if (held) {
      pane.message(h('div'));
      return;
    }
    if (!file) {
      pane.message(emptyState('cube', 'No 3D model yet', 'This prop becomes 3D in the 3D stage first.',
        h('button', { class: 'btn ghost', onclick: () => ctx?.goto('mesh') }, icon('cube'), 'Go to 3D')));
      return;
    }
    pane.show(key, 'glb', { keepView: framed, view: lastView, ...afterMove(ctx, thumbUrl(p, 'mesh')) }).then((ok) => {
      if (!ok) return;
      framed = true;
      if (shown !== key || !pane.viewer) return;
      sculpt.bind({ viewer: pane.viewer, project: projectId(), propId: id, glb: made.glb, sculpted: !!cur().mesh?.sculpted });
    });
  }

  const heading = boxHeading();
  const error = errorLine('mesh');
  const gate = gateLine('mesh');
  const facts = h('div');
  const oneWords = h('span');
  const one = h('button', {
    class: 'btn primary sv-wide', onclick: () => attempt(() => refine([id], texturesOn('refine'))),
  }, icon('sparkles'), oneWords);
  const bare = h('p', { class: 'hint', hidden: true }, NO_TEXTURE);
  // (the side the next refinement reads: asked of the slots, which know from the hub whether there is a Back picture)
  const nextSide = (p) => refineSide(p, pictures.shows('back'));
  const picturesTitle = h('span');
  const picturesHint = h('span');
  const pictures = createExamplesBox(id, {
    sides: REFINE_SIDES, ...PICTURES, title: picturesTitle, hint: picturesHint,
    next: (p) => (cannotRefine(p) ? null : nextSide(p)),
    onShown: () => render(),
  });
  const textureFrom = segmented([{ value: 'front', label: 'Front', title: SIDES.front },
    { value: 'all', label: 'All sides', title: SIDES.all }], 'front', (picked) => {
    queueSettings(id, 'mesh', { refine_all_round: picked === 'all' });
    render();
  });
  const textureField = rowField('Texture from', textureFrom, SIDES.paler);
  const [, paler] = textureField.children;
  // The project's refiner, Direct3D-V3's way and the unseen side, with Hi3D's credit while it is picked (its licence
  // asks for it) and what the refiner's download needs.
  const refiner = segmented(REFINER_CHOICES, refinerOf(), (v) => attempt(() => pickRefine({ refiner: v })));
  refiner.setAttribute('aria-label', 'Refiner');
  const way = segmented(WAYS, 'faithful', (v) => attempt(() => pickRefine({ way: v })));
  way.setAttribute('aria-label', 'Way');
  const wayField = rowField('Way', way, BOLD.redraw);
  const [, boldHint] = wayField.children;
  const unseen = segmented(UNSEEN_CHOICES, unseenOf(), (v) => attempt(() => setRefine({ unseen: v })));
  unseen.setAttribute('aria-label', 'Unseen side');
  let facesSave = null;
  const faces = sliderField(FACES, {
    value: facesOf() ?? DEFAULT_REFINE_FACES,
    toPos: (v) => Math.round((Math.log(v / REFINE_FACES_MIN) / Math.log(REFINE_FACES_MAX / REFINE_FACES_MIN)) * 1000),
    fromPos: (pos) => Math.round((REFINE_FACES_MIN * (REFINE_FACES_MAX / REFINE_FACES_MIN) ** (pos / 1000)) / 10_000)
      * 10_000,
    format: (v) => `${formatCount(v)} tris`,
    onInput: (v) => {
      store.project.refine.faces = v;           // (the next refinement's, at once; the hub's once the drag rests)
      clearTimeout(facesSave);
      facesSave = setTimeout(() => attempt(() => setRefine({ faces: v })), FACES_SAVE_MS);
    },
    hint: FACES_HINT,
    row: true,
  });
  const steps = countInput((n) => attempt(() => setSteps('refine', refinerOf(), n)));
  steps.input.setAttribute('aria-label', STEPS_TITLE);
  const stepsHint = h('span');
  const hi3dCredit = poweredByHi3d();
  const download = hi3dDownloadNote(() => render(),
    () => (refinerOf() === 'direct3d' ? downloadMissing(boldOf()) : downloadHi3d()));
  const general = h('div', { class: 'ot-general' }, h('div', { class: 'ot-general-title' }, GENERAL),
    h('div', { class: 'hint' }, GENERAL_HINT), rowField('Refiner', refiner), wayField, rowField('Unseen side', unseen),
    rowField(STEPS_TITLE, steps, stepsHint), faces, hi3dCredit, download);
  const el = h('div', { class: 'sv sv-refine' }, h('div', { class: 'sv-media' }, pane.el),
    h('div', { class: 'sv-side' },
      h('div', { class: 'sv-side-scroll' }, heading, pictures.el, textureField, bare, facts, general),
      h('div', { class: 'sv-foot' }, error, gate, sidesFoot, one)));

  return {
    key: id, el,
    update(p) {
      const made = p.mesh || {};
      const cannot = cannotRefine(p);
      const working = !!jobFor('mesh', p.id);
      renderMedia(p);
      heading.set(p, status(p).message, thumbUrl(p, 'mesh')
        || (p.images?.chosen ? thumbUrl(p, 'images') || boxFile(p, p.images.chosen, 'images') : null));
      error.sync(p);
      gate.sync();
      busy.sync(p, made.glb ? HELD : '');
      go.sync();
      bare.hidden = !!cannot || refineTextured(p);
      pictures.el.hidden = !made.glb || tileable(p);
      if (!pictures.el.hidden) pictures.update(p);
      const allRound = made.settings?.refine_all_round === true;
      textureField.hidden = !!cannot || !made.imported || !refineTextured(p) || !store.status?.multiview?.available;
      textureFrom.set(allRound ? 'all' : 'front');
      for (const button of textureFrom.buttons) button.disabled = working;      // (the job reads the choice as it starts on the prop)
      paler.hidden = !allRound;
      const by = refinerOf();
      picturesTitle.textContent = `${REFINER_NAME[by]} refines the shape by these pictures:`;
      picturesHint.textContent = asUnseen(PICTURES_HINT) + GIVE_PICTURES;
      refiner.set(by);
      way.set(boldOf() ? 'bold' : 'faithful');
      const [faithfulButton, boldButton] = way.buttons;
      faithfulButton.title = asUnseen(FAITHFUL);
      boldButton.title = asUnseen(BOLD);
      wayField.hidden = by !== 'direct3d';
      boldHint.textContent = asUnseen(BOLD);
      boldHint.hidden = !boldOf();
      unseen.set(unseenOf());
      faces.set(facesOf() ?? DEFAULT_REFINE_FACES);
      steps.set(stepsOf(store.project, 'refine', by), STEPS[by]);
      stepsHint.textContent = STEPS[by].hint;
      hi3dCredit.hidden = by !== 'hi3d';
      download.sync(unsupported() ? null : by === 'direct3d' ? direct3dNote(store.status, boldOf())
        : hi3dNote(store.status, 'Models cannot be refined without it.'));
      one.hidden = unsupported() || !forOneShows('refine');
      one.disabled = !!cannot || working || !gateOpen(toolGate('mesh'));
      oneWords.textContent = working ? 'Refining…' : refinedModels(p).length ? 'Refine it once more'
        : 'Refine this model';
      one.title = cannot || working ? '' : refinesWords(refinePasses(p)[0], SIDE_NAME[nextSide(p)]);
      // (of the prop's own model, where that is a refinement's) How it was refined on the left, the rest on the right.
      const current = refinedCurrent(p);
      facts.replaceChildren(current ? statsBlock([
        ['Refined by', REFINER_NAME[refinedBy(p)[current - 1]] ?? null],
        ['Refined at', String(refinedGrid(p, current))],
        ['Read by', SIDE_NAME[refinedSides(p)[current - 1]] ?? null],
      ], [made.stats?.warning], [
        ['Unseen side', UNSEEN_DONE[refinedUnseen(p)[current - 1]] ?? null],
        [STEPS_TITLE, made.stats?.steps ? String(made.stats.steps) : null],
        ['Made in', made.stats?.seconds ? `${Math.round(made.stats.seconds / 60)} min` : null],
      ]) : '');
    },
    destroy() {
      pictures.destroy();
      sculpt.destroy();
      pane.destroy();
    },
  };
}

function buildEmpty() {
  const el = h('div', { class: 'sv sv-refine sv-single' },
    h('div', { class: 'sv-stagebox' }, emptyState('cube', 'Nothing to refine yet', 'Make some 3D models in the 3D stage first.'),
      donateCorner()));
  return { key: 'empty', el, update() {}, destroy() {} };
}

function render() {
  if (!host) return;
  const { box: prop } = focusBox(ctx, 'mesh', {
    needsWork: (b) => refineChosen(b) && !cannotRefine(b) && !b.mesh.refined, previousId: shownId,
  });
  shownId = prop?.id ?? null;
  if (view?.key !== (prop ? prop.id : 'empty')) {
    view?.destroy();
    view = prop ? buildProp(prop) : buildEmpty();
    host.replaceChildren(view.el);
    fadeIn(view.el);
  }
  if (prop) view.update(prop);
}

export default {
  id: 'refine',
  title: '3D-Refine',
  // The call to action that leads here; it queues nothing - refining is asked for in this stage.
  enter: {
    label: '3D-Refine',
    hover: 'Goes on to 3D-Refine, where the 3D models you choose are gone over once more, for cleaner, crisper '
      + 'shapes. Nothing starts by itself there: props you do not choose stay as they are.',
  },
  plus: null,

  mount(el, c) {
    host = el;
    ctx = c;
    render();
  },

  update(c) {
    ctx = c;
    render();
  },

  unmount() {
    view?.destroy();
    view = null;
    host = null;
  },

  status,

  /**
   * "Skip | 1024 | 1536" on the tile of every prop with a 3D model: left out, or chosen and refined at that grid - 1024
   * only where its model may take it (rules.js refineChoices: one made at 1536 shows none). None while a 3D job of
   * the prop waits or runs: the job reads the pick as it starts on the prop, and the tile's bar says how far it is.
   */
  tileChoice: (prop) => (canChoose(prop) ? {
    options: [SKIP, ...refineChoices(prop).map(([grid]) => String(grid))].map((value) => ({
      value, label: value === SKIP ? 'Skip' : value, title: choiceDo(goWords(prop))[value],
    })),
    value: refineChosen(prop) ? String(refinePasses(prop)[0]) : SKIP,
    chosen: refineChosen(prop),
    title: choiceTitle(goWords(prop)),
  } : null),

  /** A click on one of them: the prop left out, or chosen at that grid (saved like any setting). */
  chooseTile(id, value) {
    const prop = getProp(id);
    if (!prop || !canChoose(prop)) return;
    queueSettings(id, 'mesh', value === SKIP ? { refine_chosen: false } : { refine_chosen: true, refine_passes: [Number(value)] });
    render();
    if (value !== SKIP) popStageButton(host);     // what the pick is for: the button that refines the chosen props
  },

  /** The prop the workbench shows. */
  shownId: () => shownId,

  /** Nothing is held back here but a model that is being made: refining is the artist's choice, prop by prop. */
  ctaEnabled: () => (stageJob('mesh') ? { enabled: false, blocked: true, hint: 'The 3D models are being made. Wait until they are done.' }
    : { enabled: true }),
};
