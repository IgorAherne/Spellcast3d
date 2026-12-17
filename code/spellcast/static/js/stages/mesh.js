// Stage 2, 3D: each prop's picture (or the views sliced from its pictures) becomes a textured 3D model
// (Pixal3D). Nothing is made by arriving here: "Generate 3D" in the viewport's lower-left corner makes the model
// of every prop that lacks one, with its texture or - "Textures now: NO" to its right - without (the shape and its UVs,
// plain grey maps on them: quicker, for props Omni-Texture paints anyway). The call to action goes on to
// Omni-Texture once every prop that can have a 3D model has one.
// The workbench shows the prop's model in the 3D viewer with its map bar (and a Wireframe toggle
// at its right end, for the model's triangles), the Smooth and Sharpen brushes in the viewport's lower-right corner
// (sculptbar.js: they change the model's shape, saved into its file), its settings, "Make 3D model" / "Make 3D again"
// for the one prop (only once "Generate 3D" was pressed since the project opened: common.forOneShows), and the [.glb]
// [.fbx] [.obj] buttons that save it into the project folder; an imported prop
// shows the texture maps its import found instead of the settings. "Import 3D model" (or a drop on the
// workbench) brings the artist's own 3D model in as a new prop. Several views need Pixal3D's multi-view
// models, a one-time download the panel offers. The settings start with the prop's Shape: Pixal3D's own or Hi3D (a
// new prop takes its project's, the Shape picked last in it, Pixal3D at first; Hi3D only where its code is), with
// "Powered by Hi3D 1.0" (a link to its site: Hi3D's licence asks for it) while Hi3D is picked (3D-Refine, Hi3D's
// own stage, shows it always). Hi3D's AI models come with the installation (hi3d.js): picking Hi3D while they are not on this PC
// asks first (agreeToHi3d), and the note under Shape follows their download for a prop set to Hi3D.
// Under More: the project's Think Steps for the prop's Shape (project.steps.mesh; every model it makes from then on), and
// "Faster 3D generation" (faster.js), the hub's, on RTX 30xx and newer only.

import { formatBytes, formatCount, h, plural } from '../dom.js';
import { icon } from '../icons.js';
import { boxesOf, getProp, jobFor, projectId, store } from '../store.js';
import { downloadMultiview, queueSettings, setSteps, startJob } from '../actions.js';
import { countInput, progressBar, rowField, segmented, seedInput, sliderField, spinner } from '../controls.js';
import { ShellRefusal, attempt, confirmDialog, toast } from '../ui.js';
import {
  afterMove, boxFile, boxHeading, busyLayer, donateCorner, emptyState, errorLine, fadeIn, focusBox, forOneShows,
  gateLine, gateOpen, jobState, liveDeps, modelHeld, pressStage, stageButton, stageJob, texturesBox,
  texturesOn, thumbUrl, toolGate,
} from './common.js';
import {
  DEFAULT_DETAIL, STEPS, STEPS_TITLE, asideHint, effectiveViews, frontOnly, meshFresh, meshGeometry, meshMissing, meshPlan, meshTextured,
  planCount, planSummary, smallViewsHint, stepsOf, tileable,
} from './rules.js';
import { fasterSwitch } from './faster.js';
import { agreeToHi3d, hi3dDownloadNote, hi3dNote, poweredByHi3d } from './hi3d.js';
import { createSculptBar } from './sculptbar.js';
import { DEFAULT_VIEW, exportButtons, modelPane, rememberWireframe, wireframeOn } from './preview.js';
import {
  NO_MODEL, detectedMaps, importModelBox, modelDropTarget, pickModelFiles, usableModelFiles,
} from './modelimport.js';

const DETAIL_MIN = 50_000;
const DETAIL_MAX = 1_000_000;
const NO_FRONT = 'Mark one of the slices as Front in Images: the 3D model is built facing it.';
// The hub's note on a model made from the front view alone (adapters/pixal3d.py FRONT_ONLY): out of date
// once the multi-view models are there.
const FRONT_ONLY = 'Used the front view only: the multi-view models aren’t downloaded yet.';
// Over a prop that has its 3D model while others are still being made: the model shows once all are made.
const HELD = 'Its 3D model shows once all are made';
// A model made without its texture (rules.meshTextured), on the model and in its numbers.
const NO_TEXTURE = 'No texture';
const NO_TEXTURE_HINT = 'Made without a texture: plain grey until Omni-Texture paints it, or until it is made again '
  + 'with “Textures now: YES”.';
// Why the call to action waits (ctaEnabled).
const MAKING = 'The 3D models are being made. Wait until they are done.';
// In the viewport of a prop that can become 3D: the button that makes every prop's model (the panel's for this one
// shows once that was pressed: common.forOneShows).
const GO_HINT = 'Press “Generate 3D” at the lower left: every prop with a picture becomes a textured 3D model, in one go.';
// In the question before every model is made again: the way to make one of them again.
const ONE_AGAIN = 'To make only one of them again, press “Make 3D again” in its panel on the right instead.';
const missingHint = (n) => `${plural(n, 'prop')} ${n === 1 ? 'has' : 'have'} no 3D model yet: press “Generate 3D” in `
  + 'the corner of the viewport first.';
const DEFAULT_QUALITY = 1536;     // High: the voxel grid a new prop is made at (projects.STAGE_DEFAULTS)

/** The number of views the prop's 3D model is made from now (rules.effectiveViews). */
const viewCount = (p) => effectiveViews(p.images).length;

/** The prop's 3D model is up to date (rules.meshFresh: with the multi-view models there, one made from the front view alone is not). */
const fresh = (p) => meshFresh(p, liveDeps());

/** Made from the front view alone, and now the multi-view models are here: made again, it uses every view. */
const againForViews = (p) => frontOnly(p) && !!store.status?.multiview?.available;

const QUALITY_HINT = 'High is sharper but takes longer and needs more memory.';
// The prop's Shape (mesh.settings.geometry; rules.GEOMETRIES): whose networks make it. The texture is Pixal3D's either way.
export const SHAPES = [
  { value: 'hi3d', label: 'Hi3D', title: 'Hi3D: finer carved detail, slower; from the front picture alone.' },
  { value: 'pixal3d', label: 'Pixal3D', title: 'Pixal3D: faster, follows the picture closely.' },
];

/** What the Shape note says while the prop is set to Hi3D and Hi3D cannot work yet (hi3d.js hi3dNote), or null. */
export const shapeNote = (prop, status) => (meshGeometry(prop) === 'hi3d' ? hi3dNote(status, 'Pick Pixal3D.') : null);

let host = null;
let root = null;         // host > root: the prop view and the import progress over it
let ctx = null;
let view = null;         // the prop view on screen: {key, el, update(prop), destroy()}
let shownId = null;      // the prop shown last, kept while nobody picks another
let lastView = DEFAULT_VIEW;   // the map view picked last, kept from prop to prop
let importing = null;    // {text, fraction} while the artist's model becomes a new prop
const importBar = progressBar(null);
const importText = h('span');
const importLine = h('div', { class: 'sv-importing', hidden: true, role: 'status' }, spinner(), importText, importBar);

const unsupported = () => toolGate('mesh').kind === 'unsupported';

/** 45 -> "45 s", 635 -> "10 min 35 s". */
const duration = (seconds) => {
  const s = Math.round(seconds);
  return s < 120 ? `${s} s` : `${Math.floor(s / 60)} min${s % 60 ? ` ${s % 60} s` : ''}`;
};

// ---- the artist's own model as a new prop ----------------------------------------------------------

function setImporting(state) {
  importing = state;
  importLine.hidden = !state;
  if (!state) return;
  importText.textContent = state.text;
  importBar.set(state.fraction);
}

/** Why an import can't start now (ShellRefusal), else nothing. Instant Meshes, a retopology tool, reads the models. */
function refuseImport() {
  if (importing) throw new ShellRefusal('Your model is still being imported. Wait a moment, then add the next one.');
  const gate = toolGate('retopo', 'imesh');   // whatever the props' default method is
  if (gate.kind === 'installing') {
    throw new ShellRefusal(`Your own models are read by the retopology tool, which is still installing${
      gate.fraction == null ? '' : ` (${Math.round(gate.fraction * 100)}%)`}. Try again once it is ready.`);
  }
  if (!gateOpen(gate)) throw new ShellRefusal(`Your own models are read by the retopology tool. ${gate.text}`);
}

/**
 * Uploads the model files as a new prop (the hub converts them before it answers); its tile joins the
 * props list and the workbench shows it.
 */
async function importNewProp(files) {
  refuseImport();
  const usable = usableModelFiles(files);
  if (!usable) throw new ShellRefusal(NO_MODEL);
  const count = plural(usable.length, 'file');
  setImporting({ text: `Uploading ${count}…`, fraction: 0 });
  try {
    const prop = await importModelBox(usable, (f) => setImporting(f == null || f >= 1
      ? { text: 'Converting your model: working out what each texture is…', fraction: null }
      : { text: `Uploading ${count}…`, fraction: f }));
    setImporting(null);
    ctx?.select(prop.id);
    const notes = prop.mesh?.imported?.warnings?.length || 0;
    toast(`Imported ${prop.name} as a new prop. Check the texture maps listed on the right.`
      + (notes ? ` ${plural(notes, 'note')} about it ${notes === 1 ? 'is' : 'are'} there too.` : ''), notes ? 'warn' : 'success');
  } catch (e) {
    toast(e.message, 'error', 12000);
  } finally {
    setImporting(null);
  }
}

/** A drop on the workbench: the same as "Import 3D model", with the refusal as a toast. */
async function dropped(files) {
  try {
    await importNewProp(files);
  } catch (e) {
    toast(e.message, 'warn', 8000);
  }
}

// ---- "Generate 3D" and "Textures now: YES | NO", in the viewport's lower-left corner ----------------------

/**
 * The button that starts the job for every prop that lacks an up-to-date 3D model (rules.meshPlan), and to its right
 * whether they get their texture (common.texturesBox; OFF: the job's "textured": false). "… again" once no prop lacks
 * one (asked first: every 3D model made from a picture is made anew; pressed it is, whatever the answer, so the
 * panel's button for one prop shows). Hidden where this computer makes no 3D models.
 */
function goButtons() {
  let starting = false;
  const whole = stageButton('ms-go', () => go());
  const textures = texturesBox('mesh', () => sync());
  const el = h('div', { class: 'ms-go-row' }, whole, textures);

  async function go() {
    if (starting) return;
    const textured = texturesOn('mesh');
    const deps = liveDeps();
    let plan = meshPlan(boxesOf(), deps);
    pressStage('mesh');
    if (!plan.length) {
      plan = meshPlan(boxesOf(), deps, { again: true });
      const n = planCount(plan, 'mesh');
      if (!n || !(await confirmDialog({
        title: `Make ${n === 1 ? 'the 3D model' : `${n} 3D models`} again${textured ? '' : ', without textures'}?`,
        ok: 'Make them again',
        message: 'Every prop has its 3D model already. Making them again replaces them, refined ones too; their '
          + `clean meshes, Omni-Textures and bakes are then of the old models and need making again too. ${ONE_AGAIN}`,
      }))) {
        render();
        return;
      }
    }
    starting = true;
    sync();
    await attempt(async () => {
      for (const [stage, ids, tool] of plan) await startJob(stage, ids, { tool, params: textured ? null : { textured: false } });
    });
    starting = false;
    render();             // (the panel too: its button for this prop shows from the press on, started or not)
  }

  function sync() {
    el.hidden = unsupported();
    if (el.hidden) return;
    const deps = liveDeps();
    const todo = meshPlan(boxesOf(), deps);
    const again = todo.length ? [] : meshPlan(boxesOf(), deps, { again: true });
    const busy = starting || (!todo.length && !!stageJob('mesh'));
    const n = planCount(todo.length ? todo : again, 'mesh');
    whole.disabled = busy || !n;
    textures.sync();
    whole.show({ words: busy ? 'Generating 3D…' : todo.length || !again.length ? 'Generate 3D' : 'Generate 3D again',
      icon: 'cube', count: n, busy });
    const does = todo.length ? planSummary(todo) : n ? `${planSummary(again)} Every one is made anew.` : '';
    whole.title = busy ? 'The 3D models are being made. The props’ tiles say how far each one is.'
      : n ? `${does} ${texturesOn('mesh') ? 'Each gets its shape and its texture.'
        : 'Each gets its shape alone, with plain grey maps in place of a texture (Textures now: NO).'}`
        : boxesOf().length ? 'Every prop has its 3D model. A prop needs a picture before it can become 3D.'
          : 'Make some props in Images first.';
  }
  el.sync = sync;
  el.offered = whole.offered;
  return el;
}

// ---- one prop -------------------------------------------------------------------------------------

function buildProp(prop) {
  const id = prop.id;
  const cur = () => getProp(id) || prop;
  const settings = () => cur().mesh?.settings || {};
  const set = (patch) => queueSettings(id, 'mesh', patch);
  const s = settings();

  // ---- left: the model -----------------------------------------------------------------------
  const pane = modelPane({ onView: (mode) => { lastView = mode; } });
  pane.maps.offerWireframe(wireframeOn('mesh', false), (on) => rememberWireframe('mesh', on));
  const busy = busyLayer('mesh');
  const convertText = h('div', { class: 'sv-busy-text' });
  const converting = h('div', { class: 'sv-busy', hidden: true }, spinner(), convertText);
  const go = goButtons();
  // The brushes wait while a job of the prop has its 3D model (the hub would refuse the shape), and while the model
  // is converted.
  const sculpt = createSculptBar({
    busy: () => modelHeld(id) || !converting.hidden,
    brushUp: () => pane.maps.select('none', true),
  });
  pane.stage.append(busy, converting, go, sculpt.el);
  const media = h('div', { class: 'sv-media' }, pane.el);

  let shownModel = null;
  function renderMedia(p) {
    const glb = p.mesh?.glb;
    const chosen = p.images?.chosen;
    const stale = !!glb && !fresh(p);
    pane.badges(
      p.mesh?.imported ? h('span', { class: 'chip', title: 'You imported this model. Its texture maps are listed on the right.' },
        icon('upload'), 'Your own model') : null,
      glb && !meshTextured(p) ? h('span', { class: 'chip', title: NO_TEXTURE_HINT }, icon('info'), NO_TEXTURE) : null,
      stale && againForViews(p)
        ? h('span', { class: 'chip warn', title: 'The multi-view models are here now: make it again to use every view.' },
          icon('alert'), 'Made from the front view only')
        : stale ? h('span', { class: 'chip warn', title: 'The picture or its views changed after this model was made. Make it again to update it.' },
          icon('alert'), 'Made from an older picture') : null);
    // While its 3D model is being made, the picture stays out of the view: a batch takes every prop through each
    // step in turn, so the busy words are about other props too, and the faint picture of this one misled. No 3D
    // model shows while any is being made: the progress stays in its place (HELD), the card is the job's.
    const working = !!jobFor('mesh', p.id);
    const held = !!glb && !!stageJob('mesh');
    const key = held ? 'held' : glb ? `glb|${boxFile(p, glb, 'mesh')}` : `none|${chosen}|${unsupported()}|${working}|${tileable(p)}`;
    if (key === shownModel) return;
    shownModel = key;
    sculpt.unbind();
    if (held) {
      pane.message(h('div'));
      return;
    }
    if (glb) {
      pane.show(boxFile(p, glb, 'mesh'), 'glb', { view: lastView, ...afterMove(ctx, thumbUrl(p, 'mesh')) }).then((shown) => {
        if (!shown || shownModel !== key || !pane.viewer) return;
        sculpt.bind({ viewer: pane.viewer, project: projectId(), propId: id, glb, sculpted: !!cur().mesh?.sculpted });
      });
      return;
    }
    const picture = chosen && !working ? h('img', { class: 'sv-ghost-pic', src: boxFile(p, chosen, 'images'), alt: '', draggable: 'false' }) : null;
    pane.message(h('div', { class: 'sv-pic-note' }, picture,
      !chosen ? emptyState('image', 'No picture yet', 'This prop needs a picture before it can become 3D.',
        h('button', { class: 'btn ghost', onclick: () => ctx?.goto('images') }, icon('image'), 'Go to Images'))
        : tileable(p) ? emptyState('image', 'A tileable texture', 'It gets no 3D model: “Generate 3D” passes it by. '
          + 'To make one from this picture, untick Tileable in Images.',
        h('button', { class: 'btn ghost', onclick: () => ctx?.goto('images') }, icon('image'), 'Go to Images'))
        : unsupported() ? emptyState('alert', 'This computer can’t make 3D models from pictures', toolGate('mesh').text,
          h('p', { class: 'hint' }, 'You can still use 3D models of your own: press “Import 3D model” on the left.'))
          : emptyState('cube', 'Ready to become 3D', `${viewCount(p) >= 2 ? `Its ${viewCount(p)} views become one model. `
            : ''}${GO_HINT}`)));
  }

  // ---- right: the prop, its settings or its imported maps ---------------------------------------
  const heading = boxHeading();
  // Shape: Hi3D or Pixal3D, with Hi3D's credit under it while Hi3D is picked.
  const shape = segmented(SHAPES, meshGeometry(prop), async (v) => {
    if (v === 'hi3d' && !(await agreeToHi3d())) {   // declined, or Hi3D is not here: the Shape stays as it was
      syncShape(cur());
      return;
    }
    set({ geometry: v });
    syncShape(cur());
  });
  shape.setAttribute('aria-label', 'Shape');
  const poweredBy = poweredByHi3d();
  // Every setting on one line, its control beside its name (rowField): the panel is half as tall. Hi3D's credit has
  // the line under the Shape, which is its own also while it does not show: the settings under it never move.
  const shapeField = rowField('Shape', shape);
  shapeField.classList.add('sv-shape');
  shapeField.append(poweredBy);
  const hi3dBox = hi3dDownloadNote(() => sync(cur()));
  /** The Shape as the prop has it, Hi3D's credit while Hi3D is picked, and its download's state. */
  function syncShape(p) {
    shape.set(meshGeometry(p));
    poweredBy.style.visibility = meshGeometry(p) === 'hi3d' ? '' : 'hidden';
    hi3dBox.sync(unsupported() ? null : shapeNote(p, store.status));
  }
  const quality = segmented([
    { value: 1024, label: 'Standard 1K', title: '1024 voxel grid' },
    { value: 1536, label: 'High 1.5K', title: '1536 voxel grid' },
  ], s.resolution ?? DEFAULT_QUALITY, (v) => set({ resolution: v }));
  const qualityField = rowField('Quality', quality, QUALITY_HINT);
  /** The quality the prop is set to (High for every prop, several views or one, until the artist picks Standard). */
  function syncQuality() {
    quality.set(settings().resolution ?? DEFAULT_QUALITY);
  }
  const detail = sliderField('High-poly detail', {
    value: s.decimation_target ?? DEFAULT_DETAIL,
    toPos: (v) => Math.round((Math.log(v / DETAIL_MIN) / Math.log(DETAIL_MAX / DETAIL_MIN)) * 1000),
    fromPos: (pos) => Math.round((DETAIL_MIN * (DETAIL_MAX / DETAIL_MIN) ** (pos / 1000)) / 10_000) * 10_000,
    format: (v) => `${formatCount(v)} tris`,
    onInput: (v) => set({ decimation_target: v }),
    hint: 'Fewer triangles make a lighter file. Retopo cleans it up afterwards anyway.',
    row: true,
  });
  const texture = segmented([
    { value: 1024, label: '1K' }, { value: 2048, label: '2K' }, { value: 4096, label: '4K' },
  ], s.texture_size ?? 4096, (v) => set({ texture_size: v }));
  const seed = seedInput(s.seed ?? 0, (v) => set({ seed: v }), { randomMeansMinusOne: false });
  const faster = fasterSwitch('mesh');     // the hub's, for every prop (faster.js)
  // The project's steps for the prop's Shape: every 3D model the project makes from now on (rules.stepsOf).
  const steps = countInput((n) => attempt(() => setSteps('mesh', meshGeometry(cur()), n)));
  steps.input.setAttribute('aria-label', STEPS_TITLE);
  const stepsHint = h('span');
  const more = h('details', { class: 'fold' }, h('summary', null, 'More'),
    h('div', { class: 'sv-group' }, rowField(STEPS_TITLE, steps, stepsHint), faster));
  const settingsGroup = h('div', { class: 'sv-group' },
    shapeField,
    hi3dBox,
    qualityField,
    detail,
    rowField('Texture size', texture, 'Resolution of the colour texture.'),
    rowField('Seed', seed, 'Change it for a different take on the same picture.'),
    more);
  const maps = detectedMaps({
    onBusy: (text) => {
      converting.hidden = !text;
      convertText.textContent = text || '';
    },
  });

  // How the model was made, when it matters: the 3D generator's note about it, a view missing, views that
  // wait on another picture, and the multi-view models several views need (a one-time download).
  const madeNote = h('div', { class: 'sv-warning', hidden: true }, icon('alert'), h('span'));
  const frontNote = h('div', { class: 'sv-warning', hidden: true }, icon('alert'), h('span', null, NO_FRONT));
  const asideNote = h('div', { class: 'sv-mv-note', hidden: true }, icon('info'), h('span'));
  const smallNote = h('div', { class: 'sv-mv-note', hidden: true }, icon('info'), h('span'));
  const mvText = h('span');
  const mvBar = progressBar(0);
  const mvBtn = h('button', {
    class: 'btn ghost small', onclick: () => getMultiview(),
    title: 'Spellcast3D downloads them once, in the background, into its models folder. You can go on working meanwhile.',
  }, icon('download'), 'Download (22 GB)');
  const mvNote = h('div', { class: 'sv-mv-note', hidden: true }, icon('info'), h('div', { class: 'sv-mv-body' }, mvText, mvBar, mvBtn));
  let asking = false;   // until the hub has started the download: a double click asks once
  async function getMultiview() {
    if (asking) return;
    asking = mvBtn.disabled = true;
    await attempt(() => downloadMultiview());
    asking = false;
    sync(cur());
  }

  const makeLabel = h('span');
  const makeBtn = h('button', { class: 'btn primary big sv-wide', onclick: () => make() }, icon('cube'), makeLabel);
  const exports = exportButtons('mesh', { before: () => sculpt.flush() });
  const gate = gateLine('mesh', { unsupported: 'You can still import 3D models of your own with “Import 3D model”.' });
  const error = errorLine('mesh');
  const foot = h('div', { class: 'sv-foot' }, error, gate, exports, makeBtn);
  const side = h('div', { class: 'sv-side' },
    h('div', { class: 'sv-side-scroll' }, heading, madeNote, frontNote, asideNote, smallNote, mvNote, settingsGroup, maps),
    foot);
  const el = h('div', { class: 'sv sv-mesh' }, media, side);

  let starting = false;   // until the job is queued: a double click must not queue it twice
  async function make() {
    if (starting) return;
    starting = makeBtn.disabled = true;
    await attempt(() => startJob('mesh', [id]));
    starting = false;
    sync(cur());
  }

  /** "Made in 45 s · Seed 1234 · 4 views": the model's numbers on one line, under the prop's name. */
  function statsLine(p) {
    const st = p.mesh?.glb ? p.mesh.stats || {} : {};
    return [
      typeof st.seconds === 'number' ? `Made in ${duration(st.seconds)}` : '',
      !p.mesh?.imported && st.seed != null ? `Seed ${st.seed}` : '',
      !p.mesh?.imported && st.views >= 2 ? `${st.views} views` : '',
      st.steps ? `${st.steps} ${STEPS_TITLE.toLowerCase()}` : '',
      p.mesh?.glb && !meshTextured(p) ? NO_TEXTURE : '',
    ].filter(Boolean).join(' · ');
  }

  /**
   * The notes over the settings: the 3D generator's warning about the model (it may be stretched...); a
   * front view missing among several views; views that wait on another of its pictures, which it still has
   * (this one has none and is made into 3D alone: rules.asideHint); views that are small slices of a sheet
   * (a softer model: rules.smallViewsHint); and the multi-view models several
   * views need: a quiet offer to download them, their download's progress, or why it stopped. (A model made
   * from the front view alone says so on the model once they are here: made again, it uses every view.)
   */
  function syncNotes(p) {
    const views = effectiveViews(p.images);
    const several = views.length >= 2 && !unsupported();
    const mv = store.status?.multiview;
    const made = p.mesh?.glb && !p.mesh.imported ? p.mesh.stats || {} : null;
    mvNote.hidden = !several || !mv || mv.available;
    // "Used the front view only: the multi-view models aren't downloaded yet" says what the download note
    // says (or is out of date once they are here): said once.
    const warning = ((mv?.available || !mvNote.hidden ? made?.warning?.replace(FRONT_ONLY, '') : made?.warning) || '').trim();
    madeNote.hidden = !warning;
    madeNote.lastChild.textContent = warning;
    frontNote.hidden = !several || views.some((v) => v.view === 'front');
    // Only for views on pictures the prop still has (rules.viewsAside): never for a picture that just has none.
    const aside = asideHint(p.images);
    asideNote.hidden = !aside || unsupported();
    asideNote.lastChild.textContent = aside;
    // Small slices of a sheet make a softer model than full pictures (rules.smallViewsHint).
    const small = several ? smallViewsHint(p.images) : '';
    smallNote.hidden = !small;
    smallNote.lastChild.textContent = small;
    if (mvNote.hidden) return;
    const f = mv.total_bytes ? Math.min(1, (mv.done_bytes || 0) / mv.total_bytes) : null;
    mvText.textContent = mv.downloading
      ? `Downloading multi-view models…${f == null ? '' : ` ${Math.round(f * 100)}%`}`
      : mv.error ? `The multi-view models could not be downloaded: ${mv.error}`
        : 'Multi-view needs a one-time 22 GB download of extra Pixal3D models. Until then the front view is used.';
    mvNote.title = mv.downloading && mv.total_bytes
      ? `${formatBytes(mv.done_bytes || 0)} of ${formatBytes(mv.total_bytes)}. The front view is used until they are here.` : '';
    mvBar.hidden = !mv.downloading;
    mvBar.set(f);
    mvBtn.hidden = !!mv.downloading;
    mvBtn.disabled = asking;
    mvBtn.lastChild.textContent = mv.error ? 'Try again' : 'Download (22 GB)';
    mvNote.classList.toggle('failed', !mv.downloading && !!mv.error);
  }

  function sync(p) {
    const j = jobFor('mesh', id);
    // Its job has begun it: it is on the 3D generator now, or waits there for its next step.
    const begun = j?.phase === 'running' || j?.phase === 'resting';
    const canMake = !!p.images?.chosen && !unsupported() && !tileable(p);
    settingsGroup.hidden = !canMake;
    go.sync();
    makeBtn.hidden = !canMake || !forOneShows('mesh', go.offered());
    makeBtn.disabled = starting || !!j || !gateOpen(toolGate('mesh'));
    makeBtn.classList.toggle('working', !!j);
    makeLabel.textContent = j ? (begun ? 'Making 3D…' : 'Waiting…')
      : p.mesh?.glb ? 'Make 3D again' : 'Make 3D model';
    // A fresh model needs nothing: making it again is there, quietly, under its export buttons.
    const quiet = !j && fresh(p);
    makeBtn.classList.toggle('primary', !quiet);
    makeBtn.classList.toggle('big', !quiet);
    makeBtn.classList.toggle('ghost', quiet);
    exports.sync(p.mesh?.glb ? p : null, !j);
    gate.sync();
    gate.hidden ||= !p.images?.chosen;   // an imported prop needs no 3D generator
    error.sync(p);
    busy.sync(p, p.mesh?.glb ? HELD : '');
    syncShape(p);
    syncQuality();
    steps.set(stepsOf(store.project, 'mesh', meshGeometry(p)), STEPS[meshGeometry(p)]);
    stepsHint.textContent = STEPS[meshGeometry(p)].hint;
    faster.hidden = !faster.applies();
    faster.sync();
    syncNotes(p);
    heading.set(p, p.mesh?.imported ? 'Your own 3D model' : statsLine(p),
      p.images?.chosen ? thumbUrl(p, 'images') || boxFile(p, p.images.chosen, 'images') : thumbUrl(p, 'mesh'));
  }

  const update = (p) => {
    renderMedia(p);
    maps.update(p);
    sync(p);
  };

  return {
    key: id, el, update,
    destroy() {
      sculpt.destroy();
      pane.destroy();
    },
  };
}

// ---- no props yet ---------------------------------------------------------------------------------

function buildEmpty() {
  const choose = async (folder) => {
    const files = await pickModelFiles(folder);
    if (files.length) dropped(files);
  };
  const el = h('div', { class: 'sv sv-mesh sv-single' },
    h('div', { class: 'sv-stagebox sv-dropspace' }, emptyState('cube', 'No props here yet',
      'Make some props in Images and press “Generate 3D”. Or bring a 3D model of your own: press “Import 3D model”, '
      + 'or drop its files (FBX, OBJ, GLB or glTF with its textures, a folder or a .zip) here.',
      h('button', { class: 'btn ghost', onclick: () => ctx?.goto('images') }, icon('image'), 'Go to Images'),
      h('button', { class: 'btn ghost', onclick: () => choose(false) }, icon('upload'), 'Import a 3D model…'),
      h('button', { class: 'btn ghost', onclick: () => choose(true) }, icon('folder'), 'Choose a folder…')),
    donateCorner()));
  return { key: 'empty', el, update() {}, destroy() {} };
}

// ---- per prop, for the props list -----------------------------------------------------------------

function status(prop) {
  const job = jobState('mesh', prop);
  if (job) return job;
  if (prop.mesh?.glb) {
    return fresh(prop) ? { state: 'done', message: prop.mesh.imported ? 'Your own 3D model' : 'Has its 3D model' }
      : againForViews(prop) ? { state: 'stale', message: 'Made from the front view only: make it again to use every view' }
        : { state: 'stale', message: 'Made from an older picture: make it again' };
  }
  if (!prop.images?.chosen) {
    return jobFor('images', prop.id) ? { state: 'waiting', message: 'Waiting for its picture' }
      : { state: 'unreachable', message: 'No picture yet' };
  }
  if (tileable(prop)) return { state: 'unreachable', message: 'A tileable texture: it gets no 3D model' };
  if (unsupported()) return { state: 'unreachable', message: 'This computer can’t make 3D models from pictures' };
  return { state: 'idle', message: 'Not made into 3D yet' };
}

// ---- the stage view -------------------------------------------------------------------------------

function render() {
  if (!host) return;
  const { box: prop } = focusBox(ctx, 'mesh', { needsWork: (b) => !fresh(b) && !tileable(b), previousId: shownId });
  shownId = prop?.id ?? null;
  if (view?.key !== (prop ? prop.id : 'empty')) {
    view?.destroy();
    view = prop ? buildProp(prop) : buildEmpty();
    root.replaceChildren(view.el, importLine);
    fadeIn(view.el);
  }
  if (prop) view.update(prop);
}

export default {
  id: 'mesh',
  title: '3D',
  // The call to action that leads here. It queues nothing: this stage loads the 3D generator, and the artist starts
  // the models here - with their texture or without (the stage's own buttons).
  enter: {
    label: 'Generate 3D',
    hover: 'Loads 3D-generation neural nets, so you can create 3D models for all the images in one pass.',
  },
  plus: 'import',

  mount(el, c) {
    host = el;
    ctx = c;
    root = h('div', { class: 'sv-root' });
    modelDropTarget(root, dropped);
    host.replaceChildren(root);
    render();
  },

  update(c) {
    ctx = c;
    render();
  },

  unmount() {
    view?.destroy();
    view = null;
    host = root = null;
  },

  status,

  /** The prop the workbench shows. */
  shownId: () => shownId,

  /**
   * On to Omni-Texture (which is optional: the call to action only goes there) once every prop that can have a 3D
   * model has one - never a tileable texture, nor a prop without a picture - and none is being made. Where this
   * computer makes no 3D models nothing is waited for.
   */
  ctaEnabled() {
    if (unsupported()) return { enabled: true };
    if (stageJob('mesh')) return { enabled: false, blocked: true, hint: MAKING };
    const missing = meshMissing(boxesOf()).length;
    return missing ? { enabled: false, blocked: true, hint: missingHint(missing) } : { enabled: true };
  },

  /** Imports the artist's own 3D model (its files, or a .zip) as a new prop. */
  async onPlus() {
    refuseImport();
    const files = await pickModelFiles();
    if (files.length) await importNewProp(files);
  },
};
