// Stage 3, Omni-Texture (optional): for the props the artist chooses, the 3D model's colour texture is painted anew -
// Qwen-Image 2.1 paints the model seen from a few sides (the hub's omnitexture.VIEW_COUNT), together in one picture
// where they fit (a sheet: omnitexture.sheets), and each view is projected back onto it - into a copy of the model
// (omnitexture.glb). "Skip | Include" on a prop's tile leaves it out or chooses it (tileChoice / chooseTile, saved as
// omnitexture.settings.chosen); a click on the tile only opens the prop. "Omni-Texture the chosen", in the viewport's
// lower-left corner, starts one job for the chosen props that lack a fresh one. The viewport shows the result, or
// the 3D model (the switch at its top right); on the right, the pictures that went onto the model: with the pointer
// over one the model shows that view's share alone, drawn as the view chosen under the viewport draws the model
// (viewer3d.js setLayer); Alt + click on one shows what Qwen-Image was given for it and what it answered (showInputs);
// its × takes it off the model again (takeOff: Ctrl+Z brings it back), and a click anywhere on it hides it there or
// shows it again - the eye in its middle says which (setHidden: the painted views all together, a repaint alone).
// The hub is asked to ready its worker for that click as a result with repaints comes on screen, and for a click
// on any of them as the pointer comes to the pictures (readyWorker), so that the first click is as quick as the
// next - where the hub sees fit: not beside a job. Retopo reads the 3D model's shape
// either way; Projection bakes the result's colours, as shown, while it is used (rules.omnitextureUsed).
// The artist may paint with the marker and the clone stamp of the viewport's bottom-right corner (saved into the step
// shown as hand paint), and mask what came out wrong with the mask marker and have it painted again as seen from
// there ("Render Masked": stages/maskbar.js) - on an Omni-Texture, and as well on any prop's 3D model, chosen or not:
// the first tool taken up makes a copy of that model the first step of a result of its own texture (begin: the hub's
// .../omnitexture/own; rules.omniOwn), and a job that paints the prop later keeps all of it on top of its views.
// Before the page has the hub make the steps again - a job, a fade, a picture taken off - the hand paint is in the
// files: the hub takes none while that is under way.
// The call to action goes on to Retopo and paints nothing: Omni-Texture is only ever started by its own button.

import { api, propApi } from '../api.js';
import { h, plural } from '../dom.js';
import { icon } from '../icons.js';
import { ACTIVE_JOB, boxesOf, getProp, jobFor, projectId, store } from '../store.js';
import { queueSettings, replaceProp, startJob } from '../actions.js';
import { field, segmented } from '../controls.js';
import { attempt, confirmDialog, modal, toastError } from '../ui.js';
import {
  INPUTS_KEY, afterMove, boxFile, boxHeading, busyLayer, donateCorner, emptyState, errorLine, fadeIn,
  figure, focusBox, forOneShows, gateLine, gateOpen, jobState, liveDeps, popStageButton, pressStage, showConfigFile,
  stageButton, stageJob, statsBlock, thumbUrl, toolGate,
} from './common.js';
import {
  OMNI_BOLDNESS, TAKEN_OFF, meshTextured, omniBatch, omniBoldness, omniChosen, omniDetailAsked, omniDetailMade, omniDetailPair, omniFront, omniOwn, omniRepaints, omniStatus, omniTakeOff,
  omniTakenOff, omniTextured, omniViews, omniViewsEye, omniViewsHidden, omnitextureFresh, tileable,
} from './rules.js';
import { DEFAULT_VIEW, modelPane, rememberWireframe, wireframeOn } from './preview.js';
import { livePreview } from './images.js';
import { createFadeSlider } from './fadeslider.js';
import { fasterSwitch } from './faster.js';
import { createMaskBar, renameModels, tookOff } from './maskbar.js';
import { createExamplesBox } from './omniexamples.js';

const INTRO = 'Pick “Include” on each prop on the left that needs Omni-Texture, then press “Omni-Texture the chosen” '
  + 'at the lower left. Click a prop to look at it: you can also paint on it, or mask a part and have only that painted '
  + 'again, without choosing it.';
const TICK = 'Pick “Include” on its tile on the left to choose it for Omni-Texture.';
// The choice on a prop's tile (tileChoice).
const SKIP = 'skip';
const INCLUDE = 'include';
const WHOLE = 'Take the whole Omni-Texture off this model';
// The eye in the middle of a picture of the list, by what a click on the picture does.
const VIEWS_EYE = {
  hide: 'Hide the painted views - all of them, they go together: the model shows its own texture in their place',
  show: 'Show the painted views on the model again',
};
const REPAINT_EYE = { hide: 'Hide this repaint: the model shows what is under it', show: 'Show this repaint on the model again' };
// In the question before every chosen prop is painted again: the way to paint one of them again.
const ONE_AGAIN = 'To paint only one of them again, press “OmniTex it again” in its panel on the right instead.';
// The side panel's button: the whole Omni-Texture anew, or - while something is masked - the mask alone.
const AGAIN = {
  words: 'OmniTex it again',
  title: 'Qwen-Image paints this prop’s Omni-Texture anew (the one it has now is replaced)',
};
// Beside it, by the prop's Detail: that detail given to the texture the 3D stage made, with Qwen-Image left out
// (the job's from_model: adapters/omnitexture.py FROM_MODEL). None while Detail is "Original".
const OWN = {
  upscaled: { words: 'Upscale its original', does: 'made twice as fine by the sharpening network' },
  detailed: { words: 'Detail its original', does: 'drawn again in detail by SeedVR2' },
};
const ownTitle = (does) => `Leaves Qwen-Image out: the texture the 3D stage gave this prop, as seen from every side, `
  + `is ${does} and put back onto the model. It replaces the Omni-Texture the prop has now.`;
const MASKED = {
  words: 'Render Masked',
  title: 'Qwen-Image repaints only what you masked, as you see it from here. (Put the mask marker down and discard '
    + 'the mask to paint the whole Omni-Texture again.)',
};
// The panel's Detail: how fine the props' painted views lie on their models (rules.js OMNI_DETAILS), each on two
// lines like the Images stage's models. The project's: picked on one prop, it is every prop's (setForAll). The hub
// says which of them it can make (status.omnitexture_details).
const DETAILS = [
  { value: 'original', name: 'Original', title: 'The painted views go onto the model as Qwen-Image paints them.' },
  {
    value: 'upscaled', name: 'Upscaled', note: '(Better)',
    title: 'Once the props are painted, a sharpening network makes every painted view twice as large before it goes '
      + 'onto the model: crisper edges and finer grain. Takes about a minute more per prop.',
  },
  {
    value: 'detailed', name: 'Detailed', note: '(Best)',
    title: 'Once the props are painted, a second image model (SeedVR2) draws every painted view again at twice the '
      + 'size - clean edges, flat panels, real bevels - before it goes onto the model. About a minute and a half '
      + 'more per prop.',
  },
];
// Over the settings the next painting takes: they change nothing of the model shown.
const GENERAL = 'Global Render Settings';
const GENERAL_HINT = 'Used the next time props are painted.';
// The result's Detail row: its switch shows the result as painted, or with its Detail.
const DETAIL_SWITCH = 'Switch between the result with its Detail and as it was painted, before the Detail';
const DETAIL_COMING = 'Its network is not on this PC yet: Spellcast3D downloads it at its next start.';
// Under the Detail while it is "Detailed": how freely SeedVR2 redraws (the prop's detail_boldness, 0 .. 50 %).
const BOLD = 'How freely SeedVR2 redraws the views. At 0 it keeps closest to what was painted. Higher, it is given a '
  + 'smaller picture to draw from and invents more: new plates, rivets and wear on hard surfaces. It takes no longer.';
// What the window of a view's inputs calls the picture the Detail pass made of it (the prop's result was made so).
const LARGER = {
  upscaled: 'Made twice as large by the upscaler (“Upscaled”): what went onto the model',
  detailed: 'Drawn again at twice the size by SeedVR2 (“Detailed”): what went onto the model',
};
/**
 * A setting every prop of the project shares (the hub gives it to them all: projects.py OMNITEXTURE_SHARED): on
 * every prop of the page at once, and saved through the prop `id`.
 */
function setForAll(id, patch) {
  for (const p of store.project?.props || []) {
    if (p.id !== id) p.omnitexture = { ...p.omnitexture, settings: { ...p.omnitexture?.settings, ...patch } };
  }
  queueSettings(id, 'omnitexture', patch);
}

/** Whether the hub can make that kind of detail here (status.omnitexture_details). */
const detailReady = (kind) => kind === 'original'
  || (Array.isArray(store.status?.omnitexture_details)
    && store.status.omnitexture_details.some((k) => k?.kind === kind && k.ready === true));
const WHAT = 'Qwen-Image 2.1 paints the 3D model from a few sides and the pictures are projected back onto it: a new, sharper '
  + 'colour texture. The shape stays the same, and Project bakes these colours.';
const LIVE_LINGER_MS = 600;   // the last rough picture stays this long after its prop: the model arrives meanwhile
// While the artist masks, the hub is asked this often to keep its worker ready for the repaint (it lets an unused
// one go after two minutes) - and sooner again when it said a job was at work.
const READY_TO_MASK_MS = 60_000;
const READY_RETRY_MS = 5_000;
// While a whole Omni-Texture is being painted no prop's model shows (the card is the job's), its progress in its place.
const HELD = 'The models show once the Omni-Texture is done';
/** The whole Omni-Texture job that waits or runs (not a masked repaint: models show beside that), else null. */
const wholeJob = () => {
  const j = stageJob('omnitexture');
  return j && !j.retouch ? j : null;
};

let host = null;
let ctx = null;
let view = null;          // what is on screen: {key, el, update(prop), destroy()}
let shownId = null;       // the prop shown last, kept while nobody picks another
// The material the artist picked last (None, Base colour...), kept across the Original | Omni-Texture switch and
// the props, as Projection keeps its own.
let lastView = DEFAULT_VIEW;

/** Omni-Texture can run here (Qwen-Image 2.1 is the image generator, and it can run or is installing). */
const canRun = () => gateOpen(toolGate('omnitexture'));
/** The prop's tile offers "Skip | Include" (tileChoice). */
const canChoose = (prop) => canRun() && !prop.draft && !tileable(prop) && !jobFor('omnitexture', prop.id);

/** An Omni-Texture job waits or runs. */
const working = () => (store.jobs || []).some((j) => j.stage === 'omnitexture' && ACTIVE_JOB.has(j.status));

/** 45 -> "45 s", 635 -> "10 min 35 s". */
const duration = (seconds) => {
  const s = Math.round(seconds);
  return s < 120 ? `${s} s` : `${Math.floor(s / 60)} min${s % 60 ? ` ${s % 60} s` : ''}`;
};

// ---- one view's inputs ------------------------------------------------------------------------------------------

// What a view's picture 1 showed (request.json "shown"; records older than it showed the depth map).
const SHOWN_AS = {
  clay: 'the model in plain grey, lit from the side',
  depth: 'the depth map',
  normal: 'the model’s normal map',
  texture: 'the model with its own texture',
};

// What a repaint's pictures are, by their number (adapters/omnitexture.py RETOUCH_PICTURES and the example). The
// example is the prop's own picture (request.json's retouch.example names its side; retouch.delit: its lighting was
// taken off first; retouch.mirrored: given flipped left to right, the camera looking from behind that side); before
// that it was the model from the nearest camera around it (retouch.example_view), and at first your view without
// the mask. retouch.smooth: the depth map went without the model's facets ("No Facets"). `held`: the painting was
// drawn anew where the view is masked and held to the view elsewhere (request.json's redrawn); before that it
// started from it.
const repaintGiven = ({ example, mirrored, delit, smooth, example_view: from } = {}, held = false) => ({
  1: `Picture 1, also what it ${held ? 'is held to outside the mask' : 'starts from'}: your view of the model, what you masked in magenta`,
  2: `Picture 2: the depth map from there${smooth ? ', its facets blurred away (No Facets)' : ''}`,
  3: `Picture 3, the example: ${example ? `the prop’s own picture of its ${example}${delit ? ', its lighting taken off' : ''}${
    mirrored ? ', mirrored: you look from behind it' : ''}`
    : from ? `the model from the ${from}, the nearest camera around it` : 'the model without the mask'}`,
});

/**
 * What Qwen-Image was given for one picture of the list and what came back (Alt + click on it), from the files
 * kept in its folder (request.json names the words and the pictures in the order it got them).
 * shown: a painted view {folder, side, picture, albedo, sheet: the sheet's folder or null, together: its views'
 * sides} - one painted together with others in one picture has that sheet's files, the whole sheet's pictures -,
 * or a repaint {folder: the one its pictures are kept in, repaint: its number in the list}.
 */
async function showInputs(prop, shown) {
  const file = (rel) => boxFile(prop, rel, 'omnitexture');
  const base = shown.sheet || shown.folder;
  const whole = (name) => file(`${base}/${name}`);
  let record;
  let lightOff = !!shown.albedo;
  try {
    const res = await fetch(whole('request.json'));
    if (!res.ok) throw new Error(`The record of this picture could not be read (error ${res.status}).`);
    record = await res.json();
    // A repaint made when a repaint's lighting was still taken off kept that picture: its file says so.
    if (shown.repaint) lightOff = (await fetch(whole('albedo.png'))).ok;
  } catch (e) {
    toastError(e);
    return;
  }
  // The result shown was made from the views made larger (the Detail pass): that picture too, beside it.
  const kind = omniDetailMade(prop.omnitexture);
  const larger = LARGER[kind] ? [figure(whole(`${kind}.png`), LARGER[kind])] : [];
  if (record.from_model) {          // "Upscale / Detail its original": Qwen-Image was not asked
    modal({
      title: `The ${shown.side} view: the 3D model’s own texture`,
      wide: true,
      className: 'ot-inputs',
      body: h('div', { class: 'stack' },
        h('div', { class: 'hint' }, 'Qwen-Image painted nothing here: the texture the 3D stage gave the model, as this '
          + 'camera sees it, went onto the model - made finer first, by the prop’s Detail.'),
        field('The pictures', h('div', { class: 'ot-inputs-grid' }, [
          figure(whole('answer.png'), shown.sheet ? 'The model’s own texture, every view in its place' : 'The model’s own texture from there'),
          figure(whole('1-render.png'), 'The model’s depth from there: where the figures are'),
          figure(whole(record.painted_where || '2-mask.png'), 'Where the picture went onto the model (white), fading out at the edge'),
        ])),
        larger.length ? field('What came back', h('div', { class: 'ot-inputs-grid' }, larger)) : null,
        h('div', { class: 'hint' }, `The files: projects/${projectId()}/props/${prop.id}/${base}`)),
      actions: [{ label: 'Close', value: true }],
    });
    return;
  }
  const lines = (Array.isArray(record.pictures) ? record.pictures : [])
    .map((line) => /^picture (\d+): (prop: )?(.+)$/.exec(line)).filter(Boolean);
  // Captions by file: picture 2 was the mask at first, then the model with its own texture, and is now the prop's
  // own picture (the example; request.json's "example" names its side).
  const start = record.start_image || '1-render.png';
  const viewCaption = (n, own, name) => `Picture ${n}${!own && name === start ? ', also what it starts from' : ''}`
    + (n === 1 ? `: ${SHOWN_AS[record.shown] || SHOWN_AS.depth}`
      + (shown.sheet ? ', every view in its place' : '') + (record.painted_where ? '' : ', earlier views over it')
      : !own && name === 'model.png' ? ': the model with the texture the 3D stage gave it'
        : !own && name === record.mask_image ? ', the mask: white is painted'
          : record.example && (own ? n === 2 : name === '2-example.png')
            ? `, the example: the prop’s own picture of its ${record.example}`
            : own && record.examples?.[n - 3] ? `, an example too: the prop’s own picture of its ${record.examples[n - 3]}`
              : !own && name === '3-examples.png' ? (record.examples?.length === 1
                ? `, an example too: the prop’s own picture of its ${record.examples[0]}`
                : `, more examples in one picture: the prop’s own pictures of its ${(record.examples || []).join(', ')}`)
            : `: the prop’s own picture${!own && record.pictures_size
              ? `, blurred (shrunk to ${record.pictures_size} px and enlarged back)` : ''}`);
  // How large Qwen-Image's own copy of a picture is, when the request said (request.json's ref_sides).
  const seenAt = (n) => (record.ref_sides?.[n - 1] ? ` (Qwen-Image sees it at ${record.ref_sides[n - 1]} px)` : '');
  const given = lines.map(([, number, own, name]) => figure(file(own ? name : `${base}/${name}`),
    shown.repaint ? repaintGiven(record.retouch, !!record.redrawn)[Number(number)] || `Picture ${number}`
      : viewCaption(Number(number), own, name) + seenAt(Number(number))));
  // A sheet of a model with its own texture starts from that model, one step in, without it being a picture
  // Qwen-Image sees.
  if (!shown.repaint && !lines.some(([, , own, name]) => !own && name === start)) {
    given.push(figure(whole(start), 'Not a picture it sees: what the painting starts from, one step in - the model '
      + 'with the texture the 3D stage gave it'));
  }
  // Since Qwen-Image is given no mask: where its painting went onto the model, faded out towards the edge.
  if (record.painted_where) {
    given.push(figure(whole(record.painted_where),
      'Not given to Qwen-Image: where its painting went onto the model (white), fading out at the edge'));
  } else if (record.mask_image && !lines.some(([, , own, name]) => !own && name === record.mask_image)) {
    given.push(figure(whole(record.mask_image), 'Not a picture it sees: the area it paints (white), the engine’s mask'));
  }
  if (record.redrawn) {
    given.push(figure(whole(record.redrawn), 'Not a picture it sees: what it draws anew (white); everywhere else its '
      + 'painting is held to picture 1'));
  }
  // A sheet's own pictures (all its views); a view painted alone and a repaint have them in their folder.
  const landed = shown.sheet || shown.repaint ? whole('projected.png') : shown.picture;
  const back = lightOff ? [figure(whole('answer.png'), 'Qwen-Image’s painting'),
    figure(whole('albedo.png'), 'Its lighting taken off'), figure(landed, 'What went onto the model')]
    : [figure(shown.sheet || shown.repaint ? whole('answer.png') : shown.picture,
      'Qwen-Image’s painting, as it went onto the model')];
  const others = (shown.together || []).filter((side) => side !== shown.side);
  const tries = record.retouch?.tries?.length || 1;
  modal({
    title: shown.repaint ? `Repaint ${shown.repaint}: what Qwen-Image was given`
      : shown.sheet ? `The ${shown.side} view, painted in one picture with ${others.length === 1 ? `the ${others[0]}`
        : `${others.length} others`}: what Qwen-Image was given`
        : `The ${shown.side} view: what Qwen-Image was given`,
    wide: true,
    className: 'ot-inputs',
    body: h('div', { class: 'stack' },
      field('Words', h('p', { class: 'ot-words' }, record.prompt || '')),
      h('div', { class: 'hint' }, `Qwen-Image 2.1${record.model === 'full' ? '' : ' Turbo'} · seed ${record.seed} · `
        + `${record.steps} steps · strength ${record.strength}`
        + (tries > 1 ? ` · the ${tries === 2 ? 'second' : 'third'} picture (the ones before kept the mask’s shape)` : '')
        + (record.retouch?.wide ? ` · seen ${record.retouch.tan < 0 ? 'in inverse perspective' : 'with less perspective'}` : '')
        + (shown.sheet ? ` · ${record.width} × ${record.height} px, the views: ${(shown.together || []).join(', ')}` : '')),
      field('Pictures given, in this order', h('div', { class: 'ot-inputs-grid' }, given)),
      field('What came back', h('div', { class: 'ot-inputs-grid' }, [...back, ...larger])),
      h('div', { class: 'hint' }, `The files: projects/${projectId()}/props/${prop.id}/${base}`)),
    actions: [{ label: 'Close', value: true }],
  });
}

// ---- "Omni-Texture the chosen", in the viewport's lower-left corner -----------------------------------------------

/**
 * The button that starts the job for the chosen props (rules.omniBatch); "… again" once every chosen prop has a fresh
 * Omni-Texture (asked first: they are painted anew; pressed it is, whatever the answer, so the panel's buttons for one
 * prop show). Hidden while Omni-Texture can't run here (the viewport says why).
 * before(): waited for just before the job is asked for (the hand paint of the prop shown goes into its files).
 */
function goButton({ before = null } = {}) {
  let starting = false;
  const btn = stageButton('ot-go', () => go(), {
    // None of the included can be painted, a tile still offers "Include", and nothing else holds it (a job at work):
    // the pointer on it rings the tiles.
    waitsForTiles: () => !starting && !working() && canRun() && !omniBatch(boxesOf(), liveDeps(), { again: true }).length
      && boxesOf().some((b) => canChoose(b) && !omniChosen(b)),
  });

  async function go() {
    if (starting) return;
    const deps = liveDeps();
    let ids = omniBatch(boxesOf(), deps).map((b) => b.id);
    pressStage('omnitexture');
    if (!ids.length) {
      ids = omniBatch(boxesOf(), deps, { again: true }).map((b) => b.id);
      if (!ids.length || !(await confirmDialog({
        title: `Omni-Texture ${plural(ids.length, 'prop')} again?`, ok: 'Paint them again',
        message: 'Every chosen prop has its Omni-Texture already. Painting them again replaces it with a new one; '
          + `what you painted or had painted again on them stays on top. ${ONE_AGAIN}`,
      }))) {
        render();
        return;
      }
    }
    starting = true;
    sync();
    await before?.();
    await attempt(() => startJob('omnitexture', ids));
    starting = false;
    render();             // (the panel too: its buttons for this prop show from the press on, started or not)
  }

  function sync() {
    const run = canRun();
    btn.hidden = !run;
    if (!run) return;
    const deps = liveDeps();
    const todo = omniBatch(boxesOf(), deps);
    const again = todo.length ? [] : omniBatch(boxesOf(), deps, { again: true });
    const busy = starting || (!todo.length && working());
    const n = todo.length || again.length;
    btn.disabled = busy || !n;
    btn.show({
      words: busy ? 'OmniTexturing…' : todo.length || !again.length ? 'Omni-Texture the chosen' : 'Omni-Texture the chosen again',
      icon: 'sparkles', count: n, busy,
    });
    btn.title = busy ? 'The chosen props are being painted. Their tiles say how far each one is.'
      : n ? `Qwen-Image 2.1 paints a new colour texture for ${plural(n, 'chosen prop')}, from a few sides each.`
        : boxesOf().some((b) => omniChosen(b) && !omniFront(b))
          ? 'A chosen prop needs a Front picture to go by: add one at the top of its panel on the right.'
          : boxesOf().some(omniChosen) ? 'The chosen props need a 3D model first: make them in 3D.'
            : 'Choose props first: pick “Include” on their tiles on the left.';
  }
  btn.sync = sync;
  btn.starting = () => starting;
  return btn;
}

/** What the viewport says when Omni-Texture can't run here (no Qwen-Image 2.1), with the config file one click away. */
function cantRun() {
  const gate = toolGate('omnitexture');
  const link = gate.kind === 'config'
    ? h('button', { class: 'btn ghost', onclick: () => showConfigFile() }, icon('folder'), 'Show the file') : null;
  return emptyState('alert', 'Omni-Texture can’t run here', `${gate.text} ${gate.detail || ''}`.trim(), link);
}

// ---- no prop shown: the stage says what to do -------------------------------------------------------------------

function buildIntro() {
  const go = goButton();
  const note = h('div', { class: 'ot-intro' });
  const stage = h('div', { class: 'sv-stagebox ot-stage' }, note, go, donateCorner());
  const el = h('div', { class: 'sv sv-omnitexture sv-single' }, stage);
  let shown = null;
  return {
    key: 'intro', el,
    update() {
      const run = canRun();
      const key = run ? 'choose' : `cant|${toolGate('omnitexture').text}`;
      if (key !== shown) {
        shown = key;
        note.replaceChildren(run ? emptyState('sparkles', 'Choose the props to Omni-Texture', INTRO,
          h('p', { class: 'hint ot-what' }, WHAT)) : cantRun());
      }
      go.sync();
    },
    destroy() {},
  };
}

function buildEmpty() {
  const el = h('div', { class: 'sv sv-omnitexture sv-single' },
    h('div', { class: 'sv-stagebox' }, emptyState('sparkles', 'No props here yet',
      'Make some props in Images and 3D first. Here you may then give the ones you choose a new, sharper colour texture.',
      h('button', { class: 'btn ghost', onclick: () => ctx?.goto('images') }, icon('image'), 'Go to Images')),
    donateCorner()));
  return { key: 'empty', el, update() {}, destroy() {} };
}

// ---- one prop -------------------------------------------------------------------------------------------------

function buildProp(prop) {
  const id = prop.id;
  const cur = () => getProp(id) || prop;
  // The result shows first; the 3D model a click away (kept while this prop is on screen).
  let side = 'result';
  const sides = segmented([
    { value: 'model', label: 'Original', title: 'The 3D model with its own texture, as the 3D stage made it' },
    { value: 'result', label: 'Omni-Texture', title: '' },      // (named by what the result is: renderMedia)
  ], side, (v) => {
    side = v;
    renderMedia(cur());
  });
  const pane = modelPane({ tools: [sides], onView: (mode) => { lastView = mode; } });
  pane.stage.classList.add('ot-stage');
  pane.maps.offerWireframe(wireframeOn('omnitexture', false), (on) => rememberWireframe('omnitexture', on));
  const busy = busyLayer('omnitexture');
  // While Qwen-Image 2.1 paints this prop: its picture as it forms, under the progress (stages-models.css).
  const live = h('div', { class: 'sv-live', hidden: true }, h('span', { class: 'sv-live-tag' }, 'Rough preview'));
  const go = goButton({ before: () => mask.settle() });
  // The prop is being worked on (its job starting, a fade, a picture being taken off): nothing paints meanwhile.
  let maskChanged = () => {};       // (set once the side panel's button is there)
  let readiedToMask = 0;            // when the hub was last asked to ready its worker for a repaint (syncAgain)
  const mask = createMaskBar({
    busy: () => !!jobFor('omnitexture', id) || starting || go.starting() || !!changing || fade.fading(),
    changed: () => maskChanged(),
  });
  pane.stage.append(mask.cover, live, busy, go, mask.el);
  const media = h('div', { class: 'sv-media' }, pane.el);

  let liveUrl = '';
  let liveImg = null;
  let liveGone = null;
  const hideLive = () => {
    live.hidden = true;
    pane.stage.classList.remove('live');
    liveImg?.remove();
    liveImg = null;
  };
  /**
   * The newest rough picture of the view being painted (images.js livePreview), loaded before it is swapped in;
   * never the next prop's, which is on the card while this one finishes behind it.
   */
  function renderLive() {
    const url = livePreview(jobFor('omnitexture', id), liveUrl, id);
    if (url === liveUrl) return;
    liveUrl = url;
    clearTimeout(liveGone);
    if (!url) {
      if (liveImg) liveGone = setTimeout(hideLive, LIVE_LINGER_MS);
      else hideLive();
      return;
    }
    const next = h('img', { class: 'sv-live-img', alt: 'A rough preview of the view being painted', draggable: 'false' });
    next.onload = () => {
      if (liveUrl !== url) return;
      if (liveImg) liveImg.replaceWith(next);
      else live.prepend(next);
      liveImg = next;
      live.hidden = false;
      pane.stage.classList.add('live');
    };
    next.src = url;
  }

  /**
   * The prop's result to show and to paint: its Omni-Texture, or its own texture as the artist painted it - but not
   * one of its own on a 3D model made again since (it is begun anew on the model the prop has now).
   */
  const resultOf = (p) => (p.omnitexture?.glb && (omnitextureFresh(p) || !omniOwn(p)) ? p.omnitexture.glb : null);

  /** What the viewport shows now: {url, snapshot, step | model: the file, as a result's step or the 3D model} or {empty: <node>}. */
  function target(p) {
    const result = resultOf(p);
    if (result && side === 'result') {
      return { url: boxFile(p, result, 'omnitexture'), step: result,
        snapshot: thumbUrl(p, 'omnitexture') || thumbUrl(p, 'mesh') };
    }
    if (!p.mesh?.glb) {
      return { empty: emptyState('cube', 'No 3D model yet', `This prop becomes 3D in the 3D stage first.${
        canRun() ? ' Chosen, it is painted once it has its model.' : ''}`,
        h('button', { class: 'btn ghost', onclick: () => ctx?.goto('mesh') }, icon('cube'), 'Go to 3D')) };
    }
    return { url: boxFile(p, p.mesh.glb, 'mesh'), model: p.mesh.glb, snapshot: thumbUrl(p, 'mesh') };
  }

  let shown = null;
  let onScreen = null;    // the file the viewport holds: {step} (a result's) or {model} (the 3D model itself)
  let framed = false;     // after the first model, the switch keeps the camera: the artist compares up close
  function renderMedia(p) {
    const result = resultOf(p);
    const own = !!result && omniOwn(p);
    sides.hidden = !result;
    sides.set(side);
    const [, mine] = sides.buttons;
    mine.textContent = own ? 'Painted' : 'Omni-Texture';
    mine.title = own ? 'The same model with what you painted and had painted again on it'
      : 'The same model with its new, painted texture';
    const chosen = omniChosen(p);
    const painted = !!result && !own;       // a job's Omni-Texture
    pane.badges(
      !canRun() ? null
        : !chosen ? h('span', { class: 'chip', title: TICK },
          icon('info'), painted ? 'Not chosen: Project uses its 3D model’s own texture' : 'Not chosen: keeps its own texture')
          : !painted && p.mesh?.glb && !jobFor('omnitexture', p.id)
            ? h('span', { class: 'chip ot-chosen' }, icon('sparkles'), 'Chosen: waits for “Omni-Texture the chosen”') : null,
      painted && !omnitextureFresh(p) ? h('span', {
        class: 'chip warn', title: 'The 3D model was made again after this Omni-Texture. OmniTex it again to use the new one.',
      }, icon('alert'), '3D model changed: Omni-Texture again') : null);
    const t = target(p);
    const held = !!t.url && !!wholeJob();
    const key = held ? 'held' : t.url ? t.url : `empty|${!p.mesh?.glb}`;
    if (key === shown) return;
    shown = key;
    onScreen = null;
    if (held) {
      mask.unbind();
      pane.message(h('div'));
      return;
    }
    if (!t.url) {
      pane.message(t.empty);
      return;
    }
    mask.unbind();
    pane.show(t.url, 'glb', { keepView: framed, view: lastView, ...afterMove(ctx, t.snapshot) })
      .then((ok) => {
        if (!ok) return;
        framed = true;
        if (shown === key) onScreen = t.step ? { step: t.step } : { model: t.model };
        syncMask(cur());
        readyWorker(false);
      });
  }

  /**
   * A tool was taken up on the prop's 3D model (maskbar.js bind's `begin`): the hub makes a copy of that model the
   * first step of a result of its own texture, which the viewport then shows and the tools paint and mask like any
   * result. The copy is loaded as its own model: what the viewer holds of the 3D model itself is never painted (the
   * 3D stage and "Original" here show that one).
   */
  async function begin() {
    const project = projectId();
    const done = await api('POST', `${propApi(project, id)}/omnitexture/own`);
    if (projectId() !== project) return;
    side = 'result';
    replaceProp(done.prop);
  }

  /**
   * The tools (the marker, the clone stamp, the mask marker) are there while Qwen-Image can paint and no Omni-Texture
   * job of this prop waits or runs: on the result's step shown, which they paint - or on the 3D model of a prop
   * without a result, where the first one taken up begins one (begin).
   */
  function syncMask(p) {
    const viewer = pane.viewer;
    const result = resultOf(p);
    const step = onScreen?.step && onScreen.step === result && side === 'result' ? result : null;
    const model = !result && onScreen?.model && onScreen.model === p.mesh?.glb ? onScreen.model : null;
    if (!viewer || !(step || model) || !canRun() || jobFor('omnitexture', id)) {
      mask.unbind();
      return;
    }
    // The 3D model shown for a result taken off stands for that step: Ctrl+Z walks back to the result from it.
    const off = !!model && omniTakenOff(p);
    mask.bind({
      viewer, project: projectId(), propId: id, glb: step || model, step: off ? TAKEN_OFF : null,
      steps: step || off ? p.omnitexture.steps || [] : [],
      // (a result and the same with its Detail: the panel's switch goes between them, Ctrl+Z does not)
      pair: step ? omniDetailPair(p.omnitexture) : null,
      select: (mode) => pane.maps.select(mode, true), begin: step ? null : begin,
    });
  }

  // ---- right: the prop, its result's numbers and the pictures painted -------------------------------------------
  const heading = boxHeading();
  const stats = h('div');
  const pictures = h('div', { class: 'ot-views', onpointerenter: () => readyWorker(true) });
  // The repaints of what the artist masked stand among the views; the one clicked last - until one is clicked, the
  // newest that shows - owns the slider under them while it shows (stages/fadeslider.js), and the prop then shows
  // the model made again.
  let repaints = [];        // those the model shown holds (renderResult)
  let picked = -1;          // the one clicked last (none: the newest that shows)
  const pickedRepaint = () => repaints[picked] ?? repaints.findLast((r) => !r.hidden) ?? null;
  const fade = createFadeSlider(id, {
    before: () => mask.settle(),
    faded: (project, done) => {
      renameModels(project, id, done.renamed);
      replaceProp(done.prop);
    },
    changed: () => syncFade(),
  });
  // A picture's × takes it off the model (POST .../omnitexture/remove: the hub's worker alone, no Qwen-Image): the
  // model without it is the prop's next step, so Ctrl+Z (stages/maskbar.js) shows the picture again. The × beside
  // the heading takes the whole Omni-Texture off the same way: the step after it is none of its models
  // (rules.js TAKEN_OFF), and the prop shows its 3D model.
  // A click on a picture hides it on the model, or shows it again (POST .../omnitexture/hide, the worker alone
  // too): the picture stays in the list, dim under a crossed eye. As a fade, that is no step of its own - the next
  // click takes it back.
  const whole = h('button', {
    type: 'button', class: 'ot-x', hidden: true, title: `${WHOLE} (Ctrl+Z brings it back)`, 'aria-label': WHOLE,
    onclick: () => takeOff({ whole: true }, pictures),
  }, icon('x'));
  const picturesBox = h('div', { class: 'field', hidden: true },
    h('div', { class: 'field-label' }, h('span', null, 'Painted views'), whole), pictures, fade.row);
  let changing = null;      // the tiles whose pictures are being hidden, shown or taken off
  const waits = () => omniTakeOff(cur(), { job: jobFor('omnitexture', id), changing: changing || fade.fading() })
    .waits;
  function syncFade() {
    const made = pickedRepaint();
    const fades = made && !made.hidden ? made : null;        // (a hidden one has no edge to fade)
    fade.show(fades, { any: repaints.length > 0, locked: !!jobFor('omnitexture', id) || !!changing });
    pictures.querySelectorAll('.ot-repaint').forEach((node, i) => node.classList.toggle('picked', repaints[i] === fades));
    for (const kind of ['.ot-x', '.ot-eye']) {
      for (const button of pictures.querySelectorAll(kind)) button.disabled = waits();
    }
    whole.disabled = waits();
  }
  /**
   * The hub's worker is asked to be ready for a click on a picture of the result on screen: on the newest repaint
   * when the result comes on screen, on `every` one when the pointer comes to them.
   */
  function readyWorker(every) {
    if (onScreen?.step && repaints.length && !waits()) fade.ready(every);
  }
  /**
   * A change of the pictures on the model shown, asked of the hub (POST .../omnitexture/<verb> with `body`) while
   * `tiles` wait; told(project, answer) hears its answer before the prop it brings is shown.
   */
  async function change(verb, body, tiles, told) {
    if (waits()) return;
    const project = projectId();
    changing = tiles;
    for (const waiting of tiles) waiting.classList.add('changing');
    syncFade();
    try {
      await mask.settle();
      const done = await api('POST', `${propApi(project, id)}/omnitexture/${verb}`,
        { glb: cur().omnitexture?.glb, ...body });
      told(project, done);
      if (projectId() === project) replaceProp(done.prop);
    } catch (e) {
      toastError(e);
    } finally {
      for (const waiting of tiles) waiting.classList.remove('changing');
      changing = null;
      syncFade();
    }
  }
  const takeOff = (what, tile) => {
    picked = -1;            // (the repaints' places change)
    return change('remove', what, [tile], (project) => {
      if (what.whole) tookOff(project, id);
    });
  };
  /** what: {repaint: the model it made} or {views: true} - the painted views go together, all of them. */
  const setHidden = (what, hidden, tiles) => change('hide', { ...what, hidden }, tiles,
    (project, done) => renameModels(project, id, done.renamed));
  /**
   * A picture of the list in its tile. While the pointer is on it the model shows its `layer` alone. A click
   * anywhere on it hides it or shows it again - eye: {hidden: it is hidden now, words,
   * toggle(tile)}, drawn as the eye in its middle (none: the click does nothing) -, after `pick` (what else a
   * click means); Alt + click shows what Qwen-Image was given (`inputs`). take: {what: as the hub names it, words} -
   * the × in its corner, which takes it off the model.
   */
  function tile(picture, { layer, inputs, eye, take, pick }) {
    const clicked = (e) => {
      e.stopPropagation();
      if (e.altKey) {
        inputs();
      } else if (eye && !waits()) {
        pick?.();
        eye.toggle(box);
      }
    };
    const box = h('div', {
      class: `ot-tile${eye?.hidden ? ' off' : ''}`,
      onpointerenter: () => showLayer(layer),
      onpointerleave: () => showLayer(null),
      onclick: clicked,
    }, picture);
    if (eye) {
      box.append(h('button', {
        type: 'button', class: 'ot-eye', title: eye.words, 'aria-label': eye.words, onclick: clicked,
      }, icon(eye.hidden ? 'eyeoff' : 'eye')));
    }
    if (take) {
      box.append(h('button', {
        type: 'button', class: 'ot-x', title: `${take.words} (Ctrl+Z brings it back)`, 'aria-label': take.words,
        onclick: (e) => {
          e.stopPropagation();
          takeOff(take.what, box);
        },
      }, icon('x')));
    }
    return box;
  }
  const gate = gateLine('omnitexture');
  const error = errorLine('omnitexture');
  let starting = false;
  /** The prop's Omni-Texture made anew: painted by Qwen-Image, or - `fromModel` - from the 3D model's own texture. */
  async function again(fromModel) {
    if (starting) return;
    starting = true;
    syncAgain();
    await mask.settle();
    await attempt(() => startJob('omnitexture', [id], fromModel ? { params: { from_model: true } } : {}));
    starting = false;
    sync(cur());
  }
  // The panel's own button paints the prop's whole Omni-Texture anew - but not while the artist is masking: then
  // it is the mask bar's "Render Masked", so a press meant for the mask never replaces the whole texture.
  const againWords = h('span', null, AGAIN.words);
  const againBtn = h('button', {
    class: 'btn ghost sv-wide', title: AGAIN.title,
    onclick: () => (mask.masking() ? mask.render() : again(false)),
  }, icon('sparkles'), againWords);
  // To its right: the prop's Detail given to the texture the 3D stage made (OWN).
  const ownWords = h('span', null, '');
  const ownBtn = h('button', { class: 'btn ghost sv-wide', hidden: true, onclick: () => again(true) },
    icon('cube'), ownWords);
  // As "Render Masked", the mask's words above it and "No Facets" on its left (maskbar.js `side`).
  const againRow = h('div', { class: 'ot-again' }, mask.side.facets, againBtn, ownBtn);
  function syncAgain() {
    const p = cur();
    const masking = mask.masking();
    // The hub readies its worker for the repaint that follows (and keeps it while the artist goes on masking).
    if (masking && onScreen?.step && !waits() && Date.now() - readiedToMask > READY_TO_MASK_MS) {
      const asked = Date.now();
      readiedToMask = asked;
      fade.readyToMask().then((said) => {
        if (said?.busy && readiedToMask === asked) readiedToMask = asked - READY_TO_MASK_MS + READY_RETRY_MS;
      });
    }
    const says = masking ? MASKED : AGAIN;
    if (againWords.textContent !== says.words) {
      againWords.textContent = says.words;
      againBtn.title = says.title;
      againBtn.classList.toggle('primary', masking);
      againBtn.classList.toggle('ghost', !masking);
    }
    // "Render Masked" for whatever is masked - on a prop's own 3D model too -, else the whole Omni-Texture anew
    // for a chosen prop that has one; that and the button beside it are for this prop alone, so they wait for a
    // press of "Omni-Texture the chosen" (common.forOneShows).
    const idle = !jobFor('omnitexture', id) && canRun();
    const forOne = omniChosen(p) && forOneShows('omnitexture', go.offered());
    againBtn.hidden = !idle || !(masking || (forOne && omniTextured(p)));
    againBtn.disabled = starting || (masking ? mask.working() : !omniFront(p));
    const kind = omniDetailAsked(p);
    const own = OWN[kind];
    // (no texture of its own: nothing to make finer)
    ownBtn.hidden = !idle || masking || !forOne || !own || !meshTextured(p);
    if (own) {
      const ready = detailReady(kind);
      ownWords.textContent = own.words;
      ownBtn.title = ready ? ownTitle(own.does) : `${ownTitle(own.does)} ${DETAIL_COMING}`;
      ownBtn.disabled = starting || !ready;
    }
    againRow.hidden = againBtn.hidden && ownBtn.hidden;
    mask.side.facets.hidden = !masking;
    mask.side.facets.disabled = againBtn.disabled;
    mask.side.words.hidden = !masking || againBtn.hidden;
  }
  maskChanged = syncAgain;
  const foot = h('div', { class: 'sv-foot' }, error, gate, mask.side.words, againRow);
  // Omni-Texture's own "Faster image generation" (faster.js): the repaints are Qwen-Image's pictures too. Apart from
  // the rest.
  const faster = fasterSwitch('omnitexture');
  const fasterBox = h('div', { class: 'ot-faster' }, faster);
  const detail = segmented(DETAILS.map((d) => ({
    value: d.value,
    label: h('span', { class: 'sv-model-text' }, h('span', { class: 'sv-model-name' }, d.name),
      d.note ? h('small', { class: 'sv-model-note' }, d.note) : null),
  })), omniDetailAsked(prop), (v) => {
    setForAll(id, { detail: v });
    sync(cur());            // (the slider under it and the foot's second button follow at once)
  });
  detail.setAttribute('aria-label', 'Detail');
  const bold = h('input', {
    type: 'range', class: 'range', min: 0, max: Math.round(OMNI_BOLDNESS.most * 100), step: 5,
    value: Math.round(OMNI_BOLDNESS.unset * 100), title: BOLD, 'aria-label': 'Boldness',
  });
  const boldValue = h('span', { class: 'ot-fade-value' });
  const showBold = () => {
    boldValue.textContent = `${bold.value} %`;
    bold.style.setProperty('--fill', `${(100 * bold.value) / bold.max}%`);
  };
  bold.addEventListener('input', showBold);
  bold.addEventListener('change', () => setForAll(id, { detail_boldness: bold.value / 100 }));
  bold.addEventListener('pointerup', () => bold.blur());      // (the keys belong to the viewer again)
  const boldRow = h('div', { class: 'ot-fade', hidden: true, title: BOLD },
    h('span', { class: 'ot-fade-label' }, 'Boldness'), bold, boldValue);
  const detailBox = h('div', { class: 'ot-detail' },
    h('div', { class: 'ot-setting' }, h('span', { class: 'ot-fade-label' }, 'Detail'), h('div', { class: 'sv-model' }, detail)),
    boldRow);
  // The settings the next painting takes, under a heading of their own: the artist reads them as those of the model
  // shown otherwise, and is surprised when it does not change. There for every prop, chosen or not: they are the
  // project's.
  const general = h('div', { class: 'ot-general' },
    h('div', { class: 'ot-general-title' }, GENERAL), h('div', { class: 'hint' }, GENERAL_HINT), detailBox, fasterBox);
  /** The choice as the prop has it; a kind the hub cannot make is dimmed and says why. */
  function syncDetail(p) {
    const asked = omniDetailAsked(p);
    detail.set(asked);
    boldRow.hidden = asked !== 'detailed';
    bold.value = Math.round(omniBoldness(p) * 100);
    showBold();
    for (const [i, button] of detail.buttons.entries()) {
      const { value, title } = DETAILS[i];
      const ready = detailReady(value);
      button.disabled = !ready && value !== asked;
      button.title = ready ? title : `${title} ${DETAIL_COMING}`;
    }
  }
  // Top to bottom: the prop and the pictures it will be painted by (its own), what was painted, and - at the
  // panel's bottom, apart - the settings that are the whole project's.
  const given = createExamplesBox(id, { busy: () => starting || go.starting() });
  const sidePanel = h('div', { class: 'sv-side' },
    h('div', { class: 'sv-side-scroll' }, heading, given.el, stats, picturesBox, general), foot);
  const el = h('div', { class: 'sv sv-omnitexture' }, media, sidePanel);

  let shownViews = null;
  let layerOn = false;
  /** The model shows the layer at `url` alone (null: as it was), while the pointer is over a view's picture. */
  const showLayer = (url) => {
    if (!url && !layerOn) return;
    layerOn = !!url;
    pane.viewer?.setLayer(url);
  };
  function renderResult(p) {
    const block = resultOf(p) ? p.omnitexture : {};     // (a result that is not shown has nothing to list)
    const st = block.glb ? block.stats || {} : {};
    const file = (rel) => (rel ? boxFile(p, rel, 'omnitexture') : null);
    const views = omniViews(block).map((v) => ({ ...v, picture: file(v.picture), layer: file(v.layer) }));
    const count = repaints.length;
    repaints = omniRepaints(block).map((r) => ({
      ...r, folder: r.picture.slice(0, r.picture.lastIndexOf('/')), picture: file(r.picture), layer: file(r.layer),
    }));
    if (repaints.length !== count) picked = -1;       // (another repaint, or one fewer: none is clicked)
    const notes = [st.warning, ...(Array.isArray(st.warnings) ? st.warnings : [])];
    const drawn = new Set(views.map((v) => v.sheet || v.folder)).size;      // the pictures Qwen-Image painted
    stats.replaceChildren(statsBlock([
      ['Made in', typeof st.seconds === 'number' ? duration(st.seconds) : null],
      ['Views', views.length ? `${views.length}${drawn < views.length
        ? `, painted in ${plural(drawn, 'picture')}` : ''}` : null],
      ['Seed', st.seed ?? null],
      ['Detail', detailMade(block, st)],
    ], notes));
    const offered = omniTakeOff(p, { canRun: canRun() });
    const viewsOff = omniViewsHidden(block);
    whole.hidden = !offered.whole;
    const key = [offered.views, offered.repaints, viewsOff, omniViewsEye(p),
      ...[...views, ...repaints].map((v) => `${v.picture}>${v.layer}>${!!v.hidden}`)].join('|');
    if (key === shownViews) {
      syncFade();
      return;
    }
    shownViews = key;
    showLayer(null);
    picturesBox.hidden = !views.length && !repaints.length;
    const viewTiles = views.map((v, i) => tile(viewThumb(v, i, views, viewsOff), {
      layer: v.layer,
      inputs: () => showInputs(cur(), v),
      eye: omniViewsEye(p) && {
        hidden: viewsOff, words: viewsOff ? VIEWS_EYE.show : VIEWS_EYE.hide,
        toggle: () => setHidden({ views: true }, !viewsOff, viewTiles),
      },
      take: offered.views && { what: { view: v.folder }, words: 'Take this view off the model' },
    }));
    const repaintTiles = repaints.map((r, i) => tile(repaintThumb(r, i, repaints), {
      layer: r.layer,
      inputs: () => showInputs(cur(), { folder: r.folder, repaint: i + 1 }),
      eye: r.fadable && {
        hidden: r.hidden, words: r.hidden ? REPAINT_EYE.show : REPAINT_EYE.hide,
        toggle: (box) => setHidden({ repaint: r.glb }, !r.hidden, [box]),
      },
      pick: () => { picked = i; },
      take: offered.repaints && { what: { repaint: r.glb }, words: 'Take this repaint off the model' },
    }));
    pictures.replaceChildren(...viewTiles, ...repaintTiles);
    syncFade();
  }

  /**
   * The Detail the result shown was made with, and the time that took; nothing for one as painted - but a switch
   * with it when the same result as painted is the step before (omniDetailPair), to show either.
   */
  function detailMade(block, st) {
    const pair = omniDetailPair(block);
    const made = DETAILS.find((d) => d.value === (pair?.kind || omniDetailMade(block)));
    if (!made) return null;
    const words = typeof st.detail_seconds === 'number' ? `${made.name}, ${duration(st.detail_seconds)} more` : made.name;
    if (!pair) return words;
    const input = h('input', {
      type: 'checkbox', checked: pair.on, disabled: switching || !!jobFor('omnitexture', id) || !canRun(),
      'aria-label': DETAIL_SWITCH,
    });
    input.addEventListener('change', () => showStep(input.checked ? pair.larger : pair.painted));
    return h('label', { class: 'switch ot-detail-switch', title: DETAIL_SWITCH }, input,
      h('span', { class: 'switch-track' }, h('span', { class: 'switch-thumb' })),
      h('span', { class: 'switch-title' }, pair.on ? words : `${made.name}: off`));
  }

  let switching = false;    // the Detail switch's step is on its way
  /** The prop shows another of its steps (the Detail switch). */
  async function showStep(glb) {
    if (switching) return;
    switching = true;
    const project = projectId();
    try {
      await mask.settle();
      const prop = await api('POST', `${propApi(project, id)}/omnitexture/step`, { glb });
      if (projectId() === project) replaceProp(prop);
    } catch (e) {
      toastError(e);
    } finally {
      switching = false;
      renderResult(cur());
    }
  }

  /** A painted view's picture (its tile takes the clicks): pointed at, the model shows the view alone. */
  const viewThumb = (v, i, views, hidden) => h('img', {
    class: `ot-view${v.layer ? ' has-layer' : ''}`, src: v.picture, alt: `The ${v.side} view`,
    title: `The ${v.side} view (${i + 1} of ${views.length}), ${hidden
      ? 'hidden with the other painted views: the model shows its own texture in their place.'
      : 'as it went onto the model.'}${
      v.layer ? ` While the pointer is here, the model shows ${hidden ? 'what this view painted' : 'this view alone'}.` : ''
    } ${INPUTS_KEY}`,
    loading: 'lazy', draggable: 'false',
  });

  /**
   * A repaint's picture (its tile takes the clicks): pointed at, the model shows where it went on. The one clicked
   * last is the edge fade's while it shows.
   */
  const repaintThumb = (made, i, all) => h('img', {
    class: `ot-view ot-repaint${made.layer ? ' has-layer' : ''}`, src: made.picture, alt: `Repaint ${i + 1}`,
    title: `Repaint ${i + 1} of ${all.length}: what you masked and had painted again, as your view saw it${
      made.hidden ? ' - hidden: it is not on the model. Click: show it again.' : '. Click: hide it, to compare.'}${
      made.layer ? ` While the pointer is here, the model shows where it ${made.hidden ? 'lies' : 'went on'}.` : ''
    } ${INPUTS_KEY}`,
    loading: 'lazy', draggable: 'false',
  });

  function sync(p) {
    const chosen = omniChosen(p);
    heading.set(p, !canRun() ? '' : chosen ? 'Chosen for Omni-Texture' : 'Not chosen: keeps its own texture',
      thumbUrl(p, 'omnitexture') || thumbUrl(p, 'mesh')
      || (p.images?.chosen ? thumbUrl(p, 'images') || boxFile(p, p.images.chosen, 'images') : null));
    go.sync();
    syncAgain();
    gate.sync();
    error.sync(p);
    busy.sync(p, wholeJob() ? HELD : '');
    syncMask(p);
    given.el.hidden = !canRun();
    given.update(p);
    detailBox.hidden = !canRun();
    syncDetail(p);
    fasterBox.hidden = !faster.applies();
    general.hidden = detailBox.hidden && fasterBox.hidden;
    faster.sync();
  }

  return {
    key: id, el,
    update(p) {
      renderMedia(p);
      renderResult(p);
      renderLive();
      sync(p);
    },
    flush: () => mask.flush(),
    destroy() {
      clearTimeout(liveGone);
      liveUrl = '';
      given.destroy();
      mask.destroy();
      pane.destroy();
    },
  };
}

// ---- the stage view -------------------------------------------------------------------------------------------

function render() {
  if (!host) return;
  const boxes = boxesOf();
  // Nothing picked and nothing chosen: the viewport asks the artist to choose (the stage's first look).
  const showProp = boxes.length && (ctx.selectedId || boxes.some(omniChosen) || working());
  const prop = showProp ? focusBox(ctx, 'omnitexture', { needsWork: omniChosen, previousId: shownId }).box : null;
  shownId = prop?.id ?? null;
  const key = prop ? prop.id : boxes.length ? 'intro' : 'empty';
  if (view?.key !== key) {
    view?.destroy();
    view = prop ? buildProp(prop) : key === 'intro' ? buildIntro() : buildEmpty();
    host.replaceChildren(view.el);
    fadeIn(view.el);
  }
  view.update(prop);
}

export default {
  id: 'omnitexture',
  title: 'Omni-Texture',
  // The call to action that leads here; it queues nothing.
  enter: {
    label: 'Omni-Texture',
    hover: 'Goes on to Omni-Texture, where you may choose props whose colour texture is painted anew. Nothing starts '
      + 'by itself there: props you do not choose keep their own texture.',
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

  status(prop) {
    return jobState('omnitexture', prop) || omniStatus(prop, {
      canRun: canRun(), meshComing: !!(jobFor('mesh', prop.id) || jobFor('images', prop.id)),
    });
  },

  /**
   * "Skip | Include" on a prop's tile: whether it is chosen for Omni-Texture; none while Omni-Texture can't run here,
   * nor for a tileable texture (it has no 3D model to paint), nor while an Omni-Texture job of the prop waits or
   * runs: it stays as it was chosen until that is over, and the tile's bar says how far it is.
   */
  tileChoice: (prop) => (canChoose(prop) ? {
    options: [{ value: SKIP, label: 'Skip', title: 'Left out: it keeps its 3D model’s own texture' },
      { value: INCLUDE, label: 'Include', title: 'Chosen: “Omni-Texture the chosen” paints it' }],
    value: omniChosen(prop) ? INCLUDE : SKIP,
    chosen: omniChosen(prop),
    title: 'Whether “Omni-Texture the chosen” paints this prop',
  } : null),

  /** A click on one of them chooses the prop or leaves it out (saved like any setting). */
  chooseTile(id, value) {
    const prop = getProp(id);
    if (!prop || !canChoose(prop)) return;
    const chosen = value === INCLUDE;
    queueSettings(id, 'omnitexture', { chosen });
    if (!chosen) return;
    render();           // (the first prop chosen takes the viewport: its view has the button)
    popStageButton(host);     // what the pick is for: the button that paints the chosen props
  },

  /** Qwen-Image 2.1 starts early only while a chosen prop waits for its Omni-Texture (most props never come here). */
  warmWish: () => (canRun() && omniBatch(boxesOf(), liveDeps()).length ? { tool: 'qwen', stage: 'omnitexture' } : null),

  /** The prop the workbench shows. */
  shownId: () => shownId,

  /** Nothing is held back here: the stage is optional. */
  ctaEnabled: () => ({ enabled: true }),

  /** Before the call to action's work: the hand paint still on its way into its files gets there before any job. */
  leave: () => view?.flush?.(),
};
