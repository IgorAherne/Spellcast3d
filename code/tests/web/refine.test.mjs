// The 3D-Refine stage on a fake page, with a stand-in viewer (standin_viewer3d.mjs): the props the artist ticks, the
// corner's "3D-Refine the chosen" and the 3D job it asks for, "Original | Refined" over the viewport, the brushes on
// the prop's model alone, and "Back to the original", after which the viewport loads the model's file anew.
//   node --test code/tests/web/refine.test.mjs
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { test } from 'node:test';

// ---- a page, as far as these modules use one: elements with a parent, attributes, children, classes, text ----

class FakeNode {}
class FakeEl extends FakeNode {
  constructor(tag) {
    super();
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attrs = {};
    this.className = '';
    this.style = { setProperty(k, v) { this[k] = v; } };
    this.dataset = {};
    this.listeners = {};
    this.hidden = false;
    this.disabled = false;
    this.parentNode = null;
    this.offsetWidth = this.offsetHeight = 0;
  }

  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  removeEventListener(type, fn) { this.listeners[type] = (this.listeners[type] || []).filter((f) => f !== fn); }
  fire(type, event = {}) { for (const fn of this.listeners[type] || []) fn({ preventDefault() {}, stopPropagation() {}, target: this, ...event }); }
  click() { this.fire('click'); }
  showModal() { this.open = true; }   // (a <dialog>, as far as the page's windows use one)
  close() { this.open = false; this.fire('close'); }
  remove() {
    const siblings = this.parentNode?.children;
    if (siblings) siblings.splice(siblings.indexOf(this), 1);
    this.parentNode = null;
  }

  adopt(node) {
    if (node instanceof FakeEl) {
      node.remove();
      node.parentNode = this;
    }
    return node;
  }

  append(...nodes) { for (const n of nodes) this.children.push(this.adopt(n)); }
  prepend(...nodes) { this.children.unshift(...nodes.map((n) => this.adopt(n))); }
  replaceChildren(...nodes) {
    for (const c of [...this.children]) if (c instanceof FakeEl) c.remove();
    this.children = [];
    this.append(...nodes);
  }

  replaceWith(node) {
    const parent = this.parentNode;
    if (!parent) return;
    parent.children.splice(parent.children.indexOf(this), 1, parent.adopt(node));
    this.parentNode = null;
  }

  get firstChild() { return this.children[0] ?? null; }
  get isConnected() { return true; }
  get textContent() { return this.children.map((c) => (typeof c === 'string' ? c : c.textContent)).join(''); }
  set textContent(v) { this.replaceChildren(String(v)); }
  get title() { return this.attrs.title ?? ''; }
  set title(v) { this.attrs.title = String(v); }
  get classList() {
    const el = this;
    const list = () => el.className.split(/\s+/).filter(Boolean);
    return {
      contains: (c) => list().includes(c),
      add: (c) => { if (!list().includes(c)) el.className = [...list(), c].join(' '); },
      remove: (c) => { el.className = list().filter((x) => x !== c).join(' '); },
      toggle: (c, on = !list().includes(c)) => {
        el.className = on ? [...new Set([...list(), c])].join(' ') : list().filter((x) => x !== c).join(' ');
        return on;
      },
    };
  }

  animate() { return { finished: Promise.resolve(), playState: 'finished', cancel() {}, finish() {} }; }
  getBoundingClientRect() { return { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 }; }
  focus() {}
  blur() {}
  matches() { return false; }
  // (a canvas, as far as the mask's picture is made on one)
  getContext() { return { createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData() {} }; }
  toBlob(done) { done({ arrayBuffer: async () => new ArrayBuffer(8) }); }

  /** Every element in it (itself first) that `pick` accepts. */
  all(pick) {
    const out = pick(this) ? [this] : [];
    for (const c of this.children) if (c instanceof FakeEl) out.push(...c.all(pick));
    return out;
  }

  byClass(name) { return this.all((e) => e.classList.contains(name)); }
  querySelectorAll(sel) {
    const classes = sel.trim().split(/\s+/).at(-1).split('.').filter(Boolean);
    return this.all((e) => e !== this && classes.every((c) => e.classList.contains(c)));
  }

  querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null; }
}
class FakeTemplate extends FakeEl {
  set innerHTML(html) { this.html = html; }
  get content() { return { firstChild: new FakeEl('svg') }; }
}
const pageKeys = [];
globalThis.Node = FakeNode;
globalThis.addEventListener ??= () => {};
globalThis.document = {
  addEventListener: (type, fn) => { if (type === 'keydown') pageKeys.push(fn); },
  removeEventListener: (type, fn) => { if (pageKeys.includes(fn)) pageKeys.splice(pageKeys.indexOf(fn), 1); },
  hidden: false, activeElement: null, documentElement: { dataset: {} }, body: new FakeEl('body'),
  querySelector: () => null,
  getElementById: () => new FakeEl('div'),
  createElement: (tag) => (tag === 'template' ? new FakeTemplate(tag) : new FakeEl(tag)),
  createElementNS: (ns, tag) => new FakeEl(tag),
};
// The page's polls and toasts wait a second or more: here they never come.
const realTimeout = globalThis.setTimeout;
globalThis.setTimeout = (fn, ms, ...rest) => (ms >= 1000 ? 0 : realTimeout(fn, ms, ...rest));

/** A key pressed on the page, as far as its listeners let it go. */
function keyDown(key, mods = {}) {
  let stopped = false;
  const e = { type: 'keydown', key, ...mods, preventDefault() {}, stopImmediatePropagation() { stopped = true; } };
  for (const fn of [...pageKeys]) {
    if (stopped) break;
    fn(e);
  }
}

// viewer3d.js is the stand-in viewer here.
const VIEWER = new URL('./standin_viewer3d.mjs', import.meta.url).href;
registerHooks({
  resolve: (specifier, context, next) => {
    const found = next(specifier, context);
    return found.url.endsWith('/static/js/viewer3d.js') ? { url: VIEWER, shortCircuit: true } : found;
  },
});
const { viewer } = await import(VIEWER);
const load = (path) => import(new URL(`../../spellcast/static/js/${path}`, import.meta.url));
const { store } = await load('store.js');
const { completeStages, flushSettings } = await load('actions.js');
const { default: REFINE, cannotRefine, refineBatch } = await load('stages/refine.js');
const { frontOnly, meshSource, refinedBy } = await load('stages/rules.js');
const { hubJob } = await import('./hub_job.mjs');

const ORIGINAL = 'mesh/unrefined.glb';
const NAMES = ['Barrel', 'Lantern', 'Chest', 'Anvil', 'Well'];
/** The prop p_<n>: with its 3D model unless `made` is false, refined in `refined` passes at 1536, ticked when `chosen`. */
const prop = (n, { made = true, refined = 0, chosen = false, mesh = {}, images = {} } = {}) => ({
  id: `p_${n}`, name: NAMES[n - 1],
  images: { chosen: 'images/0001.png', candidates: ['images/0001.png'], views: [], ...images },
  mesh: {
    settings: { refine_chosen: chosen }, glb: made ? 'mesh/mesh.glb' : null,
    ...(made ? { source: 'images/0001.png', stats: { seconds: 190, seed: 7 } } : {}),
    ...(refined ? { refined: { passes: Array(refined).fill(1536) }, unrefined: ORIGINAL } : {}), ...mesh,
  },
  omnitexture: { settings: {} }, retopo: { obj: null, settings: {} },
});

const hub = { calls: [], bodies: [], examples: [] };     // examples: what the hub says the panel's slots show
const answer = (body) => ({ status: 200, text: async () => JSON.stringify(body) });
globalThis.fetch = async (path, init = {}) => {
  const method = init.method || 'GET';
  const body = typeof init.body === 'string' ? JSON.parse(init.body) : null;
  hub.calls.push(`${method} ${path}`);
  if (method !== 'GET') hub.bodies.push(body);
  if (path === '/api/jobs' && method === 'POST') {
    return answer(hubJob({ id: 'j_1', stage: 'mesh', tool: 'pixal3d', status: 'queued', prop_ids: body.prop_ids, progress: {} }));
  }
  if (method === 'GET' && path.endsWith('/omnitexture/examples')) return answer({ examples: hub.examples });
  if (method === 'PATCH' && path === '/api/projects/Props') {         // the project's 3D-Refine settings
    return answer({ ...store.project, refine: { ...store.project.refine, ...body.refine } });
  }
  if (method === 'POST' && path.startsWith('/api/direct3d/')) {
    const key = path.includes('/bold/') ? 'direct3d_bold' : 'direct3d';
    return answer({ ...store.status[key], downloading: true, done_bytes: 0 });
  }
  if (path.includes('/mesh/refinement')) {    // the hub's answer: the prop with that kept model as its own
    if (hub.refuses) return { status: 409, text: async () => JSON.stringify({ detail: hub.refuses }) };
    const use = Number(new URL(path, 'http://hub').searchParams.get('use'));
    const { mesh } = store.project.props[0];
    const kept = mesh.refined.passes.map((_, i) => (i + 1 === use ? null : { glb: `mesh/refined-${i + 1}.glb` }));
    return answer({ ...store.project.props[0], mesh: { ...mesh, unrefined: use ? ORIGINAL : null,
      stats: { seconds: 60 * (use + 1), seed: 7 }, refined: { ...mesh.refined, kept, current: use } } });
  }
  return answer(path.startsWith('/api/jobs') ? [] : {});
};
const changes = () => hub.calls.filter((c) => !c.startsWith('GET'));
const settle = async () => { for (let i = 0; i < 8; i++) await new Promise((resolve) => realTimeout(resolve, 0)); };
const dialog = () => document.body.children.find((d) => d.open);
const press = (label) => dialog().querySelectorAll('.modal-actions .btn').find((b) => b.textContent === label).click();

let opened = 0;
/** The stage on `props`, the first one on the workbench with its model in the viewer; `examples`: the slots' pictures. */
async function mount(props, hi3d = { available: true, code: true }, examples = []) {
  REFINE.unmount();
  store.connected = true;
  store.jobs = [];
  store.jobErrors = {};
  store.status = {
    tools: { pixal3d: { state: 'stopped', message: '', installed: true, supported: true, uses_gpu: true } },
    stage_tools: { mesh: ['pixal3d'] }, install: { running: false, components: {} }, hi3d,
  };
  // (Hi3D refines in most tests here; a new project's own refiner, Direct3D-V3, has tests of its own below. "3D-Refine
  // the chosen" did its work since it was opened: the panel's "Refine this model" shows - a test of before says so.)
  store.project = { id: 'Props', name: 'Props', props, ui: {}, refine: { refiner: 'hi3d' } };
  store.completed = { refine: true };
  store.bust = {};
  store.openStamp = ++opened;          // a model of its own for each test
  hub.calls = [];
  hub.bodies = [];
  hub.examples = examples;
  hub.refuses = null;
  const host = new FakeEl('div');
  const ctx = { selectedId: 'p_1', stageId: 'refine', project: store.project, select() {}, goto() {}, moving: false };
  REFINE.mount(host, ctx);
  await settle();
  const update = async () => {
    REFINE.update(ctx);
    await settle();
  };
  // "Original | Refined 1 | …", over the viewport (0) and in the panel's foot (1): built anew when the models or
  // the prop's own one change, so asked for each time. ✓: the prop's own model (the green tick, on the button that is on).
  const buttons = (at = 0) => host.byClass('rf-sides')[at].byClass('seg-btn');
  const button = (label, at = 0) => buttons(at).find((b) => b.children[0] === label);
  const says = (at) => buttons(at).map((b) => {
    const used = b.byClass('rf-used').length === 1;
    assert.equal(b.classList.contains('on'), used, 'the tick is on the button that is on, and on no other');
    return `${b.children[0]}${used ? '✓' : ''}${b.disabled ? ' (off)' : ''}`;
  });
  return {
    host, ctx, update, button,
    pick: (label, at = 0) => button(label, at).click(),
    switchSays: () => says(0),
    footSays: () => (host.byClass('rf-sides')[1].hidden ? null : says(1)),
    go: host.byClass('ms-go')[0],
    brushes: () => !host.byClass('pt-layer')[0].hidden,
    side: (words) => host.byClass('sv-foot')[0].all((e) => e.tagName === 'BUTTON' && e.textContent.includes(words))[0],
    chip: () => host.byClass('sv-badges')[0]?.textContent ?? '',
  };
}

test('which models can be refined, what a tile says, and its Skip | 1024 | 1536 in place of a box beside it', async () => {
  const imported = prop(4, { mesh: { imported: { materials: [] } } });
  imported.omnitexture.settings.examples = { front: 'omnitexture/given/front-0a1b2c.png' };
  const texture = prop(5, { images: { settings: { tileable: true } } });
  const props = [prop(1), prop(2, { refined: 2, chosen: true }), prop(3, { made: false, chosen: true }), imported, texture];
  await mount(props);
  assert.deepEqual(props.map(cannotRefine), ['', '', 'No 3D model yet: it is made in 3D first', '',
    'A tileable texture: it has no 3D model'], 'the artist\'s own model too, with a Front picture given');
  const bare = prop(4, { mesh: { imported: { materials: [] } } });
  assert.equal(cannotRefine(bare), 'Your own model needs a Front picture to be refined by');
  assert.equal(REFINE.status(bare).state, 'unreachable');
  // A model of another picture than the prop has now is made again first: no refinement.
  const older = prop(1, { chosen: true, images: { chosen: 'images/0002.png', candidates: ['images/0001.png', 'images/0002.png'] } });
  assert.equal(cannotRefine(older), 'Made from an older picture: make it again in 3D first');
  assert.deepEqual(refineBatch([older]), []);
  assert.deepEqual(props.slice(0, 4).map((p) => REFINE.status(p)), [
    { state: 'idle', message: 'Not chosen: stays as it was made' }, { state: 'done', message: 'Refined 2, at 1536' },
    { state: 'unreachable', message: 'No 3D model yet: it is made in 3D first' },
    { state: 'idle', message: 'Not chosen: stays as it was made' }]);
  // No box beside the tiles: the choice is on every tile with a 3D model, always.
  assert.equal(REFINE.tileCheck, undefined);
  const value = (p) => REFINE.tileChoice(p)?.value ?? null;
  assert.deepEqual(props.map(value), ['skip', '1536', null, 'skip', null]);
  assert.deepEqual(props.map((p) => REFINE.tileChoice(p)?.chosen ?? null), [false, true, null, false, null], 'a chosen one is outlined');
  assert.deepEqual(REFINE.tileChoice(props[0]).options.map((o) => o.label), ['Skip', '1536'], 'made at 1536: no 1024');
  assert.equal(REFINE.tileChoice({ ...props[0], draft: true }), null);
  // A pick chooses the prop at that grid, saved as settings of its 3D stage (never the job's parameter "refine"); Skip
  // leaves it out again.
  REFINE.chooseTile('p_1', '1536');
  assert.equal(value(store.project.props[0]), '1536');
  assert.deepEqual(REFINE.status(store.project.props[0]), { state: 'idle', message: 'Chosen: waits for “3D-Refine the chosen more”' },
    'the button\'s words now: a refined prop is among the chosen');
  // The texts on a tile name the button as it reads once that prop is chosen: "... more" for one refined before.
  assert.deepEqual([REFINE.tileChoice(props[1]).title, REFINE.tileChoice(props[1]).options.map((o) => o.title)], [
    'Whether “3D-Refine the chosen more” refines this 3D model, and at which grid',
    ['Left out: “3D-Refine the chosen more” does not refine it.',
      'Refined at the 1536 grid by “3D-Refine the chosen more”: finer, two to four times as long as at 1024.']]);
  await flushSettings();
  assert.deepEqual([changes(), hub.bodies], [['PATCH /api/projects/Props/props/p_1'],
    [{ mesh: { settings: { refine_chosen: true, refine_passes: [1536] } } }]]);
  REFINE.chooseTile('p_1', 'skip');
  assert.equal(value(store.project.props[0]), 'skip');
  REFINE.chooseTile('p_4', '1024');
  assert.deepEqual(store.project.props[3].mesh.settings, { refine_chosen: true, refine_passes: [1024] },
    'the artist\'s own model at either grid');
  assert.deepEqual([REFINE.enter.label, typeof REFINE.enter.run], ['3D-Refine', 'undefined'], 'the way in queues nothing');
});

test('"3D-Refine the chosen" asks the 3D stage for a job of the chosen props as they are now: a refined one is refined once more, and the button then says "... the chosen more"', async () => {
  const props = [prop(1), prop(2, { chosen: true }), prop(3, { refined: 1, chosen: true }), prop(4, { made: false, chosen: true })];
  const v = await mount(props);
  assert.deepEqual(refineBatch(props).map((p) => p.id), ['p_2', 'p_3'], 'the chosen models, refined or not');
  assert.deepEqual([v.go.textContent, v.go.disabled], ['3D-Refine the chosen more2', false], 'one of them was refined before');
  REFINE.chooseTile('p_1', '1536');
  await settle();
  assert.equal(v.go.textContent, '3D-Refine the chosen more3');
  REFINE.chooseTile('p_3', 'skip');
  await settle();
  assert.equal(v.go.textContent, '3D-Refine the chosen2', 'none of the chosen was refined before');
  assert.deepEqual([REFINE.status(store.project.props[0]).message, v.chip()],
    ['Chosen: waits for “3D-Refine the chosen”', 'Chosen: waits for “3D-Refine the chosen”']);
  assert.deepEqual([REFINE.tileChoice(props[0]).title, REFINE.tileChoice(props[0]).options.map((o) => o.title)], [
    'Whether “3D-Refine the chosen” refines this 3D model, and at which grid',
    ['Left out: “3D-Refine the chosen” does not refine it.',
      'Refined at the 1536 grid by “3D-Refine the chosen”: finer, two to four times as long as at 1024.']]);
  assert.equal(REFINE.tileChoice(store.project.props[2]).title, 'Whether “3D-Refine the chosen more” refines this 3D model, and at which grid',
    'on the tile of a refined prop: the button as it reads once that prop is chosen');
  REFINE.chooseTile('p_3', '1536');
  await settle();
  v.go.click();
  await settle();
  assert.equal(dialog(), undefined, 'nothing asked first');
  assert.deepEqual(hub.bodies.at(-1), { stage: 'mesh', project: 'Props', prop_ids: ['p_1', 'p_2', 'p_3'], params: { refine: true, refiner: 'hi3d' } },
    'each prop at its own grid: the job names none');
  // Their models are being made: the buttons wait, nothing leads on, and they are not asked for again.
  store.jobs = [hubJob({ id: 'j_1', stage: 'mesh', tool: 'pixal3d', status: 'running', prop_ids: ['p_1', 'p_2', 'p_3'], progress: { done: 0, total: 3, fraction: 0.1 } })];
  await v.update();
  assert.deepEqual(refineBatch(store.project.props).map((p) => p.id), []);
  assert.deepEqual(v.host.byClass('ms-go').map((b) => [b.textContent, b.disabled]), [['Refining…', true]]);
  assert.equal(v.side('Refining…').disabled, true);
  assert.equal(v.side('Reset to the original mesh'), undefined, 'that button is gone: the switch picks the original');
  assert.deepEqual(REFINE.ctaEnabled(), { enabled: false, blocked: true, hint: 'The 3D models are being made. Wait until they are done.' });
  assert.equal(viewer.shown.length > 0 && v.host.byClass('sv-viewer-msg')[0].hidden, false, 'no model shows while models are made');
  store.jobs = [];
  assert.deepEqual(REFINE.ctaEnabled(), { enabled: true });
  // While a refined model is refined once more, no other of its kept models can be picked.
  const again = await mount([prop(1, { refined: 1, chosen: true }), prop(2)]);
  assert.deepEqual([again.switchSays(), again.footSays()], [['Original', 'Refined 1✓'], ['Original', 'Refined 1✓']]);
  store.jobs = [hubJob({ id: 'j_1', stage: 'mesh', tool: 'pixal3d', status: 'running', prop_ids: ['p_1'], progress: { done: 0, total: 1, fraction: 0.1 } })];
  await again.update();
  assert.deepEqual([again.footSays(), again.side('Refining…').disabled], [['Original (off)', 'Refined 1✓'], true]);
  store.jobs = [];
  // "Textures now: NO", beside it: the same props' shapes alone (the job's own choice, as in 3D), the panel's button too;
  // the project keeps the choice for this stage alone.
  const plainly = await mount([prop(1, { chosen: true })]);
  const [textures] = plainly.host.byClass('ms-textures');
  assert.equal(textures.textContent, 'Textures now:YESNO');
  store.project.ui.textures = { mesh: false };
  textures.byClass('seg-btn')[1].click();
  assert.deepEqual(store.project.ui.textures, { mesh: false, refine: false }, 'the 3D stage keeps its own');
  plainly.go.click();
  await settle();
  assert.deepEqual(hub.bodies.at(-1), { stage: 'mesh', project: 'Props', prop_ids: ['p_1'], params: { refine: true, refiner: 'hi3d', textured: false } });
  store.jobs = [];
  plainly.side('Refine this model').click();
  await settle();
  assert.deepEqual(hub.bodies.at(-1), { stage: 'mesh', project: 'Props', prop_ids: ['p_1'], params: { refine: true, refiner: 'hi3d', textured: false } });
  await new Promise((resolve) => realTimeout(resolve, 450));          // (the project's saved, after its pause)
  assert.deepEqual(hub.bodies.at(-1), { ui: { textures: { mesh: false, refine: false } } });
  // Nothing chosen: the button says what to do.
  const none = await mount([prop(1), prop(2)]);
  assert.deepEqual([none.go.textContent, none.go.disabled, none.go.title],
    ['3D-Refine the chosen', true, 'Pick 1024 or 1536 on a prop’s tile on the left to choose it, then press “3D-Refine the chosen”.']);
  assert.equal(none.host.byClass('seg-btn').find((b) => b.textContent === 'YES').classList.contains('on'), true,
    'another project: textures YES');
});

test('the panel\'s "Refine this model" waits until "3D-Refine the chosen" did its work since the project was opened, in a project with refined models too, and while that button waits for a pick on the tiles; stopped, it goes on waiting; no file keeps it', async () => {
  // A project whose models were refined on an earlier day, one of them chosen: that does not count.
  const v = await mount([prop(1, { refined: 1, chosen: true }), prop(2)]);
  store.completed = {};
  await v.update();
  assert.deepEqual([v.go.textContent, v.go.disabled, v.side('Refine it once more').hidden],
    ['3D-Refine the chosen more1', false, true], 'not before the button for the chosen props');
  const job = (status, done = 0) => hubJob({ id: 'j_1', stage: 'mesh', status, prop_ids: ['p_1'], progress: { done } });
  for (const [status, waits] of [['cancelled', true], ['done', false]]) {
    v.go.click();
    await settle();
    store.jobs = [job('running')];
    await v.update();
    assert.deepEqual([v.go.textContent, v.side('Refining…').hidden], ['Refining…', true]);
    store.jobs = [job(status, waits ? 0 : 1)];
    completeStages();
    await v.update();
    assert.equal(v.side('Refine it once more').hidden, waits, status);
  }
  await new Promise((resolve) => realTimeout(resolve, 450));          // (longer than the pause before a project's ui is saved)
  assert.equal(JSON.stringify([hub.bodies, store.project.ui]).includes('completed'), false, 'no file keeps it');
  // Opened anew, nothing chosen: the button waits for a pick on the tiles, and the panel's button for it.
  const none = await mount([prop(1, { refined: 1 }), prop(2)]);
  store.completed = {};
  await none.update();
  assert.deepEqual([none.go.disabled, none.side('Refine it once more').hidden], [true, true]);
  // ... also while the one chosen prop cannot be refined (its model is of an older picture) and another could be picked.
  const older = prop(2, { chosen: true, images: { chosen: 'images/0002.png', candidates: ['images/0001.png', 'images/0002.png'] } });
  const held = await mount([prop(1), older]);
  store.completed = {};
  await held.update();
  assert.deepEqual([held.go.disabled, held.side('Refine this model').hidden], [true, true]);
  // Where no model can be refined at all, nothing could be picked, and the panel's button waits too.
  const stuck = await mount([{ ...older, id: 'p_1' }]);
  store.completed = {};
  await stuck.update();
  assert.deepEqual([stuck.go.disabled, stuck.side('Refine this model').hidden], [true, true]);
});

test('"3D-Refine the chosen" pops - on arriving, as the tiles\' ring fades, also while nothing is chosen yet, and on a pick that chooses a prop - and never rings', async () => {
  const { popAfterCues } = await load('stages/common.js');
  const v = await mount([prop(1), prop(2)]);
  const played = [];
  const { animate } = FakeEl.prototype;
  FakeEl.prototype.animate = function (frames, timing) {
    played.push([this === v.go, frames.map((f) => f.transform || f.boxShadow).join(' ')]);
    return animate.call(this, frames, timing);
  };
  try {
    assert.equal(v.go.disabled, true, 'nothing chosen: it cannot act yet');
    popAfterCues([900], v.host);
    await new Promise((resolve) => realTimeout(resolve, 800));
    assert.deepEqual(played, [[true, 'none scale(1.18) none']], 'it pops all the same: "then press here"');
    played.length = 0;
    REFINE.chooseTile('p_1', '1536');
    await settle();
    assert.deepEqual([played, v.go.disabled], [[[true, 'none scale(1.18) none']], false], 'a pick pops it, now it can act');
    REFINE.chooseTile('p_1', 'skip');
    await settle();
    assert.equal(played.length, 1, 'Skip pops nothing');
  } finally {
    FakeEl.prototype.animate = animate;
    await flushSettings();             // (the picks go to the hub here, not into a later test)
  }
});

test('the pointer on "3D-Refine the chosen" while it waits for a pick on the tiles rings their choices, once each time it comes; not while it waits for anything else, nor once it can act', async () => {
  const { on } = await load('store.js');
  const asked = [];
  const off = on('beckon-tiles', () => asked.push('ring'));
  try {
    const v = await mount([prop(1), prop(2)]);
    const hover = () => {
      v.go.fire('pointerenter');
      v.go.fire('pointermove');
      v.go.fire('pointermove');
    };
    hover();
    assert.deepEqual(asked, ['ring'], 'nothing chosen: the tiles\' "Skip | 1024 | 1536" ring, once for one hover');
    v.go.fire('pointerleave');
    hover();
    assert.equal(asked.length, 2, 'it came again: again');
    // A refinement being made, the tool not here, or a pick made: no ring.
    store.jobs = [hubJob({ id: 'j_1', stage: 'mesh', tool: 'pixal3d', status: 'running', prop_ids: ['p_2'],
      progress: { done: 0, total: 1, fraction: 0.1 } })];
    await v.update();
    hover();
    store.jobs = [];
    store.status.tools.pixal3d = { ...store.status.tools.pixal3d, installed: false, state: 'not_installed' };
    await v.update();
    hover();
    store.status.tools.pixal3d = { ...store.status.tools.pixal3d, installed: true, state: 'stopped' };
    REFINE.chooseTile('p_1', '1536');
    await v.update();
    assert.equal(v.go.disabled, false);
    hover();
    assert.equal(asked.length, 2, 'only for the pick it waits for');
  } finally {
    off();
    await flushSettings();             // (the pick goes to the hub here, not into a later test)
  }
});

test('Hi3D’s AI models still on their way: the panel follows the download, and a refinement waits for it', async () => {
  const downloading = { available: false, code: true, downloading: true, done_bytes: 5_682_456_630, total_bytes: 11_364_913_260 };
  const v = await mount([prop(1, { chosen: true })], downloading);
  const [note] = v.host.byClass('sv-mv-note');
  assert.equal(note.hidden, false);
  assert.match(note.textContent, /Downloading Hi3D’s AI models \(11\.4 GB\)… 50%/);
  assert.ok(v.host.byClass('hi3d')[0].textContent === 'Powered by Hi3D 1.0', 'the credit Hi3D’s licence asks for');
  v.go.click();
  await settle();
  assert.match(dialog().textContent, /Hi3D is still downloading/);
  press('OK');
  await settle();
  assert.deepEqual(changes(), [], 'no job is asked for');
  store.status.hi3d = { available: true, code: true };
  await v.update();
  assert.equal(note.hidden, true);
});

test('"Original | Refined 1 | Refined 2 | …", over the viewport and in the panel’s foot: the one with the green tick is the prop’s model, and a click makes another kept one that', async () => {
  const kept = (...files) => files.map((n) => (n ? { glb: `mesh/refined-${n}.glb` } : null));
  const thrice = (current, files = [1, 2, 3]) => prop(1, { mesh: { unrefined: current ? ORIGINAL : null,
    refined: { passes: [1536, 1536, 1536], sides: ['front', 'back', 'front'], kept: kept(...files.map((n) => (n === current ? 0 : n))), current } } });
  const v = await mount([thrice(3)]);
  assert.deepEqual([v.switchSays(), v.footSays()], [['Original', 'Refined 1', 'Refined 2', 'Refined 3✓'],
    ['Original', 'Refined 1', 'Refined 2', 'Refined 3✓']]);
  assert.ok(viewer.shown.at(-1).includes('mesh/mesh.glb'), 'the prop’s own model, whichever it is');
  assert.equal(v.brushes(), true);
  assert.equal(v.button('Refined 3').title, 'The prop’s 3D model: the one the next stages work with.');
  assert.match(v.button('Refined 1').title, /^Use the model refinement 1 made\./);
  assert.match(v.button('Original').title, /^Use the model as it was made/);
  assert.equal(REFINE.status(store.project.props[0]).message, 'Refined 3, at 1536');
  // A click: the hub is asked to make that model the prop's, and the viewport loads the file anew (it holds another model).
  let shown = viewer.shown.at(-1);
  for (const [label, at, use] of [['Refined 1', 0, 1], ['Original', 1, 0], ['Refined 2', 1, 2], ['Refined 3', 0, 3]]) {
    v.pick(label, at);
    assert.equal(v.button(label).classList.contains('on'), false, 'the tick moves once the hub has answered');
    await settle();
    assert.equal(changes().at(-1), `POST /api/projects/Props/props/p_1/mesh/refinement?glb=mesh%2Fmesh.glb&use=${use}`);
    assert.equal(v.button(label).byClass('rf-used').length, 1, `${label} is the prop's own now`);
    assert.deepEqual(v.switchSays(), v.footSays(), 'both switches say the same');
    const now = viewer.shown.at(-1);
    assert.ok(now.includes('mesh/mesh.glb') && now !== shown, `${label}: the same file name, another model, loaded anew`);
    shown = now;
    assert.equal(v.brushes(), true, 'the brushes work on the prop’s model, whichever it is');
  }
  assert.equal(changes().length, 4);
  v.pick('Refined 3');                    // (the prop's own already)
  await settle();
  assert.equal(changes().length, 4, 'nothing is asked for the model that is the prop’s already');
  // What the panel says is the model's that is the prop's own: its pass, its side, what it did with the side its picture
  // did not show (a pass from before the choice redrew it), its minutes.
  v.pick('Refined 2');
  await settle();
  const panel = () => v.host.byClass('sv-side-scroll')[0].textContent;
  assert.match(panel(), /Refined at1536Read byBackUnseen sideRedrawnMade in3 min/);
  assert.equal(REFINE.status(store.project.props[0]).message, 'Refined 2, at 1536');
  v.pick('Original');
  await settle();
  assert.equal(/Read by/.test(panel()), false, 'the original was read by no picture');
  assert.equal(REFINE.status(store.project.props[0]).message, 'The original, as it was made');
  assert.equal(v.side('Refine it once more').disabled, false, 'it can be refined from there');
  // A pick the hub refuses: said, and the tick stays where it was.
  hub.refuses = 'This prop is being worked on, so its 3D model cannot change now. Wait until that is done.';
  v.pick('Refined 1');
  await settle();
  assert.deepEqual(v.switchSays(), ['Original✓', 'Refined 1', 'Refined 2', 'Refined 3']);
  hub.refuses = null;
  // A pass whose model is not kept has no button; the others keep their numbers.
  assert.deepEqual((await mount([thrice(3, [0, 2, 3])])).switchSays(), ['Original', 'Refined 2', 'Refined 3✓']);
  assert.deepEqual((await mount([prop(1, { refined: 2 })])).switchSays(), ['Original', 'Refined 2✓'], 'refined before they were kept');
  // A model not refined yet is the original: the tick is its, "Refined 1" cannot be picked, the foot has no switch.
  const plain = await mount([prop(1)]);
  assert.deepEqual([plain.switchSays(), plain.footSays()], [['Original✓', 'Refined 1 (off)'], null]);
  assert.ok(viewer.shown.at(-1).includes('mesh/mesh.glb'));
  assert.equal(plain.brushes(), true);
  assert.equal(plain.chip(), 'Not chosen: stays as it was made');
  assert.equal(plain.side('Refine this model').disabled, false);
  plain.pick('Original');
  await settle();
  assert.deepEqual(changes(), [], 'a click on it asks nothing');
  // A refinement finished: its model is the prop's own, a button more.
  store.project.props[0] = prop(1, { refined: 1 });
  store.bust['mesh:p_1'] = 12345;         // (a finished job's: the file is another one)
  await plain.update();
  assert.ok(viewer.shown.at(-1).includes('mesh/mesh.glb'));
  assert.deepEqual([plain.switchSays(), plain.footSays()], [['Original', 'Refined 1✓'], ['Original', 'Refined 1✓']]);
  // Smooth or Sharpen taken up: the model shows its bare shape (the map view None).
  viewer.setView('all');
  plain.host.byClass('pt-tool').find((b) => b.getAttribute('aria-label') === 'Smooth').click();
  await settle();
  assert.equal(viewer.view, 'none');
  // A model made here without its texture gets one when it is refined with "Textures now: YES": nothing says otherwise.
  const bare = await mount([prop(1, { mesh: { textured: false } })]);
  assert.equal(bare.host.byClass('hint').some((e) => !e.hidden && /no texture/.test(e.textContent)), false);
  // A model that cannot be refined: nothing to pick from, no switch, the reason said once, under its name.
  const none = await mount([prop(1, { images: { chosen: 'images/0002.png', candidates: ['images/0001.png', 'images/0002.png'] } })]);
  assert.deepEqual(none.host.byClass('rf-sides').map((e) => e.hidden), [true, true]);
  assert.equal(none.side('Refine this model').disabled, true);
  const reason = 'Made from an older picture: make it again in 3D first';
  assert.equal(none.host.all((e) => !e.hidden && e.children.length === 1 && typeof e.children[0] === 'string'
    && e.textContent.startsWith(reason)).length, 1);
});

test('a refinement done: the model it made comes up under Orbit, whatever brush was up when it was asked for; from prop to prop the brush stays', async () => {
  const { emit } = await load('store.js');
  const v = await mount([prop(1, { chosen: true }), prop(2)]);
  const tool = (name) => v.host.byClass('pt-tool').find((b) => b.getAttribute('aria-label') === name);
  const up = () => ['Orbit', 'Light', 'Smooth', 'Sharpen'].filter((name) => tool(name).getAttribute('aria-pressed') === 'true');
  const show = async (selectedId) => {
    REFINE.update({ ...v.ctx, selectedId });
    await settle();
  };
  tool('Orbit').click();                     // (the brush is the page's: one may still be up from a test before)
  tool('Sharpen').click();
  await settle();
  assert.deepEqual(up(), ['Sharpen']);
  await show('p_2');
  assert.deepEqual([v.brushes(), up()], [true, ['Sharpen']], 'another prop: the brush taken up stays up');
  await show('p_1');
  // The refinement is asked for and runs: no model shows, no brush.
  store.jobs = [hubJob({ id: 'j_1', stage: 'mesh', tool: 'pixal3d', status: 'running', prop_ids: ['p_1'], progress: { done: 0, total: 1, fraction: 0.1 } })];
  emit('jobs');
  await show('p_1');
  assert.equal(v.brushes(), false);
  // Done: the refined model is on screen, and the tool is Orbit.
  store.jobs = [];
  store.project.props[0] = prop(1, { refined: 1 });
  store.bust['mesh:p_1'] = 4711;            // (a finished job's: the file is another one)
  emit('jobs');
  await show('p_1');
  assert.deepEqual([v.brushes(), up()], [true, ['Orbit']]);
  // A job of another stage puts nothing down.
  tool('Smooth').click();
  await settle();
  store.jobs = [hubJob({ id: 'j_2', stage: 'retopo', tool: 'triflow', status: 'running', prop_ids: ['p_2'], progress: {} })];
  emit('jobs');
  await show('p_1');
  assert.deepEqual(up(), ['Smooth']);
  store.jobs = [];
  tool('Orbit').click();
});

test('the artist’s own model is refined by the Front picture given in the panel: either grid, 1536 at first, its shape alone without a map of its own', async () => {
  const own = (maps = [], front = 'omnitexture/given/front-0a1b2c.png') => {
    const p = prop(1, { chosen: true, mesh: { source: 'mesh/import_001/dragon.obj', stats: { seconds: 0.5 },
      settings: { refine_chosen: true }, imported: { materials: [{ name: 'default', maps }] } } });
    if (front) p.omnitexture.settings.examples = { front };
    return p;
  };
  // without a Front picture: the panel's slot asks for one, and nothing can be refined yet
  const none = await mount([own([], null)]);
  const [slot] = none.host.byClass('ot-given');
  assert.deepEqual([slot.hidden, slot.byClass('ot-slot').map((e) => e.getAttribute('data-view'))], [false, ['front', 'back']],
    'the Front and the Back slot');
  assert.match(slot.textContent, /^Hi3D refines the shape by these pictures:/);
  assert.equal(none.side('Refine this model').disabled, true);
  assert.deepEqual(refineBatch(store.project.props), [], 'chosen, but not refined until it has one');
  const v = await mount([own()]);
  const said = () => v.host.byClass('hint').filter((e) => !e.hidden).map((e) => e.textContent);
  assert.equal(v.side('Refine this model').disabled, false);
  assert.ok(said().includes('Your model has no texture, and a refinement gives it none: its shape alone is refined.'));
  const offer = REFINE.tileChoice(store.project.props[0]);
  assert.deepEqual(offer.options.map((o) => o.label), ['Skip', '1024', '1536'], 'either grid');
  assert.equal(offer.value, '1536', '1536 at first');
  v.side('Refine this model').click();
  await settle();
  assert.deepEqual(hub.bodies.at(-1), { stage: 'mesh', project: 'Props', prop_ids: ['p_1'], params: { refine: true, refiner: 'hi3d' } },
    'the hub sends the Front picture and has the 3D generator draw the model for its texture');
  store.jobs = [];
  // with a base colour map, its texture is made again on the new shape
  const mapped = await mount([own([{ key: 'm0', role: 'basecolor' }])]);
  assert.equal(mapped.host.byClass('hint').some((e) => !e.hidden && /has no texture/.test(e.textContent)), false);
});

test('"Skip | 1024 | 1536" on every tile with a model: the model\'s own grid when chosen, no 1024 for a model made at 1536', async () => {
  const at = (resolution, settings = {}) => prop(1, { mesh: { stats: { seconds: 190, seed: 7, resolution },
    settings: { refine_chosen: false, ...settings } } });
  const shown = (p) => {
    const offer = REFINE.tileChoice(p);
    return offer.options.map((o) => `${o.label}${o.value === offer.value ? '*' : ''}`);
  };
  // made at 1024: either grid; picked, it is chosen at that grid; Skip leaves it out
  await mount([at(1024)]);
  assert.deepEqual(shown(store.project.props[0]), ['Skip*', '1024', '1536']);
  assert.match(REFINE.tileChoice(store.project.props[0]).options[2].title, /at the 1536 grid/);
  REFINE.chooseTile('p_1', '1536');
  assert.deepEqual(store.project.props[0].mesh.settings, { refine_chosen: true, refine_passes: [1536] });
  await flushSettings();
  assert.deepEqual(hub.bodies.at(-1), { mesh: { settings: { refine_chosen: true, refine_passes: [1536] } } });
  assert.deepEqual(shown(store.project.props[0]), ['Skip', '1024', '1536*']);
  REFINE.chooseTile('p_1', 'skip');
  assert.deepEqual(shown(store.project.props[0]), ['Skip*', '1024', '1536']);
  // chosen with no grid picked: its model's own; made at 1536: no 1024, and one picked earlier does not count
  assert.deepEqual(shown(at(1024, { refine_chosen: true })), ['Skip', '1024*', '1536']);
  assert.deepEqual(shown(at(1536, { refine_chosen: true, refine_passes: [1024] })), ['Skip', '1536*']);
  assert.deepEqual(shown(at(1536, { refine_chosen: true, refine_passes: [1536, 1536] })), ['Skip', '1536*'],
    'two passes picked before: one at the model\'s grid');
  // a model from before its grid was noted: its prop's Quality - but never for the artist's own, which starts at 1536
  assert.deepEqual(shown(prop(1, { mesh: { settings: { refine_chosen: true, resolution: 1024 } } })), ['Skip', '1024*', '1536']);
  assert.deepEqual(shown(prop(1, { mesh: { imported: { materials: [] }, settings: { refine_chosen: true, resolution: 1024 } } })),
    ['Skip', '1024', '1536*']);
  // none where there is no model, and the panel has no passes of its own
  assert.equal(REFINE.tileChoice(prop(3, { made: false })), null);
  const v = await mount([at(1536)]);
  assert.equal(v.host.textContent.includes('Passes'), false);
  assert.equal(v.side('Refine this model').title, 'Hi3D refines this model at the 1536 grid, by its Front picture.',
    'the grid of a tile that says Skip');
});

test('the model picked stays the prop’s while the project is read again; a new refinement’s model takes its place', async () => {
  const v = await mount([prop(1, { refined: 1 })]);
  v.pick('Original');
  await settle();
  // The project read again (a job done anywhere), the artist's own pick on the tile answered: the same model, new objects.
  store.project = { ...store.project, props: JSON.parse(JSON.stringify(store.project.props)) };
  v.ctx.project = store.project;
  await v.update();
  REFINE.chooseTile('p_1', '1536');
  await flushSettings();
  await v.update();
  assert.deepEqual(v.switchSays(), ['Original✓', 'Refined 1']);
  const shown = viewer.shown.length;
  await v.update();
  assert.equal(viewer.shown.length, shown, 'nothing is loaded again');
  store.project.props[0] = prop(1, { mesh: { unrefined: ORIGINAL, refined: { passes: [1536, 1536], kept: [{ glb: 'mesh/refined-1.glb' }, null], current: 2 } } });
  store.bust['mesh:p_1'] = 777;
  await v.update();
  assert.deepEqual(v.switchSays(), ['Original', 'Refined 1', 'Refined 2✓'], 'refined once more, from the original');
});

test('a prop a 3D job has offers no pick on its tile and takes none; nor does one without a model, or a PC that makes no 3D', async () => {
  const v = await mount([prop(1, { chosen: true, mesh: { settings: { refine_chosen: true, refine_passes: [1536] } } }),
    prop(2, { made: false })]);
  assert.equal(REFINE.tileChoice(store.project.props[0]).value, '1536');
  store.jobs = [hubJob({ id: 'j_1', stage: 'mesh', tool: 'pixal3d', status: 'queued', prop_ids: ['p_1'], progress: {} })];
  await v.update();
  assert.equal(REFINE.tileChoice(store.project.props[0]), null, 'the job reads the pick as it starts on the prop');
  REFINE.chooseTile('p_1', 'skip');
  REFINE.chooseTile('p_2', '1536');
  await flushSettings();
  assert.deepEqual([store.project.props[0].mesh.settings, store.project.props[1].mesh.settings, changes()],
    [{ refine_chosen: true, refine_passes: [1536] }, { refine_chosen: false }, []]);
  store.jobs = [];
  store.status.tools.pixal3d.supported = false;
  assert.equal(REFINE.tileChoice(store.project.props[0]), null);
});

test('what the hub would refuse is not offered: another kept model and the Front picture while a job has the prop; the corner button says why it waits', async () => {
  const job = (stage) => [hubJob({ id: 'j_9', stage, status: 'running', prop_ids: ['p_1'], progress: { fraction: 0.2, message: '' }, errors: {} })];
  const v = await mount([prop(1, { refined: 1 })]);
  const slot = () => v.host.byClass('ot-slot-zone')[0];
  const slots = () => v.host.byClass('ot-slot-zone').map((zone) => zone.disabled);
  const free = ['Original', 'Refined 1✓'];
  const held = ['Original (off)', 'Refined 1✓'];
  assert.deepEqual([v.switchSays(), v.footSays(), slot().disabled], [free, free, false]);
  store.jobs = job('omnitexture');
  await v.update();
  assert.deepEqual([v.switchSays(), v.footSays(), slot().disabled], [held, held, true]);
  assert.match(v.button('Original').title, /being worked on/);
  v.pick('Original');
  await settle();
  assert.deepEqual(changes(), [], 'nothing is asked of the hub');
  store.jobs = job('retopo');           // (reads the model: it stays the prop's; its Front picture is free)
  await v.update();
  assert.deepEqual([v.switchSays(), slot().disabled], [held, false]);
  store.jobs = job('mesh');             // (a refinement reads the shape by the Front or the Back picture)
  await v.update();
  assert.deepEqual([v.footSays(), slots()], [held, [true, true]]);
  // The artist's own model, chosen, without a Front picture: the button says what is missing.
  const own = await mount([prop(1, { chosen: true, mesh: { imported: { materials: [] }, settings: { refine_chosen: true } } })]);
  assert.deepEqual([own.go.disabled, own.go.title],
    [true, 'The chosen props cannot be refined yet. Your own model needs a Front picture to be refined by.']);
});

test('a model refined once more is read by its Back picture where the prop has one, then by its Front again: the slot whose turn is next says so', async () => {
  const both = [{ side: 'front', path: 'mesh/views/0_front.png', given: false }, { side: 'back', path: 'mesh/views/1_back.png', given: false }];
  /** What the panel says of the prop: the slot marked "next", the side in the button's tooltip, the side its own model was read by. */
  const said = async (p, examples = both) => {
    const v = await mount([p], undefined, examples);
    const marked = v.host.byClass('ot-slot').filter((e) => e.classList.contains('next'));
    assert.deepEqual(marked.map((e) => e.byClass('ot-slot-next').length), marked.map(() => 1), 'the mark stands by the slot’s name');
    const button = v.side(p.mesh.refined ? 'Refine it once more' : 'Refine this model');
    const read = v.host.byClass('sv-side-scroll')[0].textContent.match(/Read by((?:Front|Back| → )+)/)?.[1] ?? null;
    return [marked.map((e) => e.getAttribute('data-view')), button.title.match(/by its (\w+) picture/)?.[1] ?? null, read];
  };
  assert.deepEqual(await said(prop(1)), [['front'], 'Front', null], 'never refined: by its front');
  assert.deepEqual(await said(prop(1, { refined: 1 })), [['back'], 'Back', 'Front'], 'refined once (before the sides were noted)');
  const sided = (...sides) => prop(1, { mesh: { refined: { passes: sides.map(() => 1536), sides }, unrefined: ORIGINAL } });
  assert.deepEqual(await said(sided('front')), [['back'], 'Back', 'Front']);
  assert.deepEqual(await said(sided('front', 'back')), [['front'], 'Front', 'Back'], 'in turn');
  assert.deepEqual(await said(sided('front', 'back', 'front')), [['back'], 'Back', 'Front']);
  // it goes by the model that is refined - the prop's own, which the artist may have picked among the kept ones
  const picked = (current) => prop(1, { mesh: { unrefined: current ? ORIGINAL : null, refined: { passes: [1536, 1536],
    sides: ['front', 'back'], kept: [1, 2].map((n) => (n === current ? null : { glb: `mesh/refined-${n}.glb` })), current } } });
  assert.deepEqual(await said(picked(0)), [['front'], 'Front', null], 'the original: by its front');
  assert.deepEqual(await said(picked(1)), [['back'], 'Back', 'Front'], 'the one a front pass made: by its back');
  assert.deepEqual(await said(picked(2)), [['front'], 'Front', 'Back']);
  // without a picture of its back every refinement reads the front; one given later is read at the next turn
  assert.deepEqual(await said(sided('front'), both.slice(0, 1)), [['front'], 'Front', 'Front']);
  assert.deepEqual(await said(sided('front', 'front')), [['back'], 'Back', 'Front']);
  // a model that cannot be refined has no next turn
  const older = prop(1, { refined: 1, mesh: { source: 'images/0000.png' } });
  assert.match(cannotRefine(older), /older picture/);
  assert.deepEqual((await said(older))[0], []);
  // the job of "Refine it once more" names no side: the hub picks it by the same rule as it starts on the prop
  const v = await mount([prop(1, { refined: 1 })], undefined, both);
  v.side('Refine it once more').click();
  await settle();
  assert.deepEqual(hub.bodies.at(-1), { stage: 'mesh', project: 'Props', prop_ids: ['p_1'], params: { refine: true, refiner: 'hi3d' } });
  store.jobs = [];
});

test('a model made from the front view alone is refined by the prop\'s Back view in turn: its slot, the mark and the button say so', async () => {
  const views = (back) => [{ view: 'front', src: 'images/0001.png', rect: null }, { view: 'back', ...back }];
  /** The prop with Front and Back views, its model made from the front alone and refined once by it. */
  const made = (back) => {
    const images = { chosen: 'images/0001.png', candidates: ['images/0001.png', 'images/0002.png'], views: views(back) };
    return prop(1, { images, mesh: { source: meshSource(images), stats: { seconds: 190, seed: 7, views: 1, mode: 'single' },
      refined: { passes: [1536], sides: ['front'] }, unrefined: ORIGINAL } });
  };
  const said = async (p, back) => {
    const v = await mount([p], undefined, [{ side: 'front', path: 'mesh/views/0_front.png', given: false }, back]);
    const slot = v.host.byClass('ot-slot').find((e) => e.getAttribute('data-view') === 'back');
    const img = slot.all((n) => n.tagName === 'IMG')[0];
    return [slot.classList.contains('next'), v.side('Refine it once more').title.match(/by its (\w+) picture/)?.[1],
      img.attrs.src.split('/props/p_1/')[1].split('?')[0], slot.byClass('ip-crop')[0]?.style.cssText ?? null];
  };
  const whole = made({ src: 'images/0002.png', rect: null });
  assert.equal(frontOnly(whole), true);
  assert.deepEqual(await said(whole, { side: 'back', path: 'images/0002.png', given: false }),
    [true, 'Back', 'images/0002.png', null], 'the prop\'s own back view, read next');
  // a back view sliced out of a sheet: the slot shows its part of the sheet
  const sliced = made({ src: 'images/0001.png', rect: [32, 0, 32, 64] });
  assert.equal(frontOnly(sliced), true);
  assert.deepEqual(await said(sliced, { side: 'back', path: 'images/0001.png', given: false, rect: [32, 0, 32, 64] }),
    [true, 'Back', 'images/0001.png', 'aspect-ratio: 32 / 64; height: 100%']);
});

test('"Texture from: Front | All sides" for the artist\'s own textured model where the multi-view models are here: the front at first', async () => {
  const own = (maps) => {
    const p = prop(1, { mesh: { imported: { materials: [{ name: 'default', maps }] } } });
    p.omnitexture.settings.examples = { front: 'omnitexture/given/front-0a1b2c.png' };
    return p;
  };
  const row = (v) => v.host.all((e) => e.className === 'field' && e.textContent.startsWith('Texture from'))[0];
  const v = await mount([own([{ key: 'm0', role: 'basecolor' }])]);
  assert.equal(row(v).hidden, true, 'no multi-view models on this PC: the front alone');
  store.status.multiview = { available: true };
  await v.update();
  const [front, all] = row(v).byClass('seg-btn');
  const paler = () => row(v).byClass('hint')[0];
  assert.deepEqual([row(v).hidden, front.classList.contains('on'), all.textContent, paler().hidden], [false, true, 'All sides', true]);
  assert.match(all.title, /paler/);
  all.click();
  await flushSettings();
  assert.deepEqual(hub.bodies.at(-1), { mesh: { settings: { refine_all_round: true } } });
  assert.deepEqual([all.classList.contains('on'), paler().hidden], [true, false], 'what it costs is said while it is on');
  store.jobs = [hubJob({ id: 'j_1', stage: 'mesh', tool: 'pixal3d', status: 'running', prop_ids: ['p_1'], progress: {}, errors: {} })];
  await v.update();
  assert.deepEqual([front.disabled, all.disabled], [true, true]);
  store.jobs = [];
  // none for a model without a map of its own (its shape alone is refined), nor for one made here
  const bare = await mount([own([])]);
  store.status.multiview = { available: true };
  await bare.update();
  assert.equal(row(bare).hidden, true);
  const made = await mount([prop(1)]);
  store.status.multiview = { available: true };
  await made.update();
  assert.equal(row(made).hidden, true);
});

test('a model made from the front view alone is refined as it is, also once the multi-view models are here (as the hub has it)', async () => {
  const { meshSource } = await load('stages/rules.js');
  const images = { chosen: 'images/0001.png', candidates: ['images/0001.png', 'images/0002.png'],
    views: [{ view: 'front', src: 'images/0001.png' }, { view: 'back', src: 'images/0002.png' }] };
  const p = prop(1, { images, mesh: { source: meshSource(images), stats: { seconds: 1, seed: 7, mode: 'single', resolution: 1536 } } });
  await mount([p]);
  store.status.multiview = { available: true };
  assert.equal(cannotRefine(store.project.props[0]), '');
});

test('the project’s refiner: from Hi3D, Direct3D-V3 and its Bold way each asked once with their download, sent with every job, named in the panel', async () => {
  const v = await mount([prop(1, { chosen: true })]);
  store.project.refine = { refiner: 'hi3d', way: 'faithful' };
  store.status.direct3d = { available: false, code: true, downloading: false, done_bytes: 0, total_bytes: 4_488_479_880 };
  store.status.direct3d_bold = { available: false, code: true, downloading: false, done_bytes: 0, total_bytes: 1_403_609_414 };
  await v.update();
  const seg = (label) => v.host.all((e) => e.getAttribute?.('aria-label') === label)[0];
  const choice = (label, value) => seg(label).byClass('seg-btn').find((b) => b.textContent === value);
  const [general] = v.host.byClass('ot-general');
  assert.match(general.textContent, /^Global Refine SettingsUsed the next time models are refined\./);
  assert.equal(choice('Refiner', 'Hi3D').classList.contains('on'), true, 'the project picked Hi3D');
  assert.equal(seg('Way').parentNode.parentNode.hidden, true, 'no way while Hi3D refines');
  // Direct3D-V3 picked: the question with its size; agreed, its download starts and the project keeps the pick
  choice('Refiner', 'Direct3D-V3').click();
  await settle();
  assert.match(dialog().textContent, /Refine with Direct3D-V3\?.*one-time 4\.5 GB download/);
  press('Download 4.5 GB');
  await settle();
  assert.deepEqual(changes(), ['POST /api/direct3d/download', 'PATCH /api/projects/Props']);
  assert.deepEqual(hub.bodies.at(-1), { refine: { refiner: 'direct3d' } });
  await v.update();
  assert.equal(seg('Way').parentNode.parentNode.hidden, false);
  assert.equal(choice('Way', 'Faithful').classList.contains('on'), true, 'Faithful at first');
  assert.match(v.host.textContent, /Direct3D-V3 refines the shape by these pictures:/);
  assert.equal(v.host.byClass('hi3d').filter((chip) => !chip.hidden).length, 0, 'no credit chip for Direct3D-V3');
  // its download on the way: a refinement waits
  v.go.click();
  await settle();
  assert.match(dialog().textContent, /Direct3D-V3 is still downloading/);
  press('OK');
  await settle();
  // Bold: asked for its own part; declined, the way stays Faithful
  hub.calls = [];
  store.status.direct3d = { available: true, code: true };
  await v.update();
  choice('Way', 'Bold').click();
  await settle();
  assert.match(dialog().textContent, /Refine Bold with Direct3D-V3\?.*one-time 1\.4 GB download/);
  press('Cancel');
  await settle();
  assert.deepEqual(changes(), []);
  assert.equal(choice('Way', 'Faithful').classList.contains('on'), true);
  // ... agreed once its part is here: no question, the honest words under it, and the job says how
  store.status.direct3d_bold = { available: true, code: true };
  choice('Way', 'Bold').click();
  await settle();
  assert.deepEqual(hub.bodies.at(-1), { refine: { way: 'bold' } });
  await v.update();
  assert.match(general.textContent, /Bold redraws the shape: crisper on the front, but what the front picture does not show/);
  assert.equal(v.side('Refine this model').title, 'Direct3D-V3 redraws this model up to the 1536 grid, by its Front picture.');
  v.go.click();
  await settle();
  assert.deepEqual(hub.bodies.at(-1).params, { refine: true, refiner: 'direct3d', refine_way: 'bold' });
  // back to Hi3D: nothing asked, the way hidden, Hi3D's credit
  choice('Refiner', 'Hi3D').click();
  await settle();
  assert.deepEqual(hub.bodies.at(-1), { refine: { refiner: 'hi3d' } });
  await v.update();
  assert.equal(seg('Way').parentNode.parentNode.hidden, true);
  assert.equal(v.host.byClass('hi3d').filter((chip) => !chip.hidden).map((chip) => chip.textContent).join(), 'Powered by Hi3D 1.0');
});

test('a new project refines with Direct3D-V3: without its AI models the panel offers their download, and the first refinement asks for it as picking Direct3D-V3 does, starting no job', async () => {
  const { DEFAULT_REFINER } = await load('stages/rules.js');
  assert.equal(DEFAULT_REFINER, 'direct3d');
  const v = await mount([prop(1, { chosen: true })]);
  store.project.refine = { refiner: 'direct3d', way: 'faithful', unseen: 'keep' };       // as the hub fills a new one
  store.status.direct3d = { available: false, code: true, downloading: false, done_bytes: 0, total_bytes: 4_488_479_880 };
  await v.update();
  const seg = (label) => v.host.all((e) => e.getAttribute?.('aria-label') === label)[0];
  const choice = (label, value) => seg(label).byClass('seg-btn').find((b) => b.textContent === value);
  assert.equal(choice('Refiner', 'Direct3D-V3').classList.contains('on'), true);
  assert.equal(choice('Way', 'Faithful').classList.contains('on'), true);
  assert.equal(v.host.byClass('hi3d').filter((chip) => !chip.hidden).length, 0, 'no credit chip for Direct3D-V3');
  const [note] = v.host.byClass('sv-mv-note');
  assert.equal(note.hidden, false);
  assert.match(note.textContent, /Direct3D-V3’s AI models need a one-time 4\.5 GB download\..*Download \(4\.5 GB\)/);
  // either button that refines: the question with its size; cancelled, nothing is asked of the hub
  for (const start of [() => v.go.click(), () => v.side('Refine this model').click()]) {
    hub.calls = [];
    start();
    await settle();
    assert.match(dialog().textContent, /Refine with Direct3D-V3\?.*one-time 4\.5 GB download/);
    press('Cancel');
    await settle();
    assert.deepEqual(changes(), []);
  }
  // agreed: its download starts, the project keeps Direct3D-V3, and no job is started until it is through
  v.go.click();
  await settle();
  press('Download 4.5 GB');
  await settle();
  assert.deepEqual(changes(), ['POST /api/direct3d/download']);
  store.status.direct3d = { ...store.status.direct3d, downloading: true, done_bytes: 1_122_119_970 };
  await v.update();
  assert.match(note.textContent, /Downloading Direct3D-V3’s AI models \(4\.5 GB\)… 25%/);
  v.go.click();
  await settle();
  assert.match(dialog().textContent, /Direct3D-V3 is still downloading/);
  press('OK');
  await settle();
  assert.deepEqual(changes(), ['POST /api/direct3d/download'], 'no job while it downloads');
  // through: the refinement is Direct3D-V3's
  store.status.direct3d = { available: true, code: true };
  await v.update();
  assert.equal(note.hidden, true);
  v.go.click();
  await settle();
  assert.deepEqual(hub.bodies.at(-1).params, { refine: true, refiner: 'direct3d', refine_way: 'faithful', refine_unseen: 'keep' });
});

test('the unseen side: the project’s Keep or Redraw under either refiner and way, saved at a click with nothing asked, sent with every job, and the words that hang on it', async () => {
  const both = [{ side: 'front', path: 'mesh/views/0_front.png', given: false }, { side: 'back', path: 'mesh/views/1_back.png', given: false }];
  const v = await mount([prop(1, { chosen: true })], undefined, both);
  store.project.refine = { refiner: 'hi3d', way: 'faithful', unseen: 'keep' };
  store.status.direct3d = { available: true, code: true };
  store.status.direct3d_bold = { available: true, code: true };
  await v.update();
  const seg = (label) => v.host.all((e) => e.getAttribute?.('aria-label') === label)[0];
  const choice = (label, value) => seg(label).byClass('seg-btn').find((b) => b.textContent === value);
  const row = () => seg('Unseen side').parentNode.parentNode;
  const [general] = v.host.byClass('ot-general');
  const picturesHint = () => v.host.byClass('ot-given')[0].byClass('hint')[0].textContent;
  const refineTitle = () => v.side('Refine this model').title;
  const go = async () => {
    v.go.click();
    await settle();
    store.jobs = [];
    await v.update();
    return hub.bodies.at(-1).params;
  };
  // Keep, under Hi3D: the row, its words, the pictures' turns, the button's title, the job
  assert.equal(row().hidden, false);
  assert.equal(row().textContent, 'Unseen sideKeepRedraw');
  assert.equal(choice('Unseen side', 'Keep').classList.contains('on'), true);
  assert.equal(choice('Unseen side', 'Keep').title, 'What the picture does not show stays as your model has it: only the side it shows is refined.');
  assert.match(choice('Unseen side', 'Redraw').title, /by guesswork: it usually comes out smoother/);
  assert.match(picturesHint(), /^The first refinement uses Front and refines the side it shows\. The second uses Back \(if provided\) and refines the back, then the Front again\. Click or drag-drop/);
  assert.equal(refineTitle(), 'Hi3D refines this model at the 1536 grid, by its Front picture: what that picture does not show stays as it is.');
  assert.deepEqual(await go(), { refine: true, refiner: 'hi3d', refine_unseen: 'keep' });
  // ... under Direct3D-V3, Bold: the row stays, and nothing says the unseen side may change
  store.project.refine = { refiner: 'direct3d', way: 'bold', unseen: 'keep' };
  await v.update();
  assert.equal(row().hidden, false);
  assert.match(general.textContent, /Bold redraws the side the picture shows: crisper, but its shapes there may change\./);
  assert.equal(/does not show/.test(general.textContent), false);
  assert.equal(choice('Way', 'Faithful').title, 'Stays on your model: its shape is sharpened, not changed.');
  assert.equal(choice('Way', 'Bold').title, 'Bold redraws the side the picture shows: crisper, but its shapes there may change.');
  assert.equal(refineTitle(), 'Direct3D-V3 redraws this model up to the 1536 grid, by its Front picture: what that picture does not show stays as it is.');
  assert.deepEqual(await go(), { refine: true, refiner: 'direct3d', refine_way: 'bold', refine_unseen: 'keep' });
  // Redraw picked: saved in the project at once, nothing asked first; the words say what redrawing does
  hub.calls = [];
  choice('Unseen side', 'Redraw').click();
  await settle();
  assert.equal(dialog(), undefined);
  assert.deepEqual([changes(), hub.bodies.at(-1)], [['PATCH /api/projects/Props'], { refine: { unseen: 'redraw' } }]);
  await v.update();
  assert.equal(choice('Unseen side', 'Redraw').classList.contains('on'), true);
  assert.match(general.textContent, /what the front picture does not show - the back, straps, hair - may change/);
  assert.match(choice('Way', 'Faithful').title, /^Stays on your model where the picture shows it/);
  assert.match(picturesHint(), /^The first refinement uses Front\. The second uses Back \(if provided\), then the Front again\. Click/);
  assert.equal(refineTitle(), 'Direct3D-V3 redraws this model up to the 1536 grid, by its Front picture.');
  assert.deepEqual(await go(), { refine: true, refiner: 'direct3d', refine_way: 'bold', refine_unseen: 'redraw' });
  store.project.refine = { refiner: 'direct3d', way: 'faithful', unseen: 'redraw' };
  assert.deepEqual(await go(), { refine: true, refiner: 'direct3d', refine_way: 'faithful', refine_unseen: 'redraw' });
});

test('a refined model’s record says which refiner made it, and whether it kept the side its picture did not show', async () => {
  const p = prop(1, { refined: 2, mesh: { refined: { passes: [1536, 1536], refiners: ['hi3d', 'direct3d'],
    unseen: ['redraw', 'keep'], kept: [{ glb: 'mesh/refined-1.glb' }, null], current: 2 } } });
  const v = await mount([p]);
  assert.match(v.host.textContent, /Refined byDirect3D-V3Refined at1536Read byFrontUnseen sideKept/);
  assert.deepEqual(refinedBy(p), ['hi3d', 'direct3d']);
  assert.deepEqual(refinedBy(prop(1, { refined: 2 })), ['hi3d', 'hi3d'], 'a pass noted before the choice: Hi3D');
});

test('the refined detail: the project’s triangles for the refined part, 1M by default and up to 4M, saved once a drag rests, sent with every job, the 3D stage’s High-poly detail left alone', async () => {
  const { DEFAULT_REFINE_FACES, REFINE_FACES_MIN, REFINE_FACES_MAX } = await load('stages/rules.js');
  assert.deepEqual([REFINE_FACES_MIN, DEFAULT_REFINE_FACES, REFINE_FACES_MAX], [50_000, 1_000_000, 4_000_000]);
  const p = prop(1, { chosen: true, mesh: { settings: { refine_chosen: true, decimation_target: 300_000 } } });
  const v = await mount([p]);
  store.project.refine = { refiner: 'hi3d', way: 'faithful', unseen: 'keep', faces: 1_000_000 };   // as the hub fills a new one
  await v.update();
  const [general] = v.host.byClass('ot-general');
  const range = general.all((e) => e.tagName === 'INPUT' && e.getAttribute('aria-label') === 'Refined detail')[0];
  const row = range.parentNode.parentNode;
  const readout = () => row.byClass('field-value')[0].textContent;
  assert.equal(readout(), '1M tris');
  assert.equal(row.byClass('hint')[0].textContent,
    'Higher values accept finer detail and take longer: a few minutes more per model at 4M.');
  const go = async () => {
    v.go.click();
    await settle();
    store.jobs = [];
    await v.update();
    return hub.bodies.at(-1).params;
  };
  assert.deepEqual(await go(), { refine: true, refiner: 'hi3d', refine_unseen: 'keep', refine_faces: 1_000_000 });
  // dragged to the right end: the readout follows at once, the hub hears of it once, when the drag rests
  hub.calls = [];
  for (const pos of [800, 900, 1000]) {
    range.value = pos;
    range.fire('input');
  }
  assert.equal(readout(), '4M tris');
  await settle();
  assert.deepEqual(changes(), [], 'nothing saved while it moves');
  await new Promise((resolve) => realTimeout(resolve, 500));
  await settle();
  assert.deepEqual([changes(), hub.bodies.at(-1)], [['PATCH /api/projects/Props'], { refine: { faces: 4_000_000 } }]);
  assert.deepEqual(await go(), { refine: true, refiner: 'hi3d', refine_unseen: 'keep', refine_faces: 4_000_000 });
  range.value = 0;
  range.fire('input');
  assert.equal(readout(), '50k tris');
  assert.equal(store.project.props[0].mesh.settings.decimation_target, 300_000, 'the 3D stage’s figure stays');
  await new Promise((resolve) => realTimeout(resolve, 500));
  await settle();
  // a project the hub has not filled in: the slider at the default, and the job leaves the figure to the hub
  store.project.refine = { refiner: 'hi3d', way: 'faithful', unseen: 'keep' };
  await v.update();
  assert.equal(readout(), '1M tris');
  assert.deepEqual(await go(), { refine: true, refiner: 'hi3d', refine_unseen: 'keep' });
});

test('Think Steps among the Global Refine Settings, over the refined detail: the project\'s count for its refiner, the refiner\'s own shown as the default, saved at once; a refined model names its count only when it was not the default', async () => {
  const p = prop(1, { refined: 1, mesh: { refined: { passes: [1536], refiners: ['direct3d'], unseen: ['keep'],
    kept: [null], current: 1 } } });
  const v = await mount([p]);
  store.project.refine = { refiner: 'direct3d', way: 'faithful', unseen: 'keep' };
  store.status.direct3d = { available: true, code: true };
  await v.update();
  const [general] = v.host.byClass('ot-general');
  const [box] = general.byClass('count-input');
  const [input] = box.all((e) => e.tagName === 'INPUT');
  const note = () => box.byClass('count-note')[0].textContent;
  assert.equal(box.parentNode.children[0].textContent, 'Think Steps');
  assert.equal(input.getAttribute('aria-label'), 'Think Steps');
  // the settings' order: the refiner, its way, the unseen side, the steps, then the refined detail
  assert.deepEqual(general.all((e) => e.classList.contains('field-label')).map((e) => e.textContent),
    ['Refiner', 'Way', 'Unseen side', 'Think Steps', 'Refined detail']);
  assert.deepEqual([input.value, note(), input.min, input.max], ['15', '(default)', 8, 40]);
  assert.equal(box.parentNode.parentNode.children.at(-1).textContent,
    'More steps take proportionally longer and imagine a cleaner, crisper surface.');
  assert.doesNotMatch(v.host.textContent, /Steps\d/, 'a refinement of the default count says nothing of it');
  input.value = '25';
  input.fire('change');
  await settle();
  assert.deepEqual([changes().at(-1), hub.bodies.at(-1)], ['PATCH /api/projects/Props', { steps: { refine: { direct3d: 25 } } }]);
  await v.update();
  assert.deepEqual([input.value, note()], ['25', '(default 15)']);
  store.project.refine = { refiner: 'hi3d', way: 'faithful', unseen: 'keep' };
  await v.update();
  assert.deepEqual([input.value, note(), input.min, input.max], ['25', '(default)', 12, 50], 'Hi3D: its own count');
  input.value = '3';                         // fewer than the least: the least
  input.fire('change');
  await settle();
  assert.deepEqual(hub.bodies.at(-1), { steps: { refine: { hi3d: 12 } } });
  store.project.props[0].mesh.stats = { seconds: 600, seed: 7, steps: 25 };
  await v.update();
  assert.match(v.host.textContent, /Unseen sideKeptThink Steps25Made in10 min/);
});

test('a refined model\'s facts stand in two lists side by side, three rows each at most: how it was refined, and what was kept, its steps and its time', async () => {
  const p = prop(1, { refined: 1, mesh: { refined: { passes: [1536], refiners: ['direct3d'], sides: ['front'],
    unseen: ['keep'], kept: [null], current: 1 } } });
  const v = await mount([p]);
  const lists = () => v.host.byClass('sv-stats-pair')[0].children.map((dl) => dl.children.map((e) => e.textContent));
  store.project.props[0].mesh.stats = { seconds: 600 };
  await v.update();
  assert.deepEqual(lists(), [['Refined by', 'Direct3D-V3', 'Refined at', '1536', 'Read by', 'Front'],
    ['Unseen side', 'Kept', 'Made in', '10 min']]);
  store.project.props[0].mesh.stats = { seconds: 600, steps: 30 };
  await v.update();
  assert.deepEqual(lists()[1], ['Unseen side', 'Kept', 'Think Steps', '30', 'Made in', '10 min']);
});
