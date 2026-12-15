// The rules the stage views follow, as plain functions of the props (no page, no hub), so Node can test
// them (code/tests/web): what a prop's 3D model is made from (its picture, or the views sliced from its
// pictures while it shows one of theirs) and which of its results are fresh, what going down to a stage with every prop
// (or working on them in their own stage) queues, on which tool, and how to say so, and the names the Images workbench
// suggests. ("box" in the code is a prop: the props were drawn as boxes once.)

// ---- the tools a stage's work runs on ------------------------------------------------------------

/**
 * The tools that can run each stage, its default first (the same as paths.STAGE_TOOLS). Retopo has a
 * choice: each prop picks its method (retopo.settings.method). Images runs on the one image generator
 * spellcast3d-config.ini picks (the page asks the hub: store.imageTool).
 */
export const STAGE_TOOLS = {
  images: ['qwen', 'forge'], mesh: ['pixal3d'], omnitexture: ['qwen'], retopo: ['triflow', 'lato2', 'imesh'],
  projection: ['imesh'],
};

/**
 * The order "Retopo All"'s jobs run in, one job per method: the GPU tools first (TriFlow, the default, before
 * LATO.2), each loaded once for all its props; Instant Meshes (CPU) last.
 */
export const RETOPO_ORDER = ['triflow', 'lato2', 'imesh'];

/**
 * The retopology method the prop is set to (retopo.settings.method; TriFlow, the default, when unset: the
 * same as projects.DEFAULT_RETOPO_METHOD). A prop that picked a method keeps it.
 */
export const retopoMethod = (box) => box?.retopo?.settings?.method || STAGE_TOOLS.retopo[0];

/** The tool that does a prop's work in `stage`: its retopology method in Retopo, else the stage's default tool. */
export const toolOf = (stage, box) => (stage === 'retopo' ? retopoMethod(box) : STAGE_TOOLS[stage]?.[0] ?? null);

/**
 * What the page asks of the hub as the artist arrives at a stage, or picks something else there (POST .../warm).
 * `wish`: the stage's, {tool, model?, stage?, displace?} or null; `tools`: the hub's status of each; `onward`: the
 * artist pressed the call to action into the stage, so its tool takes the card from a tool idling on it (displace;
 * any other arrival only where the stage's wish says so). -> {tool, wish} to send, or null: a tool that cannot run
 * here is not asked, and one that runs already only when the wish names a model or a stage (it may hold another
 * model, or the image generator another stage's arithmetic: the hub then starts it anew for the wish).
 */
export function warmAsk(tools, wish, onward = false) {
  const { tool, ...rest } = wish || {};
  const st = tool ? tools?.[tool] : null;
  if (!st?.installed || !st.supported) return null;
  if (st.state !== 'stopped' && !rest.model && !rest.stage) return null;
  return { tool, wish: onward ? { ...rest, displace: true } : rest };
}

/**
 * Whose networks make a prop's 3D shape (mesh.settings.geometry, the 3D stage's "Shape"; projects.GEOMETRIES): Hi3D
 * (refining Pixal3D's coarse shape from the front picture) or Pixal3D's own; a new prop takes its project's Shape, the
 * one picked last in it (Pixal3D at first). Both run on Pixal3D's tool, which also makes the texture either way.
 */
export const GEOMETRIES = ['hi3d', 'pixal3d'];
/** A prop that names none (saved before there was a choice) keeps Pixal3D's: projects.mesh_geometry. */
export const meshGeometry = (box) => (GEOMETRIES.includes(box?.mesh?.settings?.geometry) ? box.mesh.settings.geometry
  : 'pixal3d');

/**
 * The passes a refinement may run over a model, each named by the grid it ends at (projects.REFINE_PASSES). The
 * stage offers the one-pass ones (refineChoices); a pick of two is one saved before that, and counts as none.
 */
export const REFINE_PASSES = [[1024], [1536], [1024, 1536], [1536, 1536]];
/** The grid the prop's 3D model was made at, 1024 or 1536 (projects.mesh_grid). */
export function meshGrid(box) {
  const made = box?.mesh?.stats?.resolution || box?.mesh?.settings?.resolution;
  return Number.isInteger(made) && made <= 1024 ? 1024 : 1536;
}
/**
 * A refinement can make the prop's 3D model's texture (where its job asks for it: "Textures now"). A model made here:
 * always - the texture is painted by the prop's pictures, whether the model refined has one or not. The artist's own
 * model: where it has a texture to be drawn by - as imported, a base colour map among its maps; one of its
 * refinements, the texture that refinement gave it (projects.refine_textured).
 */
export function refineTextured(box) {
  const mesh = box?.mesh || {};
  const imported = mesh.imported;
  if (!imported || typeof imported !== 'object' || Array.isArray(imported)) return true;
  if (!refinedCurrent(box)) {
    return (imported.materials || []).some((material) => (material?.maps || []).some((found) => found?.role === 'basecolor'));
  }
  return mesh.textured !== false;
}
/**
 * The passes the artist may pick for a refinement of the prop's model: one, at 1024 or at 1536 - a model made at 1536 is
 * never taken back to 1024 (the artist's own model may take either). Refined again, a model goes through its pass once
 * more (projects.refine_choices).
 */
export const refineChoices = (box) => (box?.mesh?.imported || meshGrid(box) === 1024 ? [[1024], [1536]] : [[1536]]);
/**
 * The passes a refinement of the prop's model runs: the artist's pick (mesh.settings.refine_passes) where the model
 * may take it (refineChoices), else one pass - at the grid the model was made at, at 1536 for the artist's own model
 * (projects.refine_passes).
 */
export function refinePasses(box) {
  const picked = box?.mesh?.settings?.refine_passes;
  const known = Array.isArray(picked) && refineChoices(box).find((passes) => passes.join() === picked.join());
  return known || (box?.mesh?.imported ? [1536] : [meshGrid(box)]);
}
/** The sides whose pictures a refinement reads a shape by, in turn (projects.REFINE_SIDES). */
export const REFINE_SIDES = ['front', 'back'];
/**
 * The side each pass of the model's refinements read its shape by (mesh.refined.sides, one a pass; a pass noted before
 * the sides were went by the front) (projects.refined_sides).
 */
export function refinedSides(box) {
  const refined = box?.mesh?.refined;
  const passes = Array.isArray(refined?.passes) ? refined.passes : [];
  const sides = Array.isArray(refined?.sides) ? refined.sides.filter((side) => REFINE_SIDES.includes(side)) : [];
  return [...Array(Math.max(0, passes.length - sides.length)).fill('front'), ...sides];
}
const REFINED_KEPT = /^mesh\/refined-\d+\.glb$/;
/** The parked file an entry of mesh.refined.kept names, or null (projects._kept). */
function keptFile(entry) {
  const file = typeof entry === 'string' ? entry
    : entry && typeof entry === 'object' && !Array.isArray(entry) ? entry.glb : null;
  return typeof file === 'string' && REFINED_KEPT.test(file) ? file : null;
}
/**
 * The models kept of the prop's refinements (projects.refinements): {files: the parked file of each pass's model,
 * oldest first - null for the prop's own model and for one not kept -, current: which model is the prop's own (0: the
 * original, n: the n-th pass's)}. {files: [], current: 0} for a model never refined.
 */
function refinements(box) {
  const mesh = box?.mesh || {};
  const refined = mesh.refined;
  if (!refined || typeof refined !== 'object' || Array.isArray(refined) || !Object.keys(refined).length || !mesh.glb) {
    return { files: [], current: 0 };
  }
  const passes = Array.isArray(refined.passes) ? refined.passes : [];
  const kept = Array.isArray(refined.kept) ? refined.kept : Array(Math.max(0, passes.length - 1)).fill(null);
  const files = kept.map(keptFile);
  if (!Number.isInteger(refined.current)) return { files: [...files, null], current: files.length + 1 };
  const current = Math.min(Math.max(refined.current, 0), files.length);
  if (current) files[current - 1] = null;
  return { files, current };
}
/** Which of its kept models is the prop's own - the one the next stages work with: 0 the original, n the n-th pass's. */
export const refinedCurrent = (box) => refinements(box).current;
/**
 * The file of the model each pass of the prop's refinements made, oldest first: mesh.glb for the prop's own, its parked
 * file for one kept, null for one not kept. [] for a model never refined (projects.refined_models).
 */
export function refinedModels(box) {
  const { files, current } = refinements(box);
  return files.map((file, index) => (index + 1 === current ? box.mesh.glb : file));
}
/**
 * The side whose picture Hi3D reads the next refinement of the prop's model by: a model that was refined by its front
 * is refined by its back the next time, where the prop has a picture of it (`back`), then by its front again; the
 * original, by its front. It goes by the prop's own model, the one that is refined (projects.refine_side).
 */
export function refineSide(box, back) {
  const current = refinedCurrent(box);
  return back && current && refinedSides(box)[current - 1] === 'front' ? 'back' : 'front';
}
/**
 * Who refines a model (the project's refine.refiner; Direct3D-V3 until the project picks another), and Direct3D-V3's
 * ways (projects.REFINERS, DEFAULT_REFINER, DIRECT3D_WAYS).
 */
export const REFINERS = ['hi3d', 'direct3d'];
export const DEFAULT_REFINER = 'direct3d';
export const DIRECT3D_WAYS = ['faithful', 'bold'];
/**
 * How finely a refined model's refined part is reduced, as a whole model's triangles (the project's refine.faces), its
 * own figure beside the 3D stage's High-poly detail (projects.REFINE_FACES_MIN, REFINE_FACES_MAX, DEFAULT_REFINE_FACES).
 */
export const REFINE_FACES_MIN = 50_000;
export const REFINE_FACES_MAX = 4_000_000;
export const DEFAULT_REFINE_FACES = 1_000_000;
/** The 3D stage's High-poly detail of a prop that has none saved (projects.DEFAULT_DETAIL). */
export const DEFAULT_DETAIL = 500_000;
/**
 * The stages Direct3D-V3 runs for a refinement at the tile's grid (1024 or 1536) in `way`: Faithful that grid's stage
 * alone (1024 where 1536 does not fit the card), Bold the stages from 512 up to that grid (projects.direct3d_stages).
 */
export const direct3dStages = (way, grid) => (way === 'bold' ? [512, ...[1024, 1536].filter((s) => s <= grid)] : [grid]);
/**
 * The refiner of each pass of the model's refinements (mesh.refined.refiners, one a pass; a pass noted before there
 * was a choice was Hi3D's) (projects.refined_by).
 */
export function refinedBy(box) {
  const refined = box?.mesh?.refined;
  const passes = Array.isArray(refined?.passes) ? refined.passes : [];
  const by = Array.isArray(refined?.refiners) ? refined.refiners.filter((r) => REFINERS.includes(r)) : [];
  return [...Array(Math.max(0, passes.length - by.length)).fill('hi3d'), ...by];
}
/**
 * What a refinement does with the side its picture does not show (the project's refine.unseen; projects.REFINE_UNSEEN):
 * keeps it as the model has it, or redraws it.
 */
export const REFINE_UNSEEN = ['keep', 'redraw'];
/**
 * Whether each pass of the model's refinements kept or redrew what its picture did not show (mesh.refined.unseen, one
 * a pass; a pass noted before there was a choice redrew it) (projects.refined_unseen).
 */
export function refinedUnseen(box) {
  const refined = box?.mesh?.refined;
  const passes = Array.isArray(refined?.passes) ? refined.passes : [];
  const done = Array.isArray(refined?.unseen) ? refined.unseen.filter((u) => REFINE_UNSEEN.includes(u)) : [];
  return [...Array(Math.max(0, passes.length - done.length)).fill('redraw'), ...done];
}

// ---- the samplers' steps: the project's, for each model of the 3D stage and of 3D-Refine ---------------------------

/**
 * Each model's own count of steps, the least and the most the project may set (projects.SAMPLER_STEPS), and what
 * the setting's hint tells the artist of them (as measured on the shape each model makes).
 */
export const STEPS = {
  pixal3d: {
    default: 12, min: 6, max: 32,
    hint: 'More steps take proportionally longer and change small details, but come out no finer; fewer are quicker '
      + 'and a little softer.',
  },
  hi3d: {
    default: 25, min: 12, max: 50,
    hint: 'More steps take proportionally longer for slightly crisper detail; half as many look nearly the same, '
      + 'in half the time.',
  },
  direct3d: {
    default: 15, min: 8, max: 40,
    hint: 'More steps take proportionally longer and imagine a cleaner, crisper surface.',
  },
};
/** What the setting is called wherever it shows: its field, the field's name for screen readers, a model's facts. */
export const STEPS_TITLE = 'Think Steps';
/**
 * The steps `model` samples with in the project's `stage` ('mesh' or 'refine'): the project's count (project.steps;
 * projects.steps_settings), else the model's own.
 */
export const stepsOf = (project, stage, model) => project?.steps?.[stage]?.[model] ?? STEPS[model].default;

// ---- views: the sides of the object a prop's pictures show ------------------------------------------

/**
 * The views a prop's pictures can be sliced into, in Pixal3D's orbit order (azimuth 0, 90, 180, 270):
 * the front, the side where the object faces image-left (its own left side), the back, and the side
 * where it faces image-right. images.views = [{view, src, rect: [x, y, w, h] | null}], one per kind.
 */
export const VIEW_ORDER = ['front', 'left', 'back', 'right'];

/**
 * The views in one line, the same whatever order they were saved in: "front:images/0003.png:0,0,512,512|
 * left:images/0003.png:*" (* = the whole picture; 512.0 is written 512). The same as projects.views_signature.
 */
export function viewsSignature(views) {
  return [...(views || [])]
    .sort((a, b) => VIEW_ORDER.indexOf(a.view) - VIEW_ORDER.indexOf(b.view))
    .map((v) => `${v.view}:${v.src}:${v.rect ? v.rect.join(',') : '*'}`)
    .join('|');
}

/**
 * The views a prop's 3D model is made from now: all of them while its chosen picture is one of theirs,
 * else none (the chosen picture alone; the views wait for one of theirs to be picked again). The same as
 * projects.effective_views.
 */
export function effectiveViews(images) {
  const views = (images?.views || []).filter((v) => v && typeof v === 'object');
  const chosen = images?.chosen;
  return chosen && views.some((v) => v.src === chosen) ? views : [];
}

/**
 * The views that wait on other pictures of the prop: the chosen picture is none of theirs, so it is made
 * into 3D alone. Only views on pictures the prop still has (images.candidates) count; [] while the views
 * are used (effectiveViews), and without a chosen picture.
 */
export function viewsAside(images) {
  if (!images?.chosen || effectiveViews(images).length) return [];
  const kept = Array.isArray(images.candidates) ? images.candidates : null;
  return (images.views || []).filter((v) => v && typeof v === 'object' && VIEW_ORDER.includes(v.view)
    && typeof v.src === 'string' && v.src !== images.chosen && (!kept || kept.includes(v.src)));
}

/**
 * The 3D stage's note for a prop whose views wait on other pictures (viewsAside), from what the artist
 * sees: this picture has none, so it is made alone, and where the views are. '' when none wait.
 */
export function asideHint(images) {
  const aside = viewsAside(images);
  if (!aside.length) return '';
  const count = `${aside.length} ${aside.length === 1 ? 'view' : 'views'}`;
  const use = aside.length === 1 ? 'use it' : 'use them';
  const where = new Set(aside.map((v) => v.src)).size === 1
    ? `Another picture of this prop has ${count}: choose that picture in Images to ${use}.`
    : `Other pictures of this prop have ${count}: choose one of them in Images to ${use}.`;
  return `This picture has no views marked, so it is made into 3D on its own. ${where}`;
}

/** A slice shorter than this on a side is enlarged a lot for the 3D generator, which reads its views at 1024 px. */
export const SMALL_VIEW_PX = 700;

/**
 * The 3D stage's note for a multi-view prop whose views are small slices of a sheet: the model gets softer
 * than from full pictures. '' when the views are big enough, whole pictures, or fewer than two.
 */
export function smallViewsHint(images) {
  const views = effectiveViews(images);
  const sides = views.filter((v) => Array.isArray(v.rect)).map((v) => Math.min(v.rect[2], v.rect[3]));
  const smallest = Math.min(...sides);
  if (views.length < 2 || !sides.length || !(smallest < SMALL_VIEW_PX)) return '';
  return `Its views are small slices (about ${Math.round(smallest)} px): the 3D model gets softer than from full `
    + 'pictures. One picture per side or higher image resolution gives more detail.';
}

/**
 * The part of the chosen picture that stands for the prop in small pictures (the props list, headings):
 * its Front slice [x, y, w, h] when the chosen picture is a sheet sliced into views - a whole turnaround
 * sheet made small is several half heads - else null (all of it). The same as projects.thumb_crop.
 */
export function thumbCrop(images) {
  const front = effectiveViews(images).find((v) => v.view === 'front');
  return front && front.src === images.chosen && Array.isArray(front.rect) ? front.rect : null;
}

/**
 * What a prop's 3D model is made from: its effective views when there are some, else its chosen picture.
 * The hub keeps it as mesh.source when it makes the model (projects.mesh_source). Nothing else of the prop
 * is in it: not the words its pictures were made from, not the Images tab it is on, not the 3D settings
 * (a new seed is asked for with "Make 3D again").
 */
export function meshSource(images) {
  const views = effectiveViews(images);
  return views.length ? `views:${viewsSignature(views)}` : images?.chosen ?? null;
}

/**
 * The prop is a tileable texture: its Tileable tick is on (Images), for a model that draws such pictures. A texture
 * is no object: no stage after Images works on it (carryPlan, retopoPlan, omniBatch) - it gets no 3D model, whatever
 * it had before the tick stays. The same as projects.tileable_prop.
 */
export const tileable = (box) => box?.images?.settings?.tileable === true && box.images.settings.qwen_model !== 'flux3';

/**
 * The prop's 3D model was made from its front view alone although its views are several: Pixal3D's
 * multi-view models were not downloaded then (adapters/pixal3d.py makes it so, and says it in
 * mesh.stats.warning). Its other views stay the prop's pictures of their sides: the slots Omni-Texture and
 * 3D-Refine share show them (the hub's adapters/omnitexture.py made_from).
 */
export const frontOnly = (box) => !!box.mesh?.glb && !box.mesh.imported && box.mesh.stats?.mode === 'single'
  && effectiveViews(box.images).length >= 2 && box.mesh.source === meshSource(box.images);

/**
 * The 3D model was made from the picture (or the views) the prop has now, or is the artist's own model.
 * Only that counts (mesh.source === meshSource): choosing the same picture again, another one and then the
 * first again, or saving the same views again leaves it fresh.
 * multiview: Pixal3D's multi-view models are there now - a model made from the front view alone (frontOnly)
 * is then out of date: made again, it uses every view. The same as the hub's projects.mesh_fresh.
 */
export const meshFresh = (box, { multiview = false } = {}) => !!box.mesh?.glb
  && (!!box.mesh.imported || !box.images?.chosen || !box.mesh.source || box.mesh.source === meshSource(box.images))
  && !(multiview && frontOnly(box));

/** The prop's 3D model has a texture of its own: not one made without it (mesh.textured; projects.mesh_textured). */
export const meshTextured = (box) => box?.mesh?.textured !== false;

/**
 * The clean meshes were made from the 3D model the prop has now, with the method it is set to now (a new
 * method makes them "to do" again; the old ones stay until new ones replace them). retopo.obj is the one the
 * prop uses. The same as the hub's projects.retopo_fresh.
 */
export const retopoFresh = (box) => !!box.retopo?.obj && !box.retopo.stale
  && (!box.retopo.source || box.retopo.source === box.mesh?.glb)
  && (box.retopo.method || 'imesh') === retopoMethod(box);

/**
 * A prop's sizes (retopo.settings.sizes, the boxes on its tile): thousands of vertices (0.25 is 250), one clean mesh
 * each, at most `count` of them, each from `min` to `max` with up to `decimals` decimals. The same as
 * projects.RETOPO_MAX_SIZES, RETOPO_MIN_SIZE, RETOPO_MAX_SIZE and RETOPO_SIZE_DECIMALS (tests/test_web.py compares
 * them).
 */
export const RETOPO_SIZES = { count: 3, min: 0.1, max: 99, decimals: 2 };

/** A size as the page and the hub write it (projects.retopo_size_name): 0.25 -> "0.25k", 2 -> "2k", 12.5 -> "12.5k". */
export const retopoSizeName = (size) => `${size}k`;

/**
 * The vertices each method places, at least and at most: a size outside them is made with the nearest count. The
 * same as its adapter's (triflow.py MIN_FACES / MAX_FACES at two triangles a vertex, lato2.py MIN_VERTICES /
 * MAX_VERTICES - the latter its models' own bound -, imesh.py MIN_TARGET_VERTICES / MAX_TARGET_VERTICES).
 */
export const RETOPO_VERTICES = { triflow: [250, 99_000], lato2: [200, 10_000], imesh: [100, 100_000] };

/**
 * The vertices `method` is asked for to make a clean mesh of `size`: its own count, or the nearest the method places.
 * The same as the adapters' faces_for / vertices_for (tests/test_web.py compares them).
 */
export function retopoVertices(method, size) {
  const [least, most] = RETOPO_VERTICES[method];
  return Math.min(Math.max(Math.round(1000 * size), least), most);
}

/** The sizes the prop asks for, in the order of its boxes. */
export const retopoSizes = (box) => (Array.isArray(box?.retopo?.settings?.sizes) ? box.retopo.settings.sizes : []);

/**
 * What each box on the prop's tile holds, in its place (null: empty): retopo.settings.size_boxes while it asks for the
 * prop's sizes, else the sizes from the first box on.
 */
export function retopoBoxes(box) {
  const sizes = retopoSizes(box);
  const boxes = box?.retopo?.settings?.size_boxes;
  const asked = Array.isArray(boxes) ? [...new Set(boxes.filter((v) => typeof v === 'number'))] : null;
  const same = asked && asked.length === sizes.length && asked.every((v, i) => v === sizes[i]);
  return same ? boxes.slice(0, RETOPO_SIZES.count) : sizes;
}

/**
 * The artist emptied every box on the prop's tile: no clean mesh is made of it, it is not baked, and Export all saves
 * its detailed model (projects.retopo_skipped).
 */
export const retopoSkipped = (box) => !tileable(box) && Array.isArray(box?.retopo?.settings?.sizes)
  && box.retopo.settings.sizes.length === 0;

/** The prop's clean mesh of `size` (one of retopo.variants: {size, obj, stats}), or null. */
export const retopoVariant = (box, size) => (box?.retopo?.variants || []).find((v) => v.size === size) || null;

/** The size of the clean mesh the prop uses (retopo.obj), or null. */
export const retopoUsed = (box) => (box?.retopo?.obj
  ? (box.retopo.variants || []).find((v) => v.obj === box.retopo.obj)?.size ?? null : null);

/**
 * The prop's sizes it has no clean mesh of yet: those without a variant while its clean meshes are up to date
 * (retopoFresh), else all of them. The same as the hub's projects.retopo_missing_sizes.
 */
export function retopoMissing(box) {
  const sizes = retopoSizes(box);
  return retopoFresh(box) ? sizes.filter((size) => !retopoVariant(box, size)) : sizes;
}

/**
 * The prop uses a clean mesh the artist picked (or the one of its only size), made from the 3D model it has now:
 * it is ready for the next stage.
 */
export const retopoReady = (box) => retopoFresh(box) && !!box.retopo.accepted;

/**
 * "Retopo All"'s jobs, one per method in RETOPO_ORDER (each tool loads once for its props): [['retopo', [prop id,
 * ...], tool], ...]. A prop goes when it has a 3D model (or one on its way: then every size is made again), asks
 * for a size it has no clean mesh of yet, its method's tool can take work here and none of its retopo jobs waits or
 * runs. again: every such prop that asks for a size, made or not (its clean meshes are made anew).
 */
export function retopoPlan(boxes, deps, { again = false } = {}) {
  const todo = (b) => (again || deps.pending('mesh', b) ? retopoSizes(b) : retopoMissing(b));
  const need = boxes.filter((b) => !tileable(b) && (!!b.mesh?.glb || deps.pending('mesh', b)) && !deps.pending('retopo', b)
    && deps.open('retopo', retopoMethod(b)) && todo(b).length > 0);
  return RETOPO_ORDER.map((tool) => ['retopo', need.filter((b) => retopoMethod(b) === tool).map((b) => b.id), tool])
    .filter(([, ids]) => ids.length);
}

/**
 * The clean meshes stay with the prop while it is set to another method (retopo.kept[method]), so going back to
 * its method shows them again without making them again: only those whose every variant has fewer vertices than
 * this (their stats say how many). The same number as projects.RETOPO_KEEP_VERTICES.
 */
export const RETOPO_KEEP_VERTICES = 50_000;
// What the clean meshes are in prop.retopo: these keys move to retopo.kept[method] and back.
const RETOPO_RESULT_KEYS = ['obj', 'method', 'source', 'stale', 'accepted', 'stats', 'saved_from', 'variants'];
const NO_RETOPO = { obj: null, method: null, source: null, stale: false, accepted: false, variants: [] };

/** The clean meshes are small enough to stay with the prop while it is set to another method. */
export const retopoKeepable = (result) => !!result?.obj && (result.variants || []).length > 0
  && result.variants.every((v) => typeof v?.stats?.vertices === 'number' && v.stats.vertices < RETOPO_KEEP_VERTICES);

/**
 * prop.retopo once the prop is set to `method` (the same object when its clean meshes stay): the clean meshes
 * `method` made before (retopo.kept) are the prop's again, and the ones the prop had wait there under their own
 * method when they are small enough (retopoKeepable). Ones too big stay the prop's, "to do" again, until another
 * method's replace them. The same as the hub's projects.switch_retopo_method, which does it when the method is
 * saved (the page does it at once, so the meshes are on screen without a wait).
 */
export function retopoSwitched(retopo, method) {
  const kept = { ...(retopo?.kept && typeof retopo.kept === 'object' ? retopo.kept : {}) };
  const back = kept[method]?.obj ? kept[method] : null;
  const madeBy = retopo?.obj ? retopo.method || 'imesh' : null;
  if (madeBy === method || (!back && !retopoKeepable(retopo))) return retopo;
  const rest = Object.fromEntries(Object.entries(retopo || {}).filter(([key]) => !RETOPO_RESULT_KEYS.includes(key)));
  if (retopoKeepable(retopo)) kept[madeBy] = Object.fromEntries(RETOPO_RESULT_KEYS.filter((key) => key in retopo).map((key) => [key, retopo[key]]));
  delete kept[method];
  const out = { ...rest, ...NO_RETOPO, ...(back || {}) };
  delete out.kept;
  if (Object.keys(kept).length) out.kept = kept;
  return out;
}

// ---- Omni-Texture: the 3D model's colour texture painted anew, for the props the artist chooses ---------------

/** The artist chose the prop for Omni-Texture (omnitexture.settings.chosen: "Include" on its tile in that stage). */
export const omniChosen = (box) => box?.omnitexture?.settings?.chosen === true;

/**
 * The prop's result is its 3D model's own texture: no Omni-Texture job painted a view onto it, only the artist did -
 * by hand, or by masking a part and having that painted again. The same as the hub's projects.omnitexture_own.
 */
export const omniOwn = (box) => !!box?.omnitexture?.glb && !(box.omnitexture.views || []).length;

/**
 * The prop's Omni-Texture was made from the 3D model it has now (a new 3D model makes it stale). The same as the
 * hub's projects.omnitexture_fresh.
 */
export const omnitextureFresh = (box) => !!box?.omnitexture?.glb && !box.omnitexture.stale
  && (!box.omnitexture.source_mesh || box.omnitexture.source_mesh === box.mesh?.glb);

/** The prop has an Omni-Texture, painted by a job from the 3D model it has now. */
export const omniTextured = (box) => omnitextureFresh(box) && !omniOwn(box);

/**
 * Projection bakes the result's colours and Export all saves it: a fresh Omni-Texture of a chosen prop, or the 3D
 * model's own texture once the artist painted or repainted on it, chosen or not (projects.omnitexture_used).
 */
export const omnitextureUsed = (box) => omnitextureFresh(box) && (omniOwn(box)
  ? box.omnitexture.painted === true || (box.omnitexture.repaints || []).length > 0 : omniChosen(box));

/**
 * Which of the prop's results Export saves - its most finished, as the hub's exports.Exporter.save_all picks it: the
 * bake, else the clean mesh, else its Omni-Texture while used, else its 3D model (one of the last two when its
 * retopology is skipped). -> 'projection' | 'retopo' | 'omnitexture' | 'mesh', or null: nothing to save yet.
 */
export function finishedStage(box) {
  const skipped = retopoSkipped(box);
  if (box?.projection?.glb && !skipped) return 'projection';
  if (box?.retopo?.obj && !skipped) return 'retopo';
  if (omnitextureUsed(box)) return 'omnitexture';
  return box?.mesh?.glb ? 'mesh' : null;
}

/**
 * The detailed model a prop's bake reads: its Omni-Texture while used, else its 3D model (Retopo always reads the 3D
 * model). The same as the hub's projects.high_poly.
 */
export const highPoly = (box) => (omnitextureUsed(box) ? box.omnitexture.glb : box?.mesh?.glb ?? null);

/**
 * The Front picture the artist gave the prop, in the slot Omni-Texture and 3D-Refine share (projects.front_given), or
 * undefined.
 */
export const frontGiven = (box) => {
  const front = box?.omnitexture?.settings?.examples?.front;
  return typeof front === 'string' ? front : undefined;
};

/**
 * The prop has a Front picture for Omni-Texture to go by: its own (the one it was made from), or one the artist gave in
 * the Front slot - an imported model has only that (adapters/omnitexture.py examples_shown).
 */
export const omniFront = (box) => !!box?.images?.chosen || !!frontGiven(box);

/**
 * The props "Omni-Texture the chosen" sends: the chosen ones with a Front picture, a 3D model (or one on its way) and
 * no fresh Omni-Texture, none queued for one; again: every such chosen prop, the done ones too (painted anew).
 */
export const omniBatch = (boxes, deps, { again = false } = {}) => boxes.filter((b) => omniChosen(b) && !tileable(b)
  && omniFront(b) && !deps.pending('omnitexture', b) && (!!b.mesh?.glb || deps.pending('mesh', b))
  && (again || !omniTextured(b)));

/**
 * What a prop's tile says in the Omni-Texture stage (besides a job's own state): {state, message}. Not chosen is
 * quiet: it keeps its 3D model's texture. canRun false: Omni-Texture can't run here (no Qwen-Image 2.1).
 */
export function omniStatus(box, { canRun = true, meshComing = false } = {}) {
  if (!canRun) return { state: 'idle', message: 'Omni-Texture needs Qwen-Image 2.1 as the image generator' };
  if (!omniChosen(box)) {
    return { state: 'idle', message: omnitextureUsed(box) ? 'Not chosen: its own texture, with what you painted on it'
      : 'Not chosen: keeps its 3D model’s own texture' };
  }
  if (omniTextured(box)) return { state: 'done', message: 'Has its Omni-Texture' };
  if (!omniFront(box)) return { state: 'idle', message: 'Chosen, but it needs a Front picture: add one on the right' };
  if (box.omnitexture?.glb && !omniOwn(box)) return { state: 'stale', message: '3D model changed: Omni-Texture again' };
  if (!box.mesh?.glb) {
    return meshComing ? { state: 'waiting', message: 'Chosen · waiting for its 3D model' }
      : { state: 'idle', message: 'Chosen, but it has no 3D model yet: make one in 3D' };
  }
  return { state: 'idle', message: 'Chosen: waits for “Omni-Texture the chosen”' };
}

// A repaint's edge fade, in seams' widths: where the page's slider ends and how it steps. The hub refuses more
// (adapters/omnitexture.py MAX_FADE) and the worker works these very values out ahead (FADE_STEPS).
export const MAX_FADE = 8;
export const FADE_STEP = 0.5;

const folderOf = (path) => path.slice(0, path.lastIndexOf('/'));
const pathsOf = (list) => (Array.isArray(list) ? list.filter((v) => typeof v === 'string') : []);

/**
 * What the model an Omni-Texture shows (its `omnitexture` block's glb) is made of: {base: the result its repaints
 * lie on - the job's, or one composed again from fewer of its views (block.bases) - or null when no longer known,
 * repaints: their records, oldest first, each gone onto the model of the one before it ("under")}. The hub's
 * adapters/omnitexture.py parts_of reads the same.
 */
function madeOf(block) {
  const records = new Map((Array.isArray(block.repaints) ? block.repaints : [])
    .filter((r) => r && typeof r.glb === 'string' && typeof r.picture === 'string').map((r) => [r.glb, r]));
  const repaints = [];
  let model = block.glb;
  while (records.has(model) && repaints.length < records.size) {
    repaints.unshift(records.get(model));
    model = records.get(model).under;
  }
  return { base: typeof model === 'string' ? model : null, repaints };
}

/** The record of the result the model shown lies on, when that was made again from the job's (block.bases), or undefined. */
const baseOf = (block) => {
  const { base } = madeOf(block);
  return (Array.isArray(block.bases) ? block.bases : []).find((b) => b && b.glb === base);
};

/**
 * The painted views of the model a prop's Omni-Texture (its `omnitexture` block) shows - not those taken off it -,
 * in the order they were painted: on it, or all of them hidden (omniViewsHidden). Per view its folder holds the
 * painting, what went onto the model (with the lighting taken off) and its layer: {folder, side, picture: what
 * went onto the model, albedo: the lighting-off picture or null, layer: its share of the texture alone or null,
 * sheet: the folder of the sheet it was painted in with others (what Qwen-Image was given lies there) or null,
 * together: that sheet's sides}. Of a result composed again without some (block.bases), the picture and the layer
 * are its own. Paths are relative to the prop's folder.
 */
export function omniViews(block) {
  if (!block?.glb) return [];
  const composed = baseOf(block);
  const now = composed && new Map((Array.isArray(composed.views) ? composed.views : [])
    .filter((v) => v && typeof v.folder === 'string').map((v) => [v.folder, v]));
  const inFolder = (key) => new Map(pathsOf(block[key]).map((v) => [folderOf(v), v]));
  const projected = inFolder('projected');
  const layers = inFolder('layers');
  const sideOf = (folder) => folder.split('/').pop().replace(/^\d+-/, '').replace(/_/g, ' ');
  const sheetOf = new Map();
  for (const sheet of Array.isArray(block.sheets) ? block.sheets : []) {
    if (!sheet || typeof sheet.folder !== 'string' || !Array.isArray(sheet.views)) continue;
    const together = pathsOf(sheet.views);
    for (const v of together) sheetOf.set(v, { folder: sheet.folder, together: together.map(sideOf) });
  }
  return pathsOf(block.views).filter((v) => !now || now.has(folderOf(v))).map((v) => {
    const folder = folderOf(v);
    const own = now?.get(folder);
    return {
      folder,
      side: sideOf(folder),
      picture: (own ? own.picture : projected.get(folder)) || v,
      albedo: projected.has(folder) ? `${folder}/albedo.png` : null,
      layer: (own ? own.layer : layers.get(folder)) || null,
      sheet: sheetOf.get(folder)?.folder || null,
      together: sheetOf.get(folder)?.together || null,
    };
  });
}

/**
 * The artist hid the painted views of the model shown (the eye on one hides them all): it shows the 3D model's own
 * texture in their place, under its repaints. The hub's adapters/omnitexture.py views_hidden reads the same.
 */
export const omniViewsHidden = (block) => !!block?.glb && baseOf(block)?.hidden === true;

// How fine a prop's painted views go onto its model (projects.py OMNITEXTURE_DETAILS): as Qwen-Image paints them,
// or made larger first by a network (adapters/omnitexture_detail.py).
export const OMNI_DETAILS = ['original', 'upscaled', 'detailed'];
const OMNI_DETAIL_UNSET = 'detailed';      // (projects.py OMNITEXTURE_DETAIL)
/**
 * The detail a prop asks for, the next time it is painted (omnitexture.settings.detail): its project's, the same
 * for every prop of it (projects.py OMNITEXTURE_SHARED).
 */
export const omniDetailAsked = (box) => (OMNI_DETAILS.includes(box?.omnitexture?.settings?.detail)
  ? box.omnitexture.settings.detail : OMNI_DETAIL_UNSET);
/** Boldness: unless set, and at most (projects.OMNITEXTURE_BOLDNESS, OMNITEXTURE_BOLDEST: bolder redraws faces). */
export const OMNI_BOLDNESS = { unset: 0.25, most: 0.5 };
/** How freely "Detailed" redraws the prop's views (omnitexture.settings.detail_boldness), 0 .. OMNI_BOLDNESS.most. */
export const omniBoldness = (box) => {
  const bold = box?.omnitexture?.settings?.detail_boldness;
  return typeof bold === 'number' && Number.isFinite(bold) ? Math.min(OMNI_BOLDNESS.most, Math.max(0, bold))
    : OMNI_BOLDNESS.unset;
};
/**
 * A result and the same result with its Detail, while one of them is the model shown (no repaint on it): {kind,
 * painted: the step as painted, larger: the step after it composed from its views made larger, on: the larger one
 * is shown}, or null. The side panel's switch goes between them; Ctrl+Z does not.
 */
export function omniDetailPair(block) {
  const steps = Array.isArray(block?.steps) ? block.steps : [];
  const at = block?.glb ? steps.indexOf(block.glb) : -1;
  if (at < 0) return null;
  const detailOf = (glb) => (Array.isArray(block.bases) ? block.bases : []).find((b) => b && b.glb === glb)?.detail || null;
  const [before, shown, after] = [steps[at - 1], steps[at], steps[at + 1]];
  if (before && detailOf(shown) && !detailOf(before)) return { kind: detailOf(shown), painted: before, larger: shown, on: true };
  if (after && detailOf(after) && !detailOf(shown)) return { kind: detailOf(after), painted: shown, larger: after, on: false };
  return null;
}
/** The detail the result shown was composed with ("upscaled", "detailed"), or null: as Qwen-Image painted it. */
export const omniDetailMade = (block) => (block?.glb && baseOf(block)?.detail) || null;

/**
 * The eye on a prop's painted views (stages/omnitexture.js) is there: to hide them while the 3D model is the one they
 * were painted on (the hub puts that model's own texture in their place), to show them again always.
 */
export const omniViewsEye = (box) => omniViewsHidden(box?.omnitexture) || omnitextureFresh(box);

/**
 * The repaints the model shown holds - not those of steps taken back with Ctrl+Z, nor those taken off -, oldest
 * first: {glb: the model it made, picture, layer (or null), fade, fadable: the model it went onto is known, so the
 * hub can put it on again, hidden: the artist hid it (the eye on it) - it is in its place, and not on the model}.
 * Paths are relative to the prop's folder.
 */
export function omniRepaints(block) {
  if (!block?.glb) return [];
  return madeOf(block).repaints.map((r) => ({
    glb: r.glb,
    picture: r.picture,
    layer: typeof r.layer === 'string' ? r.layer : null,
    fade: typeof r.fade === 'number' ? r.fade : 1,
    fadable: typeof r.under === 'string',
    hidden: r.hidden === true,
  }));
}

// The step that is no model: a result taken off its prop as a whole. While it is the step shown the prop has no
// result (every rule here reads its empty `glb` so) and shows its 3D model. The hub's projects.TAKEN_OFF.
export const TAKEN_OFF = '';

/** The prop's result was taken off as a whole, and Ctrl+Z still leads back to it. */
export const omniTakenOff = (box) => box?.omnitexture?.glb === TAKEN_OFF
  && (box.omnitexture.steps || []).includes(TAKEN_OFF);

/**
 * The × on a prop's painted pictures (stages/omnitexture.js), which takes one off the model shown, and the one
 * beside their heading, which takes the result off as a whole: {views, repaints: whether theirs have one, whole,
 * waits: whether it waits now}. Offered where Ctrl+Z can bring the picture back (canRun: Omni-Texture can run here,
 * the mask marker's walk is there), never on the only view, and on a view only while the 3D model is the one the
 * views were painted on (the hub composes the result again from it); the whole of a result that has painted views.
 * It waits while an Omni-Texture job of the prop waits or runs (`job`) or its Omni-Texture is being changed
 * (`changing`: a fade, a picture hidden or taken off). No view is taken off while they are hidden.
 */
export function omniTakeOff(box, { canRun = true, job = false, changing = false } = {}) {
  const views = omniViews(box?.omnitexture).length;
  return {
    views: canRun && views > 1 && omnitextureFresh(box) && !omniViewsHidden(box.omnitexture),
    repaints: canRun,
    whole: canRun && views > 0,
    waits: !!job || !!changing,
  };
}

/**
 * The bake was made from the detailed model (highPoly) and the retopo the prop has now: a new Omni-Texture, or one
 * chosen or left out, makes it old (an older bake that names no source_mesh counts as made from it).
 */
export const bakeFresh = (box) => !!box.projection?.glb && !box.projection.stale
  && (!box.projection.source_mesh || box.projection.source_mesh === highPoly(box));

const FRESH = { mesh: meshFresh, retopo: retopoFresh, projection: bakeFresh };
// The work a call to action queues on its way down: Omni-Texture's "Retopologize" makes the 3D models that are
// missing, Retopo's "Project textures" bakes. Images' "Generate 3D" queues none: it goes down to 3D, whose own
// buttons make the models, with their texture or without (meshPlan). Omni-Texture and Retopo are in no carry: only
// their own buttons start them ("Omni-Texture the chosen", "Retopo All") - going on to a later stage never does, the
// artist who moved on meant to. A prop chosen for Omni-Texture but not painted is baked with the texture it has, and
// a job the artist did start is queued before whatever a later button adds, so the bake that follows reads its result.
const CARRIES = { mesh: 'mesh', retopo: 'mesh', projection: 'projection' };
// What a prop needs before a stage's work can be done for it, besides lacking a fresh result there: what that work
// reads, there or on its way (pending). An imported prop brings its own 3D model; Retopo reads the 3D model, never
// the Omni-Texture; a bake reads the clean mesh the prop uses, with UVs.
const READY = {
  mesh: (b) => !!b.images?.chosen,
  projection: (b, pending) => !retopoSkipped(b)
    && (pending('retopo', b) || (retopoFresh(b) && b.retopo.stats?.has_uv !== false)),
};

/**
 * The jobs that take `boxes` (props) down to the stage `upTo` ('mesh' | 'retopo' | 'projection'):
 * [[stage, [prop id, ...], tool]], or [] - the props that lack the work of the stage the carry does (CARRIES), can
 * have it (READY: objects only, never a tileable texture), and have none of it queued. pending(stage, prop): a job of that stage is queued or running for
 * the prop; open(stage, tool): that tool can take work (one that can't run on this computer queues nothing);
 * multiview: Pixal3D's multi-view models are there (meshFresh).
 */
export function carryPlan(upTo, boxes, deps) {
  const stage = CARRIES[upTo];
  const tool = STAGE_TOOLS[stage][0];
  if (!deps.open(stage, tool)) return [];
  const ids = boxes.filter((b) => !tileable(b) && READY[stage](b, deps.pending) && !FRESH[stage](b, deps)
    && !deps.pending(stage, b)).map((b) => b.id);
  return ids.length ? [[stage, ids, tool]] : [];
}

/**
 * The jobs that work on the props in the stage `stage` itself, without going on: carryPlan's work of
 * `stage` alone. [[stage, [prop id, ...], tool]], or [].
 */
export function rowPlan(stage, boxes, deps) {
  return carryPlan(stage, boxes, deps).filter(([s]) => s === stage);
}

/**
 * The job of the 3D stage's own button ("Generate 3D", with or without textures): every prop that has a picture and lacks
 * an up-to-date 3D model, as rowPlan('mesh'); `again`: every prop made from a picture, whatever model it has -
 * never the artist's own model. [[stage, [prop id, ...], tool]], or [].
 */
export function meshPlan(boxes, deps, { again = false } = {}) {
  if (!again) return rowPlan('mesh', boxes, deps);
  const tool = STAGE_TOOLS.mesh[0];
  if (!deps.open('mesh', tool)) return [];
  const ids = boxes.filter((b) => !tileable(b) && READY.mesh(b) && !b.mesh?.imported && !deps.pending('mesh', b))
    .map((b) => b.id);
  return ids.length ? [['mesh', ids, tool]] : [];
}

/**
 * The props that keep the 3D stage from going on: those that can get a 3D model there - a picture, no tileable
 * texture - and have none yet.
 */
export const meshMissing = (boxes) => boxes.filter((b) => !tileable(b) && !!b.images?.chosen && !b.mesh?.glb);

/** How many props a plan's jobs of `stage` work on. */
export const planCount = (plan, stage) => plan.reduce((n, [s, ids]) => n + (s === stage ? ids.length : 0), 0);

const props = (n) => `${n} ${n === 1 ? 'prop' : 'props'}`;
const DOES = {
  mesh: (n) => `makes the 3D model${n === 1 ? '' : 's'} of ${props(n)}`,
  retopo: (n) => `retopologizes ${props(n)}`,
  projection: (n) => `bakes ${props(n)}`,
};

/**
 * What a carry plan (carryPlan) does, in one sentence (the tooltip of a stage's own button), so the work
 * it queues before its own is never a surprise: "Makes the 3D models of 2 props first, then
 * retopologizes 3 props." '' for an empty plan. name(tool): a tool's name; with it, a stage whose jobs
 * run on several tools says their groups in order: "Retopologizes 5 props (3 with LATO.2, then 2 with
 * TriFlow)." (each tool loads once for its props).
 */
export function planSummary(plan, name = null) {
  // A stage's jobs said once (Retopo has one per method).
  const stages = [...new Set(plan.map(([stage]) => stage))];
  const groups = (stage) => {
    const jobs = plan.filter(([s, ids, tool]) => s === stage && tool && ids.length);
    if (!name || jobs.length < 2) return '';
    return ` (${jobs.map(([, ids, tool]) => `${ids.length} with ${name(tool)}`).join(', then ')})`;
  };
  const parts = stages.map((stage) => DOES[stage](planCount(plan, stage)) + groups(stage));
  if (!parts.length) return '';
  const last = parts.pop();
  const text = !parts.length ? last : `${parts.join(', ')}${parts.length === 1 ? ' first' : ''}, then ${last}`;
  return `${capital(text)}.`;
}

/** Some prop has a result of `upTo` (or one on its way), or going down there with every prop queues work. */
export function reaches(upTo, boxes, deps) {
  return boxes.some((b) => FRESH[upTo](b, deps) || deps.pending(upTo, b)) || carryPlan(upTo, boxes, deps).length > 0;
}

// ---- a stage's own button, pressed once -----------------------------------------------------------------

// What a stage's own button makes, as a prop has it (old or not): a model of the 3D generator (not the artist's own),
// a refinement, a painted Omni-Texture (not only the artist's own paint), a clean mesh, a bake.
const MADE_BY_BUTTON = {
  mesh: (b) => !!b.mesh?.glb && !b.mesh.imported,
  refine: (b) => refinedModels(b).length > 0,
  omnitexture: (b) => !!b.omnitexture?.glb && !omniOwn(b),
  retopo: (b) => !!b.retopo?.obj || !!b.retopo?.variants?.length,
  projection: (b) => !!b.projection?.glb,
};

/**
 * The stage's own button - the one for every prop at once ("Generate 3D", "3D-Refine more", "Omni-Texture the
 * chosen", "Retopo All", "Bake N props") - has been pressed in the project: its ui says so (project.ui.pressed, kept
 * from the first press on), or a prop has what that button makes, as in a project from before the record. Until then the
 * panel's button for one prop stays away: the work starts for every prop together.
 */
export const stageBegun = (stage, project) => project?.ui?.pressed?.[stage] === true
  || (project?.props || []).some((b) => !b.draft && MADE_BY_BUTTON[stage](b));

// ---- names -----------------------------------------------------------------------------------------

// The same as projects.box_name_from_prompt, _NAME_STOP_WORDS and _QUALITY_TAGS (code/tests/test_web.py
// compares them).
const STOP_WORDS = new Set(['with', 'on', 'in', 'for', 'and', 'at', 'from', 'made', 'that', 'wearing', 'holding',
  'against', 'under', 'over', 'by', 'of']);
const QUALITY_TAGS = new Set(['masterpiece', 'best quality', 'high quality', 'highest quality', 'top quality',
  'ultra detailed', 'highly detailed', 'detailed', 'highres', 'absurdres', '4k', '8k', 'hd', 'uhd', 'hdr',
  'photorealistic', 'realistic', '3d', '3d render', 'render', 'game asset', 'concept art', 'white background',
  'simple background']);
const capital = (text) => text.charAt(0).toUpperCase() + text.slice(1);

/**
 * The name the hub gives a new prop without one: the first words of the prompt that name a thing.
 * "a wooden barrel with iron bands, game asset" -> "Wooden barrel";
 * "masterpiece, best quality, (wooden barrel:1.3)" -> "Wooden barrel"; "" when no part does.
 */
export function nameFromPrompt(prompt) {
  const text = String(prompt || '')
    .replace(/<[^>]*>/g, ' ')                           // <lora:name:0.8>
    .replace(/:\s*-?\d+(?:\.\d+)?|[()[\]{}]/g, ' ');    // (words:1.2)
  for (const part of text.split(/[,.;!?|\n]/)) {
    const words = part.split(/\s+/).filter(Boolean);
    while (words.length && /^(a|an|the)$/i.test(words[0])) words.shift();
    if (!words.length || QUALITY_TAGS.has(words.join(' ').toLowerCase())) continue;
    const cut = words.findIndex((w, i) => i && STOP_WORDS.has(w.toLowerCase()));
    return capital(words.slice(0, Math.min(cut < 0 ? words.length : cut, 4)).join(' ').slice(0, 40).trim());
  }
  return '';
}
