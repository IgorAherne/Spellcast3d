// The 3D viewer's lights in "All" without a GPU (viewer3d.js; three.js objects need no renderer): four far lights
// start a quarter turn apart round the model and go round it on two great circles at right angles to each other
// (neither round the equator), each shining from its dot - at a distance tied to the model's size - toward the
// model's middle, as strongly whatever the model's size; they never bunch up, pass near every side of the model in
// a turn, are the same for a seed, and their glows are never picked by a ray. Then the viewer itself, on
// models already in its cache: a model shown in another's place keeps the camera, and a model that has left the
// screen leaves the graphics card a little later. A GLB's blended material writes depth (its clear texels none);
// its opaque and cut-out ones stay as GLTFLoader makes them.
//   node --test code/tests/web/viewer3d.test.mjs
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { after, test } from 'node:test';

// The page's import map (index.html), for Node.
const STATIC = new URL('../../spellcast/static/', import.meta.url);
registerHooks({
  resolve(specifier, context, next) {
    if (specifier === 'three') return { url: new URL('vendor/three/build/three.module.js', STATIC).href, shortCircuit: true };
    if (specifier.startsWith('three/addons/')) {
      return { url: new URL(`vendor/three/examples/jsm/${specifier.slice('three/addons/'.length)}`, STATIC).href, shortCircuit: true };
    }
    return next(specifier, context);
  },
});
const THREE = await import('three');
const { LENS_REACH, LensCamera, OrbitLights, blendWithDepth, orbitPaths, orbitPlace, surfaceCloud } = await import(new URL('js/viewer3d.js', STATIC));
const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
const { depthRow, lineOfSight } = await import(new URL('js/paint3d.js', STATIC));
const { setMotionPref } = await import(new URL('js/shell/anim.js', STATIC));

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const length = (v) => Math.hypot(...v);
const degrees = (a, b) => (Math.acos(Math.max(-1, Math.min(1, dot(a, b) / (length(a) * length(b))))) * 180) / Math.PI;
const near = (a, b, eps = 1e-9) => Math.abs(a - b) < eps;

const STEPS = 720;   // places looked at in one turn
const turn = (fn) => { for (let s = 0; s < STEPS; s++) fn((s / STEPS) * Math.PI * 2); };

test('the lights start evenly spread: four, each a quarter turn from two of the others and opposite the third', () => {
  const paths = orbitPaths();
  assert.equal(paths.length, 4);
  for (const { start } of paths) {
    assert.ok(near(length(start), 1));
    const angles = paths.map((p) => degrees(start, p.start)).sort((a, b) => a - b);
    assert.deepEqual(angles.map((a) => Math.round(a)), [0, 90, 90, 180]);
  }
});

test('each goes round a great circle: always as far from the centre, back where it began after a turn', () => {
  for (const path of orbitPaths()) {
    assert.ok(near(length(path.travel), 1) && near(dot(path.start, path.travel), 0), 'it sets off at right angles');
    turn((a) => assert.ok(near(length(orbitPlace(path, a)), 1)));
    orbitPlace(path, Math.PI * 2).forEach((v, i) => assert.ok(near(v, path.start[i])));
  }
});

test('two circles at right angles to each other, neither the equator: one goes over the top and under the bottom, the other past both sides', () => {
  const axes = orbitPaths().map(({ start, travel }) => cross(start, travel));
  const circles = axes.filter((a, i) => axes.findIndex((b) => near(Math.abs(dot(a, b)), 1)) === i);
  assert.equal(circles.length, 2, 'two lights to a circle');
  assert.ok(near(dot(circles[0], circles[1]), 0));
  for (const axis of circles) assert.ok(Math.abs(axis[1]) < 0.75, `a circle leans ${degrees(axis, [0, 1, 0]).toFixed(0)} degrees`);
  let top = -1;
  let bottom = 1;
  let level = 0;       // how far out to a side a light gets while it is level with the model's middle
  for (const path of orbitPaths()) {
    turn((a) => {
      const [x, y, z] = orbitPlace(path, a);
      top = Math.max(top, y);
      bottom = Math.min(bottom, y);
      if (Math.abs(y) < 1e-9) level = Math.max(level, Math.hypot(x, z));
    });
  }
  assert.ok(top > 0.999 && bottom < -0.999 && level > 0.999);
});

test('they never bunch up: no two lights closer than 60 degrees at any moment of a turn', () => {
  for (const seed of [1, 2, 3, 42]) {
    const paths = orbitPaths(seed);
    let closest = 180;
    turn((a) => {
      const places = paths.map((p) => orbitPlace(p, a));
      for (let i = 0; i < places.length; i++) for (let j = i + 1; j < places.length; j++) closest = Math.min(closest, degrees(places[i], places[j]));
    });
    assert.ok(closest > 59.9, `seed ${seed}: ${closest.toFixed(1)} degrees`);
  }
});

test('in a turn a light passes within 46 degrees of every side of the model, its top and bottom too', () => {
  const paths = orbitPaths();
  const sides = Array.from({ length: 400 }, (_, i) => {   // a Fibonacci sphere of directions
    const y = 1 - (2 * i + 1) / 400;
    const r = Math.sqrt(1 - y * y);
    const phi = i * Math.PI * (3 - Math.sqrt(5));
    return [Math.cos(phi) * r, y, Math.sin(phi) * r];
  });
  const nearest = sides.map(() => 180);
  turn((a) => {
    const places = paths.map((p) => orbitPlace(p, a));
    sides.forEach((side, k) => { for (const place of places) nearest[k] = Math.min(nearest[k], degrees(side, place)); });
  });
  assert.ok(Math.max(...nearest) < 46, `${Math.max(...nearest).toFixed(1)} degrees`);
});

test('the same seed gives the same paths, other seeds other ones', () => {
  assert.deepEqual(orbitPaths(7), orbitPaths(7));
  assert.deepEqual(orbitPaths(), orbitPaths());
  assert.notDeepEqual(orbitPaths(1), orbitPaths(2));
});

/** A scene with a box of `size` at `at`, and the lights fitted round it. */
function boxScene(size, at = [0, 0, 0]) {
  const scene = new THREE.Scene();
  const box = new THREE.Mesh(new THREE.BoxGeometry(size, size, size), new THREE.MeshStandardMaterial());
  box.position.fromArray(at);
  scene.add(box);
  const lights = new OrbitLights(scene);
  lights.fit(box);
  return { scene, box, lights, centre: new THREE.Vector3().fromArray(at) };
}

test('the lights go round the model at the same multiple of its radius, whatever its size and place', () => {
  const ratios = [];
  for (const [size, at] of [[2, [0, 0, 0]], [40, [5, -3, 12]]]) {
    const { lights, centre } = boxScene(size, at);
    const radius = (size * Math.sqrt(3)) / 2;   // half the box's diagonal
    for (let step = 0; step < 50; step++) {
      for (const light of lights.lights) ratios.push(light.position.distanceTo(centre) / radius);
      lights.turn(0.37);
    }
  }
  assert.ok(ratios.every((r) => near(r, ratios[0], 1e-6)), 'one distance for every light, size and moment');
  assert.ok(ratios[0] > 1.2, 'outside the model');
});

test('dark and without glows until lit; lit, each shines from its dot toward the model\'s middle, the two of a pair unlike, every model lit alike', () => {
  const { scene, lights } = boxScene(2);
  assert.equal(lights.lights.length, 4);
  assert.ok(lights.lights.every((l) => l.isDirectionalLight && l.intensity === 0 && !l.castShadow));
  assert.ok(lights.glows.every((g) => !g.visible));
  lights.light(true);
  const strong = lights.lights[0].intensity;
  // Opposite lights of one strength would cancel each other's shading out: one of each pair is twice the other.
  assert.deepEqual(lights.lights.map((l) => Math.round((l.intensity / strong) * 100) / 100), [1, 0.5, 1, 0.5]);
  for (const k of [0, 2]) {
    assert.ok(lights.lights[k].position.clone().add(lights.lights[k + 1].position).length() < 1e-9, 'a pair: opposite each other');
  }
  assert.ok(lights.glows.every((g, i) => g.visible && g.parent === lights.lights[i]), 'each dot flies where its light shines from');
  // A far light: it shines along the line from its dot through the model's middle (three.js: from its place to
  // its target, which must be in the scene to be followed), wherever the dot is on its way and however the artist
  // turned the lights.
  const shinesAtTheMiddle = ({ lights: all, centre }) => all.lights.every((l) => l.target.parent && l.target.position.distanceTo(centre) < 1e-9
    && l.position.distanceTo(centre) > 1e-3);
  assert.ok(lights.lights.every((l) => l.target.parent === scene));
  // A model ten times the size, and one standing elsewhere: lit as brightly (a far light does not fade with
  // distance), each light still aimed at that model's own middle.
  const big = boxScene(20, [5, -3, 12]);
  big.lights.light(true);
  big.lights.turn(1.3);
  big.lights.turned.setFromAxisAngle(new THREE.Vector3(0, 1, 0), 0.6);
  big.lights.place();
  assert.deepEqual(big.lights.lights.map((l) => l.intensity), lights.lights.map((l) => l.intensity));
  assert.ok(shinesAtTheMiddle(big) && shinesAtTheMiddle({ lights, centre: new THREE.Vector3() }));
  lights.light(false);
  assert.ok(lights.lights.every((l) => l.intensity === 0) && lights.glows.every((g) => !g.visible));
  // Fitted to another model while lit, they keep shining as they did, at that model.
  const small = boxScene(2, [1, 1, 1]);
  big.lights.fit(small.box);
  assert.ok(near(big.lights.lights[0].intensity, strong, 1e-12) && shinesAtTheMiddle({ lights: big.lights, centre: small.centre }));
});

test('a ray through a glow finds the model, never the glow; a glow near the camera stays a dot', () => {
  const { scene, box, lights } = boxScene(2);
  lights.light(true);
  const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 100);
  camera.position.set(0, 0, 8);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  scene.updateMatrixWorld(true);
  const ray = new THREE.Raycaster();
  ray.camera = camera;
  for (const light of lights.lights) {
    ray.set(camera.position, light.position.clone().sub(camera.position).normalize());
    for (const hit of ray.intersectObject(scene, true)) assert.equal(hit.object, box);
  }
  lights.faceCamera(camera);
  const far = lights.glows.map((g) => g.scale.x);
  assert.ok(far.every((s) => s > 0 && near(s, far[0])), 'far off, all one size, tied to the model');
  camera.position.copy(lights.lights[0].position).add(new THREE.Vector3(0, 0, 0.01));
  lights.faceCamera(camera);
  assert.ok(lights.glows[0].scale.x < far[0] / 10, 'close by, a dot');
});

// ---- the shared viewer itself, with stand-ins for what needs a graphics card -----------------------------------

const { viewer } = await import(new URL('js/viewer3d.js', STATIC));

/** The viewer with a camera and controls but no renderer, and `urls` (two: all its cache keeps) in it as models. */
function rig(urls) {
  Object.assign(viewer, {
    renderer: {}, root: new THREE.Group(), orbit: new OrbitLights(new THREE.Scene()), current: null, place: null,
    scene: { userData: { key: {}, rim: {}, ground: [{}, {}], ambient: {}, fill: {} } },
    camera: new THREE.PerspectiveCamera(32, 1, 0.01, 1000),
    controls: { target: new THREE.Vector3(), enabled: true, update() {} },
  });
  viewer.cache.clear();
  forgetTimers();
  viewer.offloaded = [];
  for (const [i, url] of urls.entries()) {
    const box = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), new THREE.MeshStandardMaterial());
    box.geometry.translate(3 + i, 1, 0);           // (frame() moves each to the origin: a place of its own)
    const pivot = new THREE.Group().add(box);
    pivot.userData.views = { setExtraMaps() {}, apply() {}, setWire() {}, dispose() {}, edges: null,
      offload: () => viewer.offloaded.push(url) };
    viewer.cache.set(url, pivot);
  }
}
/** The timers that would take the rig's models off the card: dropped (a test's own clock, or none, runs them). */
function forgetTimers() {
  for (const timer of viewer.leaving.values()) clearTimeout(timer);
  viewer.leaving.clear();
}
after(forgetTimers);
const modelAt = () => viewer.current.children[0].position.toArray();

test('a model shown with keepView stands where the last one stood and the camera stays - the one on screen staying there until it is loaded', async () => {
  rig(['a.glb', 'b.glb']);
  assert.equal(await viewer.show('a.glb', 'glb'), true);
  const place = modelAt();
  viewer.camera.position.set(1, 2, 3);               // the artist goes round it
  const camera = viewer.camera.position.toArray();
  assert.equal(await viewer.show('b.glb', 'glb', { keepView: true }), true);
  assert.deepEqual([modelAt(), viewer.camera.position.toArray()], [place, camera]);
  // A model not in the cache is asked for, and another before it is there: a job's end does this (the old result
  // under its new address, then the new result). The model on screen stays there meanwhile.
  const superseded = viewer.show('not-loaded.glb', 'glb', { keepView: true });
  assert.equal(viewer.current, viewer.cache.get('b.glb'), 'the model on screen stays while the next one loads');
  assert.equal(await viewer.show('a.glb', 'glb', { keepView: true }), true);
  assert.deepEqual([modelAt(), viewer.camera.position.toArray()], [place, camera]);
  assert.equal(await superseded, false);
  // Another object's model (no keepView) takes the one on screen off while it loads; a model shown with keepView
  // after it still stands where that one stood.
  const other = viewer.show('not-loaded.glb', 'glb');
  assert.equal(viewer.current, null, 'nothing on screen while it loads');
  assert.equal(await viewer.show('b.glb', 'glb', { keepView: true }), true);
  assert.deepEqual([modelAt(), viewer.camera.position.toArray()], [place, camera]);
  assert.equal(await other, false);
  // Without keepView a model is framed anew.
  assert.equal(await viewer.show('a.glb', 'glb'), true);
  assert.notDeepEqual(viewer.camera.position.toArray(), camera);
});

test('a model that has left the screen leaves the graphics card five seconds later, unless it is back by then', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  rig(['a.glb', 'b.glb']);
  viewer.container = {};                                    // the viewer is in a pane
  await viewer.show('a.glb', 'glb');
  await viewer.show('b.glb', 'glb', { keepView: true });    // a.glb leaves the screen ...
  t.mock.timers.tick(4999);
  await viewer.show('a.glb', 'glb', { keepView: true });    // ... and is back in time (two models compared); b.glb left
  t.mock.timers.tick(4999);
  assert.deepEqual(viewer.offloaded, [], 'a model back in time keeps its pictures on the card');
  t.mock.timers.tick(1);
  assert.deepEqual(viewer.offloaded, ['b.glb'], 'the one that stayed away is taken off');
  t.mock.timers.tick(60_000);
  assert.deepEqual(viewer.offloaded, ['b.glb'], 'the model on screen stays on the card');
  // The viewer in no pane (another stage without a model, a job at work): the model it showed leaves the card too.
  viewer.container = null;
  viewer.offloadLater();
  t.mock.timers.tick(4999);
  assert.equal(viewer.offloaded.includes('a.glb'), false);
  t.mock.timers.tick(1);
  assert.equal(viewer.offloaded.includes('a.glb'), true);
  // Back in a pane, on screen again before the time is up: it stays.
  viewer.offloaded.length = 0;
  viewer.offloadLater();
  viewer.container = {};
  await viewer.show('a.glb', 'glb', { keepView: true });
  t.mock.timers.tick(5000);
  assert.equal(viewer.offloaded.includes('a.glb'), false);
  viewer.container = null;
});

test('the camera\'s lens: its perspective turned down and inside out about the point orbited, what lies there keeping its place', () => {
  const camera = new LensCamera(32, 1.5, 0.1, 100);
  camera.position.set(0, 0, 4);                      // looks down -z at the origin, the point it turns about
  camera.updateMatrixWorld();
  const half = Math.tan(THREE.MathUtils.degToRad(16));
  const at = (x, y, z) => new THREE.Vector3(x, y, z).project(camera);
  const close = (a, b) => near(a, b, 1e-6);
  assert.deepEqual(camera.lens(), { tan: half, wide: 0, far: 100 });
  camera.zoom = 2;
  assert.ok(close(camera.lens().tan, half / 2), 'zoomed in twice, it spans half the angle');
  camera.zoom = 1;
  const usual = at(1, 0.5, 0);
  const usualBehind = at(1, 0.5, -1);
  // None: what lies at the origin's depth stays where it was, and depth no longer moves anything.
  camera.perspective = 0;
  camera.updateMatrixWorld();
  assert.ok(close(camera.lens().tan, 0) && close(camera.lens().wide, half * 4));
  assert.ok(close(at(1, 0.5, 0).x, usual.x) && close(at(1, 0.5, 0).y, usual.y));
  assert.ok(close(at(1, 0.5, -1).x, at(1, 0.5, 1).x));
  // Inverse: the farther, the larger; nothing shows deeper than LENS_REACH of the way to where the lines meet.
  camera.perspective = -1;
  camera.updateMatrixWorld();
  const { tan, wide, far } = camera.lens();
  assert.ok(close(tan, -half) && close(wide, half * 8) && close(far, LENS_REACH * 8));
  assert.ok(close(at(1, 0.5, 0).x, usual.x) && close(at(1, 0.5, 0).y, usual.y));
  assert.ok(at(1, 0.5, -1).x > at(1, 0.5, 0).x && at(1, 0.5, 0).x > at(1, 0.5, 1).x);
  const behind = at(1, 0.5, -1);                     // depth 5: half the picture's height there is wide + tan * 5
  assert.ok(close(behind.x, 1 / (1.5 * (wide + tan * 5))) && close(behind.y, 0.5 / (wide + tan * 5)));
  assert.ok(close(at(0, 0, 4 - 0.1).z, -1) && close(at(0, 0, 4 - far).z, 1) && at(0, 0, 1).z < at(0, 0, 0).z);
  // A place in the picture is one straight line of sight, and they all meet at depth wide / -tan = 8.
  const from = new THREE.Vector3(0.5, -0.5, -1).unproject(camera);
  const along = new THREE.Vector3(0.5, -0.5, 1).unproject(camera).sub(from);
  const meet = from.clone().addScaledVector(along, (4 - 8 - from.z) / along.z);
  assert.ok(close(meet.x, 0) && close(meet.y, 0));
  assert.ok(close(new THREE.Vector3(0.5, -0.5, 0).unproject(camera).sub(from).normalize().dot(along.clone().normalize()), 1));
  // The viewer sets it, and sets it back.
  rig(['a.glb', 'b.glb']);
  viewer.camera = camera;
  viewer.dirty = false;
  viewer.setPerspective(1);
  assert.ok(viewer.dirty && close(at(1, 0.5, -1).x, usualBehind.x) && close(at(1, 0.5, 0).x, usual.x));
});

test('an inverse lens bends as far as asked, whatever of the model that leaves undrawn: nothing shows deeper than its reach', () => {
  const camera = new LensCamera(32, 1.5, 0.1, 100);
  camera.position.set(0, 0, 4);                      // 4 from the point it turns about
  const half = Math.tan(THREE.MathUtils.degToRad(16));
  const reach = (focus, asked) => LENS_REACH * focus * (1 - 1 / asked);      // (of the way to where its lines of sight meet)
  for (const asked of [-1, -3, -7]) {
    camera.perspective = asked;
    camera.updateMatrixWorld();
    const { tan, wide, far } = camera.lens();
    assert.ok(near(tan, asked * half) && near(wide + tan * 4, half * 4), `${asked}: as asked, what lies at the depth it turns about keeping its size`);
    assert.ok(near(far, reach(4, asked)), `${asked}: ${far}`);
    assert.ok(near(new THREE.Vector3(0, 0, 4 - far).project(camera).z, 1, 1e-6), 'what lies that deep is the last thing drawn');
    assert.ok(new THREE.Vector3(0, 0, 4 - far - 0.1).project(camera).z > 1, 'a part of the model deeper is cut off');
  }
  // Turned about a nearer depth, it shows less deep still.
  camera.lead = 2;
  assert.ok(near(camera.lens().far, reach(2, -7)));
});

test('the surface of a model as a cloud of points: each on it, every part of it near one of them, a few for many triangles, in its own space', () => {
  const model = new THREE.Group();
  const box = new THREE.Mesh(new THREE.BoxGeometry(2, 1, 0.5));      // (twelve triangles, each far longer than a cell)
  box.position.set(0.5, 0, 0);
  box.rotation.z = 0.3;
  model.add(box);
  model.position.set(10, -3, 2);                     // where the model stands and how large does not count
  model.scale.setScalar(2);
  const { points, step } = surfaceCloud(model, 16);
  box.updateMatrix();
  const toBox = box.matrix.clone().invert();
  const cloud = [];
  for (let i = 0; i < points.length; i += 3) cloud.push(new THREE.Vector3(points[i], points[i + 1], points[i + 2]));
  assert.ok(cloud.length > 100 && cloud.length < 16 ** 3 / 2);
  assert.ok(step > 0.12 && step < 0.15, `a cell's side: ${step}`);
  // Every point of the cloud lies on the box - the middle of the surface's own points in a cell: at an edge, where
  // two faces meet in one cell, within that cell of them - ...
  const sides = new THREE.Vector3(1, 0.5, 0.25);
  for (const p of cloud) {
    const q = p.clone().applyMatrix4(toBox);
    const outside = Math.max(Math.abs(q.x) - sides.x, Math.abs(q.y) - sides.y, Math.abs(q.z) - sides.z);
    assert.ok(outside <= 1e-6 && outside >= -step, `a point ${outside} off the surface`);
  }
  // ... and every place on the surface near a point of the cloud: the middles of its faces too, far from any corner.
  for (let u = -1; u <= 1; u += 0.25) {
    for (let v = -1; v <= 1; v += 0.25) {
      for (const at of [[u, v * 0.5, 0.25], [u, v * 0.5, -0.25], [u, 0.5, v * 0.25], [1, u * 0.5, v * 0.25]]) {
        const place = new THREE.Vector3(...at).applyMatrix4(box.matrix);
        assert.ok(Math.min(...cloud.map((p) => p.distanceTo(place))) <= step * 2, 'a place on the surface far from every point');
      }
    }
  }
  // A fine mesh: far fewer points than it has corners.
  const ball = new THREE.Mesh(new THREE.SphereGeometry(1, 96, 64));
  assert.ok(surfaceCloud(ball, 16).points.length / 3 < ball.geometry.getAttribute('position').count / 4);
  assert.deepEqual(surfaceCloud(new THREE.Group(), 16), { points: new Float32Array(0), step: 0 });
});

/** A body a unit a side round the origin with a nose on its front (+z) side, in a viewer of its own with `camera`. */
function nosed(camera) {
  const body = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1));
  const nose = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.2, 0.3));
  nose.position.z = 0.65;                            // its tip at z 0.8, the body's front at 0.5
  const model = new THREE.Group().add(body, nose);
  const v = Object.assign(Object.create(Object.getPrototypeOf(viewer)), {
    camera, current: new THREE.Group().add(model), dirty: false, focusedAt: null, focusing: false,
    focusRead: { view: new THREE.Matrix4(), ahead: 0 }, controls: { update() {} },
  });
  v.current.updateMatrixWorld(true);
  return { v, model };
}

test('where the artist looks: the surface in the middle of the picture, a nearer part beside it not taken for it', () => {
  const camera = new LensCamera(32, 1, 0.1, 100);
  const { v, model } = nosed(camera);
  const aheadFrom = (x, y, z, turned = 0) => {
    camera.position.set(x, y, z);
    camera.rotation.y = turned;
    camera.updateMatrixWorld();
    return v.focusAhead();
  };
  const about = (a, b) => near(a, b, 0.02);          // (the surface is known a hundredth of the model apart)
  assert.ok(about(aheadFrom(0, 0, 4), 3.2), `the nose's tip: ${aheadFrom(0, 0, 4)}`);
  assert.ok(about(aheadFrom(0.3, 0, 4), 3.5), `the body beside the nose, though the nose is nearer: ${aheadFrom(0.3, 0, 4)}`);
  assert.ok(about(aheadFrom(-0.3, 0.3, 4), 3.5));
  assert.ok(about(aheadFrom(4, 0, 0, Math.PI / 2), 3.5), 'from the side: that side');
  // Nothing in the middle of the picture: the part nearest to it, the body's corner edge and what lies just round it.
  assert.ok(near(aheadFrom(2, 0, 4), 3.5, 0.05), `${aheadFrom(2, 0, 4)}`);
  assert.equal(aheadFrom(0, 0, 4, Math.PI), 0, 'the model behind the camera: nothing is looked at');
  // Where the model stands and how large it is does not count.
  model.scale.setScalar(3);
  model.position.set(5, 0, 0);
  v.current.updateMatrixWorld(true);
  assert.ok(near(aheadFrom(5, 0, 12), 9.6, 0.06));
  assert.equal(Object.getPrototypeOf(viewer).focusAhead.call({ current: null }), 0, 'no model: nothing');
});

test('a bent lens turns about the surface looked at, which keeps its size: there at once for a model just shown, gliding as the view passes to another part', (t) => {
  globalThis.document ??= { documentElement: { dataset: {} } };
  t.after(() => setMotionPref('full'));
  setMotionPref('full');
  const camera = new LensCamera(32, 1, 0.1, 100);
  camera.position.set(0, 0, 4);                      // orbits the origin, the body's middle
  const { v } = nosed(camera);
  const shows = (x, y, z) => new THREE.Vector3(x, y, z).project(camera).x;
  camera.updateMatrixWorld();
  const tip = shows(0.1, 0, 0.8);
  const back = shows(0.5, 0, -0.5);
  // As a camera sees: no focus to keep.
  v.refocus(0);
  assert.deepEqual([camera.lead, v.dirty, v.focusedAt], [0, false, null]);
  // Bent: the lens turns about the nose's tip, 0.8 before the point orbited, at once.
  camera.perspective = -1;
  v.refocus(1000);
  assert.ok(near(camera.lead, 0.8, 0.02) && near(camera.focusAt(), 3.2, 0.02) && v.dirty && !v.focusing, `${camera.lead}`);
  assert.ok(near(shows(0.1, 0, 0.8), tip, tip * 0.02), 'the tip looked at shows as large as through the camera');
  assert.ok(shows(0.5, 0, -0.5) > back * 1.5, 'what lies behind it larger');
  // Nothing moves: nothing is asked of the frames.
  v.dirty = false;
  v.refocus(5000);
  assert.deepEqual([v.dirty, v.focusing], [false, false]);
  // The view passes to the body beside the nose, 0.5 before the point orbited: the focus goes there in time ...
  camera.position.x = 0.3;
  camera.about.x = 0.3;
  v.dirty = true;
  v.refocus(5150);
  const part = (0.8 - camera.lead) / 0.3;
  assert.ok(near(part, 1 - Math.exp(-1), 0.08) && v.focusing, `${part} of the way after its time`);
  v.dirty = false;
  v.refocus(5300);
  assert.ok(camera.lead < 0.8 - 0.3 * 0.8 && v.dirty && v.focusing, 'it goes on with nothing else moving, and asks for the frame');
  v.refocus(9000);
  assert.ok(near(camera.lead, 0.5, 0.02) && !v.focusing);
  // A brush redraws the picture without the view moving: where the surface lies is not read again.
  const read = v.focusAhead;
  v.focusAhead = () => assert.fail('read although the view did not move');
  v.dirty = true;
  v.refocus(9008);
  v.focusAhead = read;
  // A stroke begun while the focus is on its way: the view holds still, the focus put where it was going - the
  // stroke takes the camera once, and the picture must not go on moving under it.
  camera.position.x = 0;
  camera.about.x = 0;
  v.dirty = true;
  v.refocus(9010);
  v.refocus(9026);
  assert.ok(v.focusing && camera.lead < 0.75, 'on its way back to the nose');
  v.holdStill();
  const held = camera.projectionMatrix.clone();
  assert.ok(near(camera.lead, 0.8, 0.02) && !v.focusing);
  v.dirty = true;
  v.refocus(9042);
  v.refocus(9500);
  assert.ok(camera.projectionMatrix.equals(held), 'the picture stays as the stroke took it');
  camera.position.x = 0.3;
  camera.about.x = 0.3;
  v.dirty = true;
  v.refocus(9600);
  v.refocus(12000);
  assert.ok(near(camera.lead, 0.5, 0.02) && !v.focusing);
  // ... moving in and out changes nothing of it ...
  const lead = camera.lead;
  camera.position.z = 2;
  v.dirty = true;
  v.refocus(9016);
  assert.ok(near(camera.lead, lead, 1e-3) && near(camera.focusAt(), 1.5, 0.02));
  camera.position.z = 0.55;                          // (at the surface: the lens never turns about the camera's own plane)
  camera.lead = 0.5;
  assert.equal(camera.focusAt(), 0.2);
  // ... and with "Reduced" animations, or another model shown, it is there at once.
  camera.position.set(0, 0, 4);
  camera.about.x = 0;
  setMotionPref('reduced');
  v.dirty = true;
  v.refocus(9032);
  assert.ok(near(camera.lead, 0.8, 0.02) && !v.focusing);
  setMotionPref('full');
  camera.position.x = 0.3;
  camera.about.x = 0.3;
  v.focusedAt = null;
  v.refocus(9048);
  assert.ok(near(camera.lead, 0.5, 0.02) && !v.focusing);
  // Set back to a camera's own: the next bend starts anew.
  camera.perspective = 1;
  v.refocus(9064);
  assert.equal(v.focusedAt, null);
});

test('the painter reads the camera through its lens: a pointer\'s line of sight, and how deep a point lies', () => {
  const camera = new LensCamera(32, 1.5, 0.1, 100);
  camera.position.set(1, 2, 4);
  camera.lookAt(0, 0, 0);                            // the point it turns about
  const close = (a, b) => near(a, b, 1e-6);
  for (const perspective of [1, 0, -2]) {
    camera.perspective = perspective;
    camera.updateMatrixWorld();
    const forward = camera.getWorldDirection(new THREE.Vector3());
    const deep = (point) => point.clone().sub(camera.position).dot(forward);
    for (const point of [new THREE.Vector3(0.4, -0.3, 0.2), new THREE.Vector3(-0.6, 0.5, -0.4)]) {
      assert.ok(close(depthRow(camera).dot(new THREE.Vector4(point.x, point.y, point.z, 1)), deep(point)), perspective);
      const seen = point.clone().project(camera);
      const { origin, direction, far } = lineOfSight(camera, seen.x, seen.y);
      const to = point.clone().sub(origin);
      assert.ok(close(direction.length(), 1) && close(to.clone().cross(direction).length(), 0), 'it runs through the point');
      assert.ok(close(deep(origin), camera.near) && to.dot(direction) > 0 && to.dot(direction) < far);
    }
    // It ends where the camera stops seeing: its far plane, or an inverse lens's reach before that.
    const { origin, direction, far } = lineOfSight(camera, 0.3, -0.2);
    assert.ok(close(deep(origin.addScaledVector(direction, far)), camera.lens().far), perspective);
  }
  assert.ok(camera.lens().far < 10, 'the inverse lens sees less deep than the camera\'s far plane');
});

test('"All" in Export is lit by two lights shining down that hold still; elsewhere by the lights going round', () => {
  const lights = { key: {}, rim: {}, ground: [{}, {}], ambient: {}, fill: {} };
  const shown = [];
  const v = Object.assign(Object.create(Object.getPrototypeOf(viewer)), {
    scene: { userData: lights }, orbit: { light: (on) => shown.push(on) }, grounded: false, lit: false,
  });
  v.orbitLight(true);
  assert.deepEqual([v.orbiting, shown.at(-1), lights.ground.map((l) => l.intensity), lights.key.intensity], [true, true, [0, 0], 0]);
  v.setGroundLights(true);
  assert.deepEqual([v.orbiting, shown.at(-1), lights.ground.every((l) => l.intensity > 0), lights.key.intensity], [false, false, true, 0],
    'the same view, now under the lights from above');
  // "All" has a white light from everywhere besides, a fifth of a surface's colour, under either kind of lights.
  assert.ok(Math.abs(lights.fill.intensity / Math.PI - 0.2) < 1e-9);
  v.orbitLight(false);
  assert.deepEqual([lights.ground.map((l) => l.intensity), lights.key.intensity > 0, lights.fill.intensity], [[0, 0], true, 0],
    'a map view: the studio');
  v.orbitLight(true);
  assert.ok(lights.fill.intensity > 0);
  v.orbitLight(false);
  v.orbitLight(true);
  v.setGroundLights(false);
  assert.deepEqual([v.orbiting, shown.at(-1), lights.ground.map((l) => l.intensity)], [true, true, [0, 0]]);
});

test('the artist turns the lights by hand: what lights the side facing the camera goes with the pointer, wherever the camera looks from', () => {
  const stand = (eye) => {
    const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 1000);
    camera.position.fromArray(eye);
    camera.lookAt(0, 0, 0);
    const lights = { key: new THREE.DirectionalLight(), rim: new THREE.DirectionalLight() };
    const orbit = new OrbitLights(new THREE.Scene());
    const scene = { userData: lights, environmentRotation: new THREE.Euler(1, 2, 3) };
    const v = Object.assign(Object.create(Object.getPrototypeOf(viewer)), { scene, orbit, camera, lightTurn: orbit.turned, dirty: false });
    v.setLightTurn(null);
    assert.ok(scene.environmentRotation.toArray().slice(0, 3).every((angle) => angle === 0), 'the environment as it was made');
    return { v, camera, scene, all: [lights.key, lights.rim, ...orbit.lights] };
  };
  const places = (all) => all.map((light) => light.position.clone());
  for (const eye of [[0, 0, 5], [5, 0, 0], [-3, 2, -4], [0.5, 6, 1]]) {
    const right = new THREE.Vector3(1, 0, 0), up = new THREE.Vector3(0, 1, 0), toCamera = new THREE.Vector3(...eye).normalize();
    for (const [dx, dy] of [[100, 0], [0, 100], [-40, 25]]) {
      const { v, camera, scene, all } = stand(eye);
      right.set(1, 0, 0).applyQuaternion(camera.quaternion);
      up.set(0, 1, 0).applyQuaternion(camera.quaternion);
      const before = places(all);
      assert.deepEqual(before[0].toArray(), [3, 5, 4], 'the key light as the studio has it');
      v.turnLight(dx, dy);
      assert.ok(v.dirty, 'the picture is drawn anew');
      const now = places(all);
      // one turn for all of them, about the model's middle: each as far from it as before, and from each other
      now.forEach((at, i) => assert.ok(near(at.length(), before[i].length(), 1e-9)));
      for (let i = 0; i < all.length; i++) for (let j = 0; j < i; j++) assert.ok(near(now[i].distanceTo(now[j]), before[i].distanceTo(before[j]), 1e-9));
      now.forEach((at, i) => assert.ok(near(at.distanceTo(before[i].clone().applyQuaternion(v.lightTurn)), 0, 1e-9)));
      // ... and the environment with them (the clay of "none" has most of its light from it)
      assert.ok(near(Math.abs(new THREE.Quaternion().setFromEuler(scene.environmentRotation).dot(v.lightTurn)), 1, 1e-9));
      // ... by 0.008 of a radian a pixel, and what was between the model and the camera went the pointer's way
      assert.ok(near(2 * Math.acos(Math.min(1, Math.abs(v.lightTurn.w))), Math.hypot(dx, dy) * 0.008, 0.05));
      const went = toCamera.clone().applyQuaternion(v.lightTurn);
      assert.ok(Math.sign(Math.round(went.dot(right) * 1e6)) === Math.sign(dx), `sideways, seen from ${eye}`);
      assert.ok(Math.sign(Math.round(went.dot(up) * 1e6)) === -Math.sign(dy), `up and down, seen from ${eye}`);
      // put back as made; and where it was left, for the next model of the stage
      const kept = v.lightTurn.toArray();
      v.setLightTurn(null);
      places(all).forEach((at, i) => assert.ok(near(at.distanceTo(before[i]), 0, 1e-12)));
      v.setLightTurn(kept);
      places(all).forEach((at, i) => assert.ok(near(at.distanceTo(now[i]), 0, 1e-9)));
    }
  }
});

test('the lights turned by hand go on round the model from where they were put', () => {
  const orbit = new OrbitLights(new THREE.Scene());
  orbit.turned.setFromAxisAngle(new THREE.Vector3(0, 0, 1), 0.7);
  orbit.turn(0.4);
  const plain = new OrbitLights(new THREE.Scene());
  plain.turn(0.4);
  orbit.lights.forEach((light, i) => {
    assert.ok(near(light.position.distanceTo(plain.lights[i].position.clone().applyQuaternion(orbit.turned)), 0, 1e-9));
  });
});

/** A GLB of one triangle drawn three times: by an OPAQUE, a MASK and a BLEND material. */
function threeMaterialGlb() {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const gltf = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: positions.byteLength }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: positions.byteLength }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] }],
    materials: [{ name: 'opaque' }, { name: 'cut-out', alphaMode: 'MASK', alphaCutoff: 0.4 },
      { name: 'blended', alphaMode: 'BLEND', doubleSided: true }],
    meshes: [{ primitives: [0, 1, 2].map((material) => ({ attributes: { POSITION: 0 }, material })) }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };
  const encoded = new TextEncoder().encode(JSON.stringify(gltf));
  const json = new Uint8Array(Math.ceil(encoded.length / 4) * 4).fill(0x20);
  json.set(encoded);
  const bin = new Uint8Array(positions.buffer);
  const glb = new ArrayBuffer(12 + 8 + json.length + 8 + bin.length);
  const view = new DataView(glb);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, glb.byteLength, true);
  view.setUint32(12, json.length, true);
  view.setUint32(16, 0x4e4f534a, true);
  new Uint8Array(glb, 20, json.length).set(json);
  view.setUint32(20 + json.length, bin.length, true);
  view.setUint32(24 + json.length, 0x004e4942, true);
  new Uint8Array(glb, 28 + json.length, bin.length).set(bin);
  return glb;
}

test('a blended material writes depth, so a model\'s near surfaces hide its far ones; its clear texels write none; opaque and cut-out materials stay as they were', async () => {
  const gltf = await new GLTFLoader().parseAsync(threeMaterialGlb(), '');
  const materials = {};
  gltf.scene.traverse((o) => { if (o.isMesh) materials[o.material.name] = o.material; });
  const { opaque, 'cut-out': cutOut, blended } = materials;
  // As GLTFLoader makes a BLEND material: blended without depth writes, which drew a model inside out.
  assert.deepEqual([blended.transparent, blended.depthWrite, blended.alphaTest], [true, false, 0]);
  const look = (m) => ({ transparent: m.transparent, depthWrite: m.depthWrite, alphaTest: m.alphaTest, side: m.side, version: m.version });
  const before = { opaque: look(opaque), cutOut: look(cutOut) };

  for (const m of [opaque, cutOut, blended]) blendWithDepth(m);

  assert.equal(blended.transparent, true, 'still blended: what it lets through shows');
  assert.equal(blended.depthWrite, true);
  assert.ok(blended.alphaTest > 0 && blended.alphaTest * 255 <= 0.5, 'only a texel too clear to change a colour is left out');
  assert.equal(blended.side, THREE.DoubleSide);
  assert.deepEqual({ opaque: look(opaque), cutOut: look(cutOut) }, before, 'nothing changes for the others, not even a recompile');
  assert.deepEqual([cutOut.alphaTest, cutOut.depthWrite, cutOut.transparent], [0.4, true, false]);

  blendWithDepth(blended);
  assert.ok(blended.alphaTest * 255 <= 0.5, 'twice is once');
});
