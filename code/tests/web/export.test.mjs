// What the page says of saved files (no browser): the Export stage's words for the two versions of a prop (L_ the low
// poly, H_ the high poly) and what the save buttons save - Projection's following its High | Low switch.
//   node --test code/tests/web/export.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';

globalThis.addEventListener ??= () => {};
globalThis.document ??= { addEventListener() {}, removeEventListener() {}, createElement: () => ({}) };
const stages = new URL('../../spellcast/static/js/stages/', import.meta.url);
const { SAVES, savedVersions } = await import(new URL('export.js', stages));
const { savable, savedStage } = await import(new URL('projection.js', stages));
const { savedVersion } = await import(new URL('preview.js', stages));

test('Export all says both versions are saved and what L_ and H_ mean', () => {
  assert.match(SAVES, /both versions/);
  assert.match(SAVES, /L_ files are the low poly/);
  assert.match(SAVES, /H_ files the high poly/);
});

test('the versions a prop\'s saved files hold, in words', () => {
  const both = ['Barrel\\L_Barrel.glb', 'Barrel\\L_Barrel_basecolor.png', 'Barrel\\H_Barrel.glb'];
  assert.equal(savedVersions(both), 'high and low poly');
  assert.equal(savedVersions(['Lamp\\H_Lamp.glb', 'Lamp\\H_Lamp.mtl']), 'high poly');      // no clean mesh
  assert.equal(savedVersions(['Crate/L_Crate_retopo.obj']), 'low poly');
  // The prefix of the file, never of the prop's folder: a prop called "H Lamp" saves its low poly as L_H_Lamp.glb.
  assert.equal(savedVersions(['H_Lamp\\L_H_Lamp.glb']), 'low poly');
  assert.equal(savedVersions([]), '');
  assert.equal(savedVersions(undefined), '');
});

test('each save button names the version it saves', () => {
  assert.equal(savedVersion('mesh'), 'high');               // the 3D stage's: the 3D model, H_
  assert.equal(savedVersion('high'), 'high');               // Projection's with High on: the high poly, H_
  assert.equal(savedVersion('projection'), 'low');          // Projection's with Low on: the bake, L_
});

test('Projection\'s buttons save what its High | Low switch shows, and show only when the prop has it', () => {
  assert.equal(savedStage('high'), 'high');
  assert.equal(savedStage('low'), 'projection');
  const modelOnly = { mesh: { glb: 'mesh/mesh.glb' }, projection: { glb: null } };
  const baked = { mesh: { glb: 'mesh/mesh.glb' }, projection: { glb: 'projection/bake_001/projection.glb' } };
  assert.equal(savable(modelOnly, 'high'), true);
  assert.equal(savable(modelOnly, 'low'), false);
  assert.equal(savable(baked, 'low'), true);
  assert.equal(savable({ mesh: {}, projection: {} }, 'high'), false);
});
