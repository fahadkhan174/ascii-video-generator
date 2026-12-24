import test from 'node:test';
import assert from 'node:assert/strict';
import { planInput, toTensorData, fromTensorData } from '../src/aiStylizer.js';

const f32 = { type: 'float32' };

test('planInput: fixed NCHW 224 model is used as-is', () => {
  assert.deepEqual(planInput({ shape: [1, 3, 224, 224], ...f32 }, 1920, 1080), { layout: 'NCHW', width: 224, height: 224 });
});

test('planInput: dynamic NHWC landscape caps long side at 512, multiples of 32', () => {
  assert.deepEqual(planInput({ shape: [1, 'a', 'b', 3], ...f32 }, 1920, 1080), { layout: 'NHWC', width: 512, height: 288 });
});

test('planInput: dynamic portrait caps height at 512 and snaps width to 32', () => {
  const p = planInput({ shape: [1, 'a', 'b', 3], ...f32 }, 1080, 1920);
  assert.equal(p.height, 512);
  assert.equal(p.width % 32, 0);
  assert.ok(p.width >= 32);
});

test('planInput: rejects non-RGB shapes and non-float32 types', () => {
  assert.throws(() => planInput({ shape: [1, 1, 28, 28], ...f32 }, 10, 10), /RGB/);
  assert.throws(() => planInput({ shape: [1, 3, 8, 8], type: 'int32' }, 10, 10), /float32/);
  assert.throws(() => planInput({ shape: [3, 8, 8], ...f32 }, 10, 10), /4-D/);
});

for (const layout of ['NCHW', 'NHWC']) {
  for (const norm of ['0_to_255', 'minus1_to_1']) {
    test(`tensor round-trip ${layout} ${norm}`, () => {
      const w = 5, h = 3;
      const rgba = new Uint8ClampedArray(w * h * 4);
      for (let i = 0; i < w * h; i++) rgba.set([(i * 17) % 256, (i * 53) % 256, (i * 97) % 256, 255], i * 4);
      const back = fromTensorData(toTensorData(rgba, w, h, layout, norm), w, h, layout, norm);
      for (let i = 0; i < rgba.length; i++) assert.ok(Math.abs(back[i] - rgba[i]) <= 1, `byte ${i}: ${back[i]} vs ${rgba[i]}`);
    });
  }
}

test('toTensorData: NCHW is planar, minus1_to_1 maps 255 -> 1 and 0 -> -1', () => {
  const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 255, 255]); // 2 px: red, blue
  const t = toTensorData(rgba, 2, 1, 'NCHW', 'minus1_to_1');
  assert.deepEqual(Array.from(t), [1, -1, -1, -1, -1, 1]); // R plane, G plane, B plane
});

// ---- asciiRenderer: intro timeline + charsets -------------------------------------------------
import { introState, CHARSETS } from '../src/asciiRenderer.js';

const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} !~ ${b}`);

test('introState: phases follow 0-35 / 35-70 / 70-100 percent of a 3 s intro', () => {
  assert.equal(introState(0.5, 3).phase, 1);
  const mid = introState(1.5, 3); // 50% of the intro -> (0.5-0.35)/0.35 into phase 2
  assert.equal(mid.phase, 2);
  near(mid.p, 0.15 / 0.35);
  const late = introState(2.5, 3); // 83.3% -> (0.8333-0.7)/0.3 into phase 3
  assert.equal(late.phase, 3);
  near(late.p, (2.5 / 3 - 0.7) / 0.3);
});

test('introState: phase boundaries land exactly on 35% and 70%', () => {
  assert.deepEqual(introState(0, 4.5), { phase: 1, p: 0 });
  assert.equal(introState(4.5 * 0.35, 4.5).phase, 2);
  assert.equal(introState(4.5 * 0.7, 4.5).phase, 3);
});

test('introState: full ASCII once the intro ends, when off, or for bad input', () => {
  assert.equal(introState(3, 3).phase, 0);
  assert.equal(introState(9, 3).phase, 0);
  assert.equal(introState(0, 0).phase, 0);
  assert.equal(introState(-1, 3).phase, 1); // scrubbing before 0 clamps to the start
  assert.equal(introState(NaN, 3).phase, 0);
});

test('CHARSETS: standard / blocks / binary match the spec, dense is a dark-to-light ramp', () => {
  assert.equal(CHARSETS.standard, ' .:-=+*#%@');
  assert.equal(CHARSETS.blocks, ' ░▒▓█');
  assert.equal(CHARSETS.binary, ' 01');
  assert.ok(CHARSETS.dense.length > 20 && CHARSETS.dense[0] === ' ');
  assert.equal(new Set(CHARSETS.dense).size, CHARSETS.dense.length, 'no duplicate glyphs');
});

// ---- videoExporter: sizing + frame schedule ---------------------------------------------------
import { outputSize, frameTimes } from '../src/videoExporter.js';

const even = (n) => n % 2 === 0;

test('outputSize: 16:9 at 720p is 1280x720', () => {
  assert.deepEqual(outputSize(1920, 1080, 720), { width: 1280, height: 720 });
});

test('outputSize: original source resolution is preserved exactly (even dims)', () => {
  assert.deepEqual(outputSize(1920, 1080, 'original'), { width: 1920, height: 1080 });
  assert.deepEqual(outputSize(3840, 2160, 'original'), { width: 3840, height: 2160 });
});

test('outputSize: portrait keeps the short side at the chosen resolution', () => {
  assert.deepEqual(outputSize(1080, 1920, 540), { width: 540, height: 960 });
});

test('outputSize: odd source dimensions still give even output with the aspect kept within 1%', () => {
  const { width, height } = outputSize(1081, 1921, 360);
  assert.ok(even(width) && even(height), `${width}x${height}`);
  assert.ok(Math.abs(width / height - 1081 / 1921) / (1081 / 1921) < 0.01);
});

test('outputSize: 4K and 1440p resolutions are supported up to 4096', () => {
  assert.deepEqual(outputSize(3840, 2160, 1440), { width: 2560, height: 1440 });
  assert.deepEqual(outputSize(3840, 2160, 2160), { width: 3840, height: 2160 });
  const ultra = outputSize(5120, 2880, 'original');
  assert.equal(ultra.width, 4096);
});

test('frameTimes: one timestamp per frame at i/fps', () => {
  const t = frameTimes(2, 15);
  assert.equal(t.length, 30);
  assert.equal(t[0], 0);
  assert.equal(t[15], 1);
  const t120 = frameTimes(1, 120);
  assert.equal(t120.length, 120);
  assert.equal(t120[119], 119 / 120);
});

test('frameTimes: empty for a zero, negative or NaN duration', () => {
  assert.deepEqual(frameTimes(0, 15), []);
  assert.deepEqual(frameTimes(-3, 15), []);
  assert.deepEqual(frameTimes(NaN, 15), []);
});

test('frameTimes: a duration that is float noise below a whole frame count still gets that frame', () => {
  assert.equal(frameTimes(5.333333333333333 * 3, 15).length, 240); // 16s*15, 239.9999999 in floating point
});
