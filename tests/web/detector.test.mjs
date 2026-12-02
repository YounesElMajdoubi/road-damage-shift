// Tests du détecteur JavaScript de la page web (space/detector.js) : mêmes cas que tests/test_serve.py.
//   node --test tests/web/
import { test } from "node:test";
import assert from "node:assert/strict";
import { letterbox, nms, placeLabels, postprocess } from "../../space/detector.js";

const N = 8400;
function planted() { // même sortie que tests/tiny_yolo.py
  const out = new Float32Array(8 * N);
  for (let j = 0; j < N; j++) { out[j] = 320; out[N + j] = 320; out[2 * N + j] = 4; out[3 * N + j] = 4; }
  [[320, 320, 128, 64, 2, 0.9], [330, 322, 128, 64, 2, 0.8], [330, 322, 128, 64, 0, 0.7], [100, 100, 40, 40, 3, 0.1]]
    .forEach(([cx, cy, w, h, c, s], k) => {
      out[k] = cx; out[N + k] = cy; out[2 * N + k] = w; out[3 * N + k] = h; out[(4 + c) * N + k] = s;
    });
  return out;
}

test("letterbox : marges, rapports par axe et bordure 114 comme Ultralytics", () => {
  const w = 600, h = 300;
  const lb = letterbox(new Uint8Array(w * h * 3).fill(255), w, h);
  assert.deepEqual(lb.pad, [0, 160]);
  assert.deepEqual(lb.ratio, [640 / 600, 320 / 300]);
  assert.ok(Math.abs(lb.tensor[0] - 114 / 255) < 1e-7);
  assert.equal(lb.tensor[320 * 640 + 320], 1);
});

test("letterbox : RGBA (stride 4) donne le même tenseur que RGB", () => {
  const w = 37, h = 53, rgb = new Uint8Array(w * h * 3), rgba = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) for (let k = 0; k < 3; k++) { rgb[i * 3 + k] = (i * 7 + k * 31) % 256; rgba[i * 4 + k] = rgb[i * 3 + k]; }
  assert.deepEqual(letterbox(rgba, w, h, 640, 114, 4).tensor, letterbox(rgb, w, h).tensor);
});

for (const [h, w] of [[600, 600], [480, 640], [1000, 600]]) {
  test(`postprocess : boîtes plantées remises dans l'image ${w}x${h}`, () => {
    const lb = letterbox(new Uint8Array(w * h * 3), w, h);
    const dets = postprocess(planted(), N, lb, w, h);
    assert.deepEqual(dets.map((d) => [d.label, Math.round(d.score * 100) / 100]), [["D20", 0.9], ["D00", 0.7]]);
    const r = Math.min(640 / h, 640 / w), nw = Math.round(w * r), nh = Math.round(h * r);
    const left = Math.round((640 - nw) / 2 - 0.1), top = Math.round((640 - nh) / 2 - 0.1);
    const want = [(256 - left) / (nw / w), (288 - top) / (nh / h), (384 - left) / (nw / w), (352 - top) / (nh / h)];
    dets[0].box.forEach((v, k) => assert.ok(Math.abs(v - want[k]) < 1e-3, `${v} vs ${want[k]}`));
  });
}

test("postprocess : seuil et nombre maximal de boîtes", () => {
  const lb = letterbox(new Uint8Array(640 * 640 * 3), 640, 640);
  assert.deepEqual(postprocess(planted(), N, lb, 640, 640, 0.05).map((d) => d.class_id), [2, 0, 3]);
  assert.equal(postprocess(planted(), N, lb, 640, 640, 0.05, 0.7, 1).length, 1);
  assert.equal(postprocess(planted(), N, lb, 640, 640, 0.95).length, 0);
});

test("nms : supprime le recouvrement, garde le reste", () => {
  assert.deepEqual(nms([[0, 0, 10, 10], [0, 0, 10, 10.5], [50, 50, 60, 60]], 0.7), [0, 2]);
});

test("placeLabels : pas de chevauchement, bornées en haut", () => {
  const rects = placeLabels([[60, 60, 180, 120], [62, 62, 182, 122], [300, 10, 350, 40], [0, 0, 50, 50]], Array(4).fill([60, 16]));
  for (let i = 0; i < rects.length; i++) for (let j = i + 1; j < rects.length; j++) {
    const [a, b] = [rects[i], rects[j]];
    assert.ok(!(a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]), `${a} / ${b}`);
  }
  assert.deepEqual(rects[0], [60, 44, 120, 60]);
  assert.ok(rects.every((r) => r[1] >= 0));
});
