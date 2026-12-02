// Détecteur road-damage-shift dans le navigateur : portage JavaScript de src/roadshift/serve/detector.py.
// Même prétraitement (letterbox d'Ultralytics) et même post-traitement (seuil, NMS par classe, retour aux
// coordonnées de l'image) ; l'inférence ONNX est faite par onnxruntime-web. Module ES, sans dépendance :
// utilisable dans la page (index.html) et sous Node pour les tests (tests/web/).

export const CLASSES = ["D00", "D10", "D20", "D40"];
export const DESCRIPTIONS = {
  D00: "fissure longitudinale",
  D10: "fissure transversale",
  D20: "faïençage",
  D40: "nid-de-poule",
};
export const DEFAULT_CONF = 0.18; // seuil du F1 choisi sur la validation source (S1)

// Redimensionnement bilinéaire en virgule fixe, reproduisant OpenCV INTER_LINEAR sur images 8 bits (chemin
// vectorisé) : coefficients en float32 arrondis sur 11 bits, passe horizontale entière, passe verticale
// ((b0*(S0>>4))>>16 + (b1*(S1>>4))>>16 + 2) >> 2. Identique à cv2.resize au pixel près, sauf sur la première et la
// dernière ligne d'une image agrandie (au plus 1 niveau de gris).
const f32 = Math.fround;
function rint(v) { // arrondi au plus proche, cas « ,5 » vers le pair (comme cvRound)
  const r = Math.round(v);
  return Math.abs(v - Math.trunc(v)) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}
function coeffs(src, dst) {
  const scale = 1 / (dst / src);
  const i0 = new Int32Array(dst), i1 = new Int32Array(dst), a0 = new Int32Array(dst), a1 = new Int32Array(dst);
  for (let d = 0; d < dst; d++) {
    let f = f32((d + 0.5) * scale - 0.5);
    let s = Math.floor(f);
    f = f32(f - s);
    if (s < 0) { f = 0; s = 0; }
    if (s >= src - 1) { f = 0; s = src - 1; }
    i0[d] = s; i1[d] = Math.min(s + 1, src - 1);
    a0[d] = rint(f32(f32(1 - f) * 2048)); a1[d] = rint(f32(f * 2048));
  }
  return { i0, i1, a0, a1 };
}
function resizeBilinear(src, w, h, nw, nh, stride) {
  const X = coeffs(w, nw), Y = coeffs(h, nh);
  const hrow = (y) => { // ligne source y, passe horizontale (échelle 2048)
    const row = new Int32Array(nw * 3);
    for (let x = 0; x < nw; x++) {
      const p0 = (y * w + X.i0[x]) * stride, p1 = (y * w + X.i1[x]) * stride;
      for (let k = 0; k < 3; k++) row[x * 3 + k] = src[p0 + k] * X.a0[x] + src[p1 + k] * X.a1[x];
    }
    return row;
  };
  const cache = new Map();
  const get = (y) => { if (!cache.has(y)) { cache.set(y, hrow(y)); if (cache.size > 4) cache.delete(cache.keys().next().value); } return cache.get(y); };
  const out = new Uint8ClampedArray(nw * nh * 3);
  for (let y = 0; y < nh; y++) {
    const S0 = get(Y.i0[y]), S1 = get(Y.i1[y]), b0 = Y.a0[y], b1 = Y.a1[y];
    const o = y * nw * 3;
    for (let k = 0; k < nw * 3; k++) {
      out[o + k] = (((b0 * (S0[k] >> 4)) >> 16) + ((b1 * (S1[k] >> 4)) >> 16) + 2) >> 2;
    }
  }
  return out;
}

// pixels : RGB (stride 3) ou RGBA (stride 4, comme getImageData), w x h. Renvoie le tenseur 1x3xSxS dans [0, 1].
export function letterbox(pixels, w, h, size = 640, fill = 114, stride = 3) {
  const r = Math.min(size / h, size / w);
  const nw = Math.round(w * r);
  const nh = Math.round(h * r);
  const dw = (size - nw) / 2;
  const dh = (size - nh) / 2;
  const top = Math.round(dh - 0.1) + 0; // + 0 : Math.round(-0.1) vaut -0 en JavaScript, 0 en Python
  const left = Math.round(dw - 0.1) + 0;
  let img;
  if (nw === w && nh === h) {
    img = new Uint8ClampedArray(w * h * 3);
    for (let i = 0; i < w * h; i++) for (let k = 0; k < 3; k++) img[i * 3 + k] = pixels[i * stride + k];
  } else {
    img = resizeBilinear(pixels, w, h, nw, nh, stride);
  }
  const plane = size * size;
  const t = new Float32Array(3 * plane).fill(fill / 255);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const i = (y * nw + x) * 3;
      const p = (y + top) * size + (x + left);
      t[p] = img[i] / 255;
      t[plane + p] = img[i + 1] / 255;
      t[2 * plane + p] = img[i + 2] / 255;
    }
  }
  return { tensor: t, ratio: [nw / w, nh / h], pad: [left, top] };
}

function iou(a, b) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = iw * ih;
  const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0 ? inter / ua : 0;
}

// NMS gloutonne ; indices (dans l'ordre d'entrée, supposé trié par score décroissant) gardés.
export function nms(boxes, iouThr) {
  const keep = [];
  const removed = new Uint8Array(boxes.length);
  for (let i = 0; i < boxes.length; i++) {
    if (removed[i]) continue;
    keep.push(i);
    for (let j = i + 1; j < boxes.length; j++) if (!removed[j] && iou(boxes[i], boxes[j]) >= iouThr) removed[j] = 1;
  }
  return keep;
}

// out : sortie brute [4 + nc, n] aplatie. Renvoie les détections triées par score décroissant.
export function postprocess(out, n, lb, origW, origH, conf = DEFAULT_CONF, iouThr = 0.7, maxDet = 300) {
  const nc = out.length / n - 4;
  const cand = [];
  for (let j = 0; j < n; j++) {
    let best = 0, cls = 0;
    for (let c = 0; c < nc; c++) {
      const s = out[(4 + c) * n + j];
      if (s > best) { best = s; cls = c; }
    }
    if (best > conf) cand.push({ j, cls, score: best });
  }
  cand.sort((a, b) => b.score - a.score); // tri stable : même ordre que numpy (kind="stable")
  const cands = cand.slice(0, 30000);
  const shifted = cands.map(({ j, cls }) => {
    const cx = out[j], cy = out[n + j], w = out[2 * n + j], h = out[3 * n + j];
    const off = cls * 7680; // NMS par classe, comme Ultralytics
    return [cx - w / 2 + off, cy - h / 2 + off, cx + w / 2 + off, cy + h / 2 + off];
  });
  const keep = nms(shifted, iouThr).slice(0, maxDet);
  const [rx, ry] = lb.ratio;
  const [left, top] = lb.pad;
  const clamp = (v, hi) => Math.min(Math.max(v, 0), hi);
  return keep.map((k) => {
    const { cls, score } = cands[k];
    const off = cls * 7680;
    const [x1, y1, x2, y2] = shifted[k].map((v) => v - off);
    return {
      class_id: cls,
      label: CLASSES[cls],
      description: DESCRIPTIONS[CLASSES[cls]],
      score,
      box: [clamp((x1 - left) / rx, origW), clamp((y1 - top) / ry, origH),
            clamp((x2 - left) / rx, origW), clamp((y2 - top) / ry, origH)],
    };
  });
}

// Étiquettes : juste au-dessus de chaque boîte, décalées vers le bas tant qu'elles en chevauchent une autre.
export function placeLabels(boxes, sizes) {
  const placed = [];
  boxes.forEach(([x1, y1], i) => {
    const [w, h] = sizes[i];
    let r = [x1, Math.max(0, y1 - h), x1 + w, Math.max(0, y1 - h) + h];
    const hit = (q) => r[0] < q[2] && q[0] < r[2] && r[1] < q[3] && q[1] < r[3];
    while (placed.some(hit)) r = [r[0], r[1] + h, r[2], r[3] + h];
    placed.push(r);
  });
  return placed;
}

// Inférence complète : session onnxruntime-web, pixels -> détections.
export async function detect(ort, session, pixels, w, h, conf = DEFAULT_CONF, stride = 3) {
  const t0 = performance.now();
  const lb = letterbox(pixels, w, h, 640, 114, stride);
  const feeds = { [session.inputNames[0]]: new ort.Tensor("float32", lb.tensor, [1, 3, 640, 640]) };
  const res = await session.run(feeds);
  const out = res[session.outputNames[0]];
  const dets = postprocess(out.data, out.dims[2], lb, w, h, conf);
  return { detections: dets, ms: performance.now() - t0 };
}
