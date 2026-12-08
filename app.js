// Browser demo of the image language model (sketch50m_10b) and its autoencoder, run by ONNX Runtime Web on WebGPU.
// The graphs and their inputs are described in export_web.py, the 8-bit weight files in quantize_web.py; this file is the caller's side: the key/value cache,
// the token schedule, sampling, FSQ, and the drawing pad.
// Two modes. Fill in: the pretrained model completes the marked cells of the drawing, or draws from nothing.
// Variations: the pair-SFT model (sketch50m_10b_sft_pairs, loaded when the mode is first opened) gets the drawing as the
// example image and draws the character again, with classifier-free guidance against the same model without the example.
import * as ort from './vendor/ort.webgpu.min.mjs';
ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.wasm.numThreads = 1;

const $ = id => document.getElementById(id);
const say = (t, error = false) => { const el = $('status'); el.textContent = t; el.classList.toggle('error', error); };
const GRID = 8, PX = 32, CELLS = 64, PAD_PX = 384, K = PAD_PX / PX, CELL_PX = PAD_PX / GRID, HIDDEN = 56;
let M, S = {}, backend = '', cosT, sinT, busy = false, stopFlag = false, loading = false, mode = 'fill', hasInk = false, sessOpt, started, pairsLoad;

// ---------------------------------------------------------------- models
// The weights are fetched as 8-bit integers with a scale per output channel (float16 for the encoder) and expanded to fp32
// here; ONNX Runtime gets the result as the graph's external data and computes in fp32. Format and checks: quantize_web.py.
async function fetchParts(urls, total, label) {           // the parts of a blob, one after another, into one buffer
  const buf = new Uint8Array(total); let got = 0;
  for (const url of urls) {
    const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`);
    const reader = r.body.getReader();
    for (;;) { const { done, value } = await reader.read(); if (done) break; if (got + value.length > total) throw new Error(`${label}: more data than expected`); buf.set(value, got); got += value.length; say(`Loading the ${label}… ${Math.round(100 * got / total)}%`); }
  }
  if (got !== total) throw new Error(`${label}: got ${got} of ${total} bytes`);
  return buf;
}
const P2 = Float64Array.from({ length: 32 }, (_, e) => 2 ** (e - 15));
const half = h => { const e = (h >> 10) & 31, f = h & 1023, v = e === 0 ? f * 2 ** -24 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * P2[e]; return h & 0x8000 ? -v : v; };   // float16 bits -> number
async function loadModel(name, label) {
  const get = async u => { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: ${r.status}`); return r; };
  const man = await (await get(`models/${name}.q8.json`)).json(), graph = new Uint8Array(await (await get(`models/${name}.onnx`)).arrayBuffer());
  const blob = await fetchParts(man.parts.map(f => `models/${f}`), man.blob_bytes, label); say(`Preparing the ${label}…`); await new Promise(r => setTimeout(r, 0));
  const w = new Float32Array(man.bin_bytes / 4), i8 = new Int8Array(blob.buffer);
  for (const t of man.tensors) {
    const n = t.shape.reduce((a, b) => a * b, 1), o = t.offset / 4, d = t.data;
    if (t.kind === 'f32') w.set(new Float32Array(blob.buffer, d, n), o);
    else if (t.kind === 'f16') { const h = new Uint16Array(blob.buffer, d, n); for (let k = 0; k < n; k++) w[o + k] = half(h[k]); }
    else {
      const ch = t.shape[t.axis], sc = new Float32Array(blob.buffer, t.scales, ch);
      if (t.axis === 0) { const per = n / ch; for (let c = 0, k = 0; c < ch; c++) { const v = sc[c]; for (const e = k + per; k < e; k++) w[o + k] = i8[d + k] * v; } }   // one scale per row / output channel
      else for (let k = 0; k < n;) for (let c = 0; c < ch; c++, k++) w[o + k] = i8[d + k] * sc[c];                                                                    // a matrix [in,out]: one scale per column
    }
  }
  return ort.InferenceSession.create(graph, { ...sessOpt, externalData: [{ path: man.bin, data: new Uint8Array(w.buffer) }] });
}
function buildRope() {                                    // the trainer's fp32 table: angle = position * theta^(-2i/d), halves repeated
  const hd = M.head_dim, n = Math.max(M.cache, M.pairs ? M.pairs.cache : 0) + 2; cosT = new Float32Array(n * hd); sinT = new Float32Array(n * hd);
  for (let i = 0; i < hd / 2; i++) {
    const f = Math.fround(1 / Math.fround(Math.pow(M.rope_theta, Math.fround(2 * i / hd))));
    for (let p = 0; p < n; p++) { const a = Math.fround(p * f), c = Math.cos(a), s = Math.sin(a); cosT[p * hd + i] = c; cosT[p * hd + hd / 2 + i] = c; sinT[p * hd + i] = s; sinT[p * hd + hd / 2 + i] = s; }
  }
}
class Runner {                                            // one batch of sequences and their key/value cache; tokens go in two at a time
  constructor(session, cache) {                           // cache = the graph's cache length (tokens)
    this.session = session; this.C = cache; this.B = M.batch; this.n = 0; this.rows = M.layers * this.B * M.kv_heads;
    this.kc = new Float32Array(this.rows * cache * M.head_dim); this.vc = new Float32Array(this.kc.length); this.mask = new Float32Array(2 * (cache + 2));
  }
  async feed(tok, keep) {                                 // tok Int32Array [B*2]; keep = how many of the two tokens stay in the sequence -> logits [B,2,codes]
    const hd = M.head_dim, C = this.C, n = this.n, W = C + 2, m = this.mask; if (n + keep > C) throw new Error('cache full');
    m.fill(M.neg); for (let t = 0; t < 2; t++) { for (let c = 0; c < n; c++) m[t * W + c] = 0; for (let u = 0; u <= t; u++) m[t * W + C + u] = 0; }
    const dims = [M.layers, this.B * M.kv_heads, C, hd], f32 = (d, s) => new ort.Tensor('float32', d, s);
    const out = await this.session.run({ tok: new ort.Tensor('int32', tok, [this.B, 2]), cos: f32(cosT.slice(n * hd, (n + 2) * hd), [2, hd]), sin: f32(sinT.slice(n * hd, (n + 2) * hd), [2, hd]),
      mask: f32(m, [2, W]), kc: f32(this.kc, dims), vc: f32(this.vc, dims) });
    const nk = out.nk.data, nv = out.nv.data;
    for (let r = 0; r < this.rows; r++) { const src = r * 2 * hd, dst = (r * C + n) * hd; this.kc.set(nk.subarray(src, src + keep * hd), dst); this.vc.set(nv.subarray(src, src + keep * hd), dst); }
    this.n += keep; return out.logits.data;
  }
}
const prob = new Float32Array(4375);
function sample(lg, off, temp, minp) {                    // min-p on the temperature-1 probabilities, then the temperature
  const N = M.codes; let mx = -Infinity, arg = 0; for (let i = 0; i < N; i++) if (lg[off + i] > mx) { mx = lg[off + i]; arg = i; }
  const thr = minp > 0 ? mx + Math.log(minp) : -Infinity; let sum = 0;
  for (let i = 0; i < N; i++) { const v = lg[off + i]; if (v >= thr) { const e = Math.exp((v - mx) / temp); prob[i] = e; sum += e; } else prob[i] = 0; }
  let r = Math.random() * sum; for (let i = 0; i < N; i++) { r -= prob[i]; if (r <= 0 && prob[i] > 0) return i; }
  return arg;
}
const lcB = new Float32Array(4375), luB = new Float32Array(4375), gB = new Float32Array(4375);
function logSoftmax(lg, off, out) { const N = M.codes; let mx = -Infinity; for (let i = 0; i < N; i++) mx = Math.max(mx, lg[off + i]); let s = 0; for (let i = 0; i < N; i++) s += Math.exp(lg[off + i] - mx); const lz = mx + Math.log(s); for (let i = 0; i < N; i++) out[i] = lg[off + i] - lz; }
function guide(lc, lu, off, w) {                          // classifier-free guidance: log p(code | no example) + w * (log p(code | example) - log p(code | no example))
  logSoftmax(lc, off, lcB); logSoftmax(lu, off, luB); for (let i = 0; i < M.codes; i++) gB[i] = luB[i] + w * (lcB[i] - luB[i]); return gB;
}
function fsqIds(z) {                                      // encoder output [5,8,8] -> 64 code ids
  const ids = new Int32Array(CELLS);
  for (let p = 0; p < CELLS; p++) { let id = 0; for (let c = 0; c < 5; c++) { const L = M.levels[c]; id += (Math.round(Math.tanh(z[c * CELLS + p]) * (L - 1) * (1 - 1e-3) / 2) + (L >> 1)) * M.basis[c]; } ids[p] = id; }
  return ids;
}
async function encode(img) { return fsqIds((await S.enc.run({ image: new ort.Tensor('float32', img, [1, 1, PX, PX]) })).z.data); }
async function decode(codes, reveal) {                    // codes, reveal: B arrays of 64 -> Float32Array [B,32,32]
  const B = M.batch, q = new Float32Array(B * 6 * CELLS);
  for (let b = 0; b < B; b++) for (let p = 0; p < CELLS; p++) {
    if (!reveal[b][p]) { q[b * 384 + 5 * CELLS + p] = 1; continue; }
    for (let c = 0; c < 5; c++) { const L = M.levels[c], h = L >> 1; q[b * 384 + c * CELLS + p] = (Math.floor(codes[b][p] / M.basis[c]) % L - h) / h; }
  }
  return (await S.dec.run({ q: new ort.Tensor('float32', q, [B, 6, GRID, GRID]) })).image.data;
}

// ---------------------------------------------------------------- results
const results = [], lastImage = [];
function setupResults() {
  for (let b = 0; b < M.batch; b++) {
    const cv = document.createElement('canvas'); cv.width = PX; cv.height = PX; cv.title = 'Click to copy into your drawing'; $('results').append(cv); results.push(cv); lastImage.push(null);
    cv.getContext('2d').fillRect(0, 0, PX, PX); cv.addEventListener('click', () => useResult(b));
  }
}
function paint(img, reveal, newest) {
  for (let b = 0; b < M.batch; b++) {
    const ctx = results[b].getContext('2d'), d = ctx.createImageData(PX, PX), px = new Float32Array(PX * PX);
    for (let y = 0; y < PX; y++) for (let x = 0; x < PX; x++) {
      const cell = (y >> 2) * GRID + (x >> 2), i = y * PX + x, shown = reveal[b][cell], v = shown ? Math.max(0, Math.min(1, img[b * PX * PX + i])) : 0;
      let g = shown ? Math.round(v * 255) : HIDDEN;
      if (newest && newest[b] === cell && (x % 4 === 0 || x % 4 === 3 || y % 4 === 0 || y % 4 === 3)) g = Math.max(g, 150);
      px[i] = v; d.data[4 * i] = d.data[4 * i + 1] = d.data[4 * i + 2] = g; d.data[4 * i + 3] = 255;
    }
    ctx.putImageData(d, 0, 0); lastImage[b] = px;
  }
}
function useResult(b) {
  if (busy || !lastImage[b]) return; pushUndo();
  const t = document.createElement('canvas'); t.width = PX; t.height = PX; const tc = t.getContext('2d'), d = tc.createImageData(PX, PX);
  for (let i = 0; i < PX * PX; i++) { const g = Math.round(lastImage[b][i] * 255); d.data[4 * i] = d.data[4 * i + 1] = d.data[4 * i + 2] = g; d.data[4 * i + 3] = 255; }
  tc.putImageData(d, 0, 0); inkCtx.imageSmoothingEnabled = true; inkCtx.imageSmoothingQuality = 'high'; inkCtx.drawImage(t, 0, 0, PAD_PX, PAD_PX); refresh();
}

// ---------------------------------------------------------------- generation
const perm = a => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
async function generate(fromDrawing) {
  if (busy) return; busy = true; stopFlag = false; buttons(); if ($('status').classList.contains('error')) say('');
  try {
    const B = M.batch, temp = +$('temp').value, minp = +$('minp').value, animate = $('animate').checked;
    let base = null; const known = [], unknown = [];
    if (fromDrawing) { base = await encode(pad32()); for (let p = 0; p < CELLS; p++) (mask[p] ? unknown : known).push(p); }
    else for (let p = 0; p < CELLS; p++) unknown.push(p);
    const codes = [], reveal = [], kOrd = [], uOrd = [];
    for (let b = 0; b < B; b++) { codes.push(base ? Int32Array.from(base) : new Int32Array(CELLS)); const r = new Uint8Array(CELLS); for (const p of known) r[p] = 1; reveal.push(r); kOrd.push(perm(known)); uOrd.push(perm(unknown)); }
    if (known.length) paint(await decode(codes, reveal), reveal, null);
    const run = new Runner(S.lm, M.cache), tok = new Int32Array(B * 2);
    for (let b = 0; b < B; b++) { tok[2 * b] = M.bos; tok[2 * b + 1] = M.img_start; } await run.feed(tok, 2);
    for (let j = 0; j < known.length && !stopFlag; j++) {                                   // the kept cells, as (position, code) pairs
      for (let b = 0; b < B; b++) { const p = kOrd[b][j]; tok[2 * b] = M.pos0 + p; tok[2 * b + 1] = base[p]; } await run.feed(tok, 2);
    }
    for (let j = 0; j < unknown.length && !stopFlag; j++) {                                 // one new code per step
      for (let b = 0; b < B; b++) { if (j === 0) { tok[2 * b] = M.pos0 + uOrd[b][0]; tok[2 * b + 1] = M.pad; } else { tok[2 * b] = codes[b][uOrd[b][j - 1]]; tok[2 * b + 1] = M.pos0 + uOrd[b][j]; } }
      const lg = await run.feed(tok, j === 0 ? 1 : 2), row = j === 0 ? 0 : 1, newest = [];
      for (let b = 0; b < B; b++) { const p = uOrd[b][j]; codes[b][p] = sample(lg, (b * 2 + row) * M.codes, temp, minp); reveal[b][p] = 1; newest.push(p); }
      const last = j === unknown.length - 1;
      if (animate || last) { paint(await decode(codes, reveal), reveal, last ? null : newest); if (animate) await new Promise(r => setTimeout(r, 0)); }       // let the page paint (not requestAnimationFrame: a background tab gets one a second)
    }
    if (stopFlag) paint(await decode(codes, reveal), reveal, null);
  } catch (e) { console.error(e); say('Something went wrong: ' + e.message, true); }
  busy = false; buttons();
}

// Variations: every sample is the stream BOS, the drawing as the example image, IMG_START, the new image's pairs, with one
// random position order used for both images (as in the pair-SFT documents). The stream without the example runs alongside
// for the guidance; min-p and the temperature apply to the guided logits.
async function variations() {
  if (busy || !S.pairs) return; busy = true; stopFlag = false; buttons(); if ($('status').classList.contains('error')) say('');
  try {
    const B = M.batch, C = M.pairs.cache, temp = +$('temp').value, minp = +$('minp').value, w = +$('cfg').value, animate = $('animate').checked;
    const ex = await encode(pad32()), all = Array.from({ length: CELLS }, (_, p) => p), codes = [], reveal = [], ord = [];
    for (let b = 0; b < B; b++) { codes.push(new Int32Array(CELLS)); reveal.push(new Uint8Array(CELLS)); ord.push(perm(all)); }
    paint(new Float32Array(B * PX * PX), reveal, null);
    const cond = new Runner(S.pairs, C), unc = w === 1 ? null : new Runner(S.pairs, C), tok = new Int32Array(B * 2);
    for (let b = 0; b < B; b++) { tok[2 * b] = M.bos; tok[2 * b + 1] = M.img_start; } await cond.feed(tok, 2); if (unc) await unc.feed(tok, 2);
    for (let j = 0; j < CELLS && !stopFlag; j++) {                                          // the example, as (position, code) pairs
      for (let b = 0; b < B; b++) { const p = ord[b][j]; tok[2 * b] = M.pos0 + p; tok[2 * b + 1] = ex[p]; } await cond.feed(tok, 2);
    }
    if (!stopFlag) { for (let b = 0; b < B; b++) { tok[2 * b] = M.img_end; tok[2 * b + 1] = M.img_start; } await cond.feed(tok, 2); }
    for (let j = 0; j < CELLS && !stopFlag; j++) {                                          // one new code per step
      for (let b = 0; b < B; b++) { if (j === 0) { tok[2 * b] = M.pos0 + ord[b][0]; tok[2 * b + 1] = M.pad; } else { tok[2 * b] = codes[b][ord[b][j - 1]]; tok[2 * b + 1] = M.pos0 + ord[b][j]; } }
      const keep = j === 0 ? 1 : 2, row = j === 0 ? 0 : 1, lc = await cond.feed(tok, keep), lu = unc ? await unc.feed(tok, keep) : null, newest = [];
      for (let b = 0; b < B; b++) { const p = ord[b][j], off = (b * 2 + row) * M.codes; codes[b][p] = lu ? sample(guide(lc, lu, off, w), 0, temp, minp) : sample(lc, off, temp, minp); reveal[b][p] = 1; newest.push(p); }
      const last = j === CELLS - 1;
      if (animate || last) { paint(await decode(codes, reveal), reveal, last ? null : newest); if (animate) await new Promise(r => setTimeout(r, 0)); }
    }
    if (stopFlag) paint(await decode(codes, reveal), reveal, null);
  } catch (e) { console.error(e); say('Something went wrong: ' + e.message, true); }
  busy = false; buttons();
}

// ---------------------------------------------------------------- drawing pad
const pad = $('pad'), padCtx = pad.getContext('2d'), ink = document.createElement('canvas'), mask = new Uint8Array(CELLS), undo = [];
ink.width = ink.height = PAD_PX; const inkCtx = ink.getContext('2d', { willReadFrequently: true }); inkCtx.fillStyle = '#000'; inkCtx.fillRect(0, 0, PAD_PX, PAD_PX);
let tool = 'pen', drawing = false, last = null, preset = 'bottom';
// Which cells the model fills. cells(row, col) -> true if the model fills that cell; 'empty' depends on the drawing instead.
const PRESETS = [
  { id: 'bottom', name: 'the bottom half', cells: (r, c) => r >= 4 },
  { id: 'top', name: 'the top half', cells: (r, c) => r < 4 },
  { id: 'right', name: 'the right half', cells: (r, c) => c >= 4 },
  { id: 'left', name: 'the left half', cells: (r, c) => c < 4 },
  { id: 'centre', name: 'the centre', cells: (r, c) => r >= 2 && r < 6 && c >= 2 && c < 6 },
  { id: 'surround', name: 'everything around the centre', cells: (r, c) => !(r >= 2 && r < 6 && c >= 2 && c < 6) },
  { id: 'corner', name: 'the bottom-right quarter', cells: (r, c) => r >= 4 && c >= 4 },
  { id: 'checker', name: 'every other cell', cells: (r, c) => (r + c) % 2 === 1 },
  { id: 'empty', name: 'every cell you have not drawn in', cells: null, icon: (r, c) => !(Math.abs(r - c) <= 1 && r >= 1 && r <= 6) },
];
function pad32() {                                        // the pad averaged down to 32x32, 0..1
  const d = inkCtx.getImageData(0, 0, PAD_PX, PAD_PX).data, out = new Float32Array(PX * PX);
  for (let y = 0; y < PX; y++) for (let x = 0; x < PX; x++) { let s = 0; for (let v = 0; v < K; v++) for (let u = 0; u < K; u++) s += d[4 * ((y * K + v) * PAD_PX + x * K + u)]; out[y * PX + x] = s / (K * K * 255); }
  return out;
}
function refresh() {                                      // recompute the mask from the chosen preset (and, for 'empty', the drawing), then redraw
  const P = PRESETS.find(p => p.id === preset), im = P.cells && mode === 'fill' ? null : pad32(); hasInk = !im || im.some(v => v > 0.08);
  for (let p = 0; p < CELLS; p++) {
    const r = Math.floor(p / GRID), c = p % GRID;
    if (P.cells) { mask[p] = P.cells(r, c) ? 1 : 0; continue; }
    let mx = 0; for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) mx = Math.max(mx, im[(r * 4 + y) * PX + c * 4 + x]); mask[p] = mx < 0.08 ? 1 : 0;
  }
  padCtx.drawImage(ink, 0, 0); padCtx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--mask');
  for (let p = 0; p < CELLS; p++) if (mask[p] && mode === 'fill') padCtx.fillRect((p % GRID) * CELL_PX, Math.floor(p / GRID) * CELL_PX, CELL_PX, CELL_PX);
  padCtx.strokeStyle = 'rgba(255,255,255,.07)'; padCtx.lineWidth = 1; padCtx.beginPath();
  for (let i = 1; i < GRID; i++) { padCtx.moveTo(i * CELL_PX + .5, 0); padCtx.lineTo(i * CELL_PX + .5, PAD_PX); padCtx.moveTo(0, i * CELL_PX + .5); padCtx.lineTo(PAD_PX, i * CELL_PX + .5); }
  padCtx.stroke(); buttons();
}
function setupPresets() {
  for (const P of PRESETS) {
    const b = document.createElement('button'), cv = document.createElement('canvas'), ctx = cv.getContext('2d'), f = P.cells || P.icon; cv.width = cv.height = 72; b.title = b.ariaLabel = 'The model fills ' + P.name; b.dataset.id = P.id;
    for (let r = 0; r < GRID; r++) for (let c = 0; c < GRID; c++) { ctx.fillStyle = f(r, c) ? '#4f8be6' : (P.cells ? '#2a2a30' : '#e8e8ea'); ctx.fillRect(c * 9, r * 9, 9, 9); }
    b.append(cv); b.onclick = () => { if (busy) return; preset = P.id; choosePreset(); }; $('presets').append(b);
  }
  choosePreset();
}
function choosePreset() { const P = PRESETS.find(p => p.id === preset); for (const b of $('presets').children) b.classList.toggle('on', b.dataset.id === preset); $('preset-name').textContent = P.name; refresh(); }
function pushUndo() { undo.push(inkCtx.getImageData(0, 0, PAD_PX, PAD_PX)); if (undo.length > 30) undo.shift(); }
const at = e => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * PAD_PX / r.width, (e.clientY - r.top) * PAD_PX / r.height]; };
function stroke(a, b) {
  const w = +$('width').value * K; inkCtx.strokeStyle = inkCtx.fillStyle = tool === 'pen' ? '#fff' : '#000'; inkCtx.lineWidth = tool === 'pen' ? w : w * 2.5; inkCtx.lineCap = inkCtx.lineJoin = 'round';
  inkCtx.beginPath(); inkCtx.moveTo(a[0], a[1]); inkCtx.lineTo(b[0], b[1]); inkCtx.stroke();
}
pad.addEventListener('pointerdown', e => { if (busy) return; pad.setPointerCapture(e.pointerId); pushUndo(); drawing = true; last = at(e); stroke(last, [last[0] + .01, last[1] + .01]); refresh(); });
pad.addEventListener('pointermove', e => { if (!drawing) return; const p = at(e); stroke(last, p); last = p; refresh(); });
const endStroke = () => { drawing = false; refresh(); };
pad.addEventListener('pointerup', endStroke); pad.addEventListener('pointercancel', endStroke);
function setTool(t) { tool = t; for (const n of ['pen', 'erase']) $('tool-' + n).classList.toggle('on', n === t); }
$('tool-pen').onclick = () => setTool('pen'); $('tool-erase').onclick = () => setTool('erase');
$('clear').onclick = () => { pushUndo(); inkCtx.fillStyle = '#000'; inkCtx.fillRect(0, 0, PAD_PX, PAD_PX); refresh(); };
$('undo').onclick = () => { const u = undo.pop(); if (!u) return; inkCtx.putImageData(u, 0, 0); refresh(); };
for (const [id, digits] of [['temp', 2], ['minp', 2], ['cfg', 1]]) { const el = $(id), show = () => { $(id + '-out').textContent = (+el.value).toFixed(digits); }; el.addEventListener('input', show); show(); }
function buttons() {
  const ready = !!S.lm && !busy && !loading; $('go-scratch').disabled = !ready; $('go-complete').disabled = !ready || !mask.some(v => v); $('go-vary').disabled = !ready || !S.pairs || !hasInk; $('stop').disabled = !busy;
  for (const b of [...$('presets').children, $('mode-fill'), $('mode-vary')]) b.disabled = busy;
}
$('go-scratch').onclick = () => generate(false); $('go-complete').onclick = () => generate(true); $('go-vary').onclick = () => variations(); $('stop').onclick = () => { stopFlag = true; };
function setMode(m) {
  if (busy) return; mode = m; document.body.classList.toggle('vary', m === 'vary'); for (const n of ['fill', 'vary']) $('mode-' + n).classList.toggle('on', n === m);
  refresh(); if (m === 'vary') pairsLoad ||= loadPairs().catch(e => { console.error(e); loading = false; say('Could not load the variations model: ' + e.message, true); buttons(); });
}
$('mode-fill').onclick = () => setMode('fill'); $('mode-vary').onclick = () => setMode('vary');

// ---------------------------------------------------------------- start-up
async function forced(run, tv) {                          // teacher-forced pass over a test vector -> largest |log p| difference from the reference, nats
  const B = M.batch, tok = new Int32Array(B * 2), want = new Map(tv.steps.map(s => [s.step, s])), both = (x, y) => { for (let b = 0; b < B; b++) { tok[2 * b] = x; tok[2 * b + 1] = y; } return tok; }; let d = 0;
  await run.feed(both(M.bos, M.img_start), 2);
  if (tv.example) { for (const p of tv.order) await run.feed(both(M.pos0 + p, tv.example[p]), 2); await run.feed(both(M.img_end, M.img_start), 2); }
  for (let j = 0; j < CELLS; j++) {
    const lg = await run.feed(j === 0 ? both(M.pos0 + tv.order[0], M.pad) : both(tv.codes[tv.order[j - 1]], M.pos0 + tv.order[j]), j === 0 ? 1 : 2), w = want.get(j); if (!w) continue;
    for (let b = 0; b < B; b++) { logSoftmax(lg, (b * 2 + (j === 0 ? 0 : 1)) * M.codes, lcB); w.ids.forEach((id, k) => { d = Math.max(d, Math.abs(lcB[id] - w.logp[k])); }); }
  }
  return d;
}
async function loadPairs() {                              // the pair-SFT model, fetched the first time the variations mode is opened
  await started; loading = true; buttons();
  const sess = await loadModel(M.pairs.file, 'variations model');
  const tv = await (await fetch('test_vectors_pairs.json')).json(), t0 = performance.now(), d = await forced(new Runner(sess, M.pairs.cache), tv), ok = d < 0.02;
  console.log('variations model, check against the reference', ok ? 'passed' : 'FAILED', { logProbMaxDiffNats: d, msPerStep: (performance.now() - t0) / (2 * CELLS + 2) });
  if (ok) { S.pairs = sess; say(''); } else say('The variations model is not computing correctly in this browser (details in the console).', true);
  loading = false; buttons();
}
async function selfTest() {                               // the test vectors (onnxruntime on the same rounded weights), repeated in this browser
  const tv = await (await fetch('test_vectors.json')).json(), B = M.batch, t0 = performance.now();
  const ids = await encode(Float32Array.from(tv.image, v => v / 255)); let same = 0; for (let p = 0; p < CELLS; p++) same += ids[p] === tv.codes[p];
  const all = Array.from({ length: B }, () => new Uint8Array(CELLS).fill(1)), img = await decode(Array.from({ length: B }, () => tv.codes), all); let dImg = 0;
  for (let i = 0; i < PX * PX; i++) dImg = Math.max(dImg, Math.abs(img[i] * 255 - tv.decoded[i]));
  const t1 = performance.now(), dLp = await forced(new Runner(S.lm, M.cache), tv);
  const ms = (performance.now() - t1) / CELLS, ok = same === CELLS && dImg < 1.5 && dLp < 0.02;
  console.log('check against the reference', ok ? 'passed' : 'FAILED', { backend, encoderCodesEqual: same, decoderMaxDiffOf255: dImg, logProbMaxDiffNats: dLp, msPerStep: ms, totalMs: performance.now() - t0 }); return ok;
}
async function main() {
  M = await (await fetch('meta.json')).json(); buildRope(); setupResults(); setupPresets();
  let gpu = false; try { gpu = !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch (e) { gpu = false; }
  backend = gpu ? 'WebGPU' : 'CPU'; 
  // NCHW: with the WebGPU provider's default NHWC layout this decoder returned wrong images (checked against PyTorch and the CPU provider).
  sessOpt = { executionProviders: [gpu ? { name: 'webgpu', preferredLayout: 'NCHW' } : 'wasm'], graphOptimizationLevel: 'all' };
  for (const [key, file, label] of [['enc', 'encoder', 'encoder'], ['dec', 'decoder', 'decoder'], ['lm', 'lm_step', 'language model']]) {
    S[key] = await loadModel(file, label);
  }
  say('Warming up…'); const ok = await selfTest();
  if (!ok) say('The models are not computing correctly in this browser (details in the console).', true); else say(gpu ? '' : 'This browser has no WebGPU, so the model runs on the CPU and is slow.');
  buttons();
}
window.demo = { ort, S, get M() { return M; }, encode, decode, Runner, loadModel, guide, sample };   // for poking at the models from the console
started = main().catch(e => { console.error(e); say('Could not start: ' + e.message, true); });
