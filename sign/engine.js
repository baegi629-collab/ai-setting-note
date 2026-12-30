// 한글 획을 쓰는 AI. 계산은 Hilokal/korean-handwriting demo-app(MIT, Copyright (c) 2026 Jonathan Baudanza)의
// generator.ts·tokenizer.ts·prng.ts 를 그대로 옮겼다. 모델은 CC BY-SA 4.0. 이 폴더의 파일만 읽고 바깥으로 아무것도 보내지 않는다.
import * as ort from './ort/ort.wasm.min.mjs';
class Prng { constructor(s) { this.s = s >>> 0; this.sp = null; } uniform() { this.s = (this.s + 0x6d2b79f5) >>> 0; let t = this.s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }
  normal() { if (this.sp !== null) { const v = this.sp; this.sp = null; return v; } let u = 0; while (u === 0) u = this.uniform(); const w = this.uniform(), r = Math.sqrt(-2 * Math.log(u)); this.sp = r * Math.sin(2 * Math.PI * w); return r * Math.cos(2 * Math.PI * w); } }
const tokenize = text => { const o = []; for (const ch of text) { const i = ch.codePointAt(0) - 0xac00; o.push(i >= 0 && i < 11172 ? [i / 588 | 0, (i % 588) / 28 | 0, i % 28, 0] : [0, 0, 0, 6]); } o.push([0, 0, 0, 7]); return o; };
const sig = v => 1 / (1 + Math.exp(-v)), T = (ty, d, s) => new ort.Tensor(ty, d, s);
let ses, M;
const 묶음됨 = typeof DecompressionStream === 'function', 큰것 = 묶음됨 ? ['./ort/ort-wasm.gz.bin', 3420784] : ['./ort/ort-wasm-simd-threaded.wasm', 13479978], 모델 = ['./model/handwriting-step.onnx', 1411624];
// 받으면서 몇 바이트 왔는지 알린다
async function 받기([u, 크기], 알림) { const r = await fetch(u); if (!r.ok) throw Error(u + ' ' + r.status); if (!r.body) { const b = new Uint8Array(await r.arrayBuffer()); 알림(크기); return b; } const 읽 = r.body.getReader(), 조각 = []; let n = 0; for (;;) { const { done, value } = await 읽.read(); if (done) break; 조각.push(value); n += value.length; 알림(Math.min(n, 크기)); } const o = new Uint8Array(n); n = 0; for (const x of 조각) { o.set(x, n); n += x.length; } 알림(크기); return o; }
// 알림(0~1): 받은 비율
export async function 준비(알림 = () => {}) { if (ses) return; const 온 = [0, 0], 다 = 큰것[1] + 모델[1], 셈 = i => n => { 온[i] = n; 알림((온[0] + 온[1]) / 다); };
  const [wasm, onnx, 정보] = await Promise.all([받기(큰것, 셈(0)), 받기(모델, 셈(1)), fetch('./model/model-meta.json').then(r => r.json())]); M = 정보;
  ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href; ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = wasm[0] === 0x1f && wasm[1] === 0x8b ? await new Response(new Blob([wasm]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : wasm.buffer;
  ses = await ort.InferenceSession.create(onnx, { executionProviders: ['wasm'] }); }
// 이름 → 획들 [[[x,y]..]..]
export async function 획쓰기(text, seed, bias = .5, temperature = 1) {
  const K = M.numMixtures, rng = new Prng(seed), rows = tokenize(text), U = rows.length, max = Math.max(500, U * 120), F = n => new Float32Array(n);
  const fix = { tokens: T('int64', BigInt64Array.from(rows.flat().map(BigInt)), [1, U, 4]), u: T('float32', Float32Array.from({ length: U + 1 }, (_, i) => i), [1, 1, U + 1]), mask: T('float32', F(U).fill(1), [1, U]) };
  let fe = { ...fix, x: T('float32', F(4), [1, 4]), hidden: T('float32', F(M.numLayers * M.hiddenSize), [M.numLayers, 1, M.hiddenSize]), w: T('float32', F(M.windowDim), [1, M.windowDim]), kappa: T('float32', F(M.slidingWindowK), [1, M.slidingWindowK]), pos: T('float32', F(2), [1, 2]) };
  const dots = [], parked = []; let prev = 0, run = 0;
  for (let step = 0; step < max; step++) { const o = await ses.run(fe); if (run >= 3) break;
    if (prev === 1 && U > 1) { const p = o.phi.data; let m = -Infinity; for (let i = 0; i < U; i++) if (p[i] > m) m = p[i]; if (p[U] > m) break; }
    const pen = rng.uniform() < sig(o.pen_logit.data[0] / temperature) ? 1 : 0, raw = o.mdn_raw.data; let mx = -Infinity; for (let k = 0; k < K; k++) mx = Math.max(mx, raw[k] * (1 + bias)); let sum = 0; const pi = new Float64Array(K); for (let k = 0; k < K; k++) sum += pi[k] = Math.exp(raw[k] * (1 + bias) - mx);
    let pick = rng.uniform() * sum, k = 0; for (; k < K - 1; k++) { pick -= pi[k]; if (pick <= 0) break; } const a = K + 3 * k, b = 4 * K + 3 * k, sx = Math.exp(raw[b] - bias), sy = Math.exp(raw[b + 1] - bias), sf = Math.exp(raw[b + 2] - bias), r = Math.tanh(raw[7 * K + k]);
    const z1 = rng.normal(), z2 = rng.normal(), z3 = rng.normal(), dx = raw[a] + sx * z1, dy = raw[a + 1] + r * sy * z1 + sy * Math.sqrt(1 - r * r) * z2, f = Math.min(3, Math.max(-3, raw[a + 2] + sf * z3)), d = [dx, dy, pen];
    if (f < -2.5) { parked.push(d); run++; } else { dots.push(...parked.splice(0), d); run = 0; } prev = pen; fe = { ...fix, x: T('float32', new Float32Array([dx, dy, pen, f]), [1, 4]), hidden: o.hidden_out, w: o.w_out, kappa: o.kappa_out, pos: o.pos_out }; }
  let x = 0, y = 0, c = []; const S = []; for (const [dx, dy, p] of dots) { x += dx; y += dy; c.push([x, y]); if (p) { S.push(c); c = []; } } if (c.length) S.push(c); return S.filter(s => s.length > 1);
}
