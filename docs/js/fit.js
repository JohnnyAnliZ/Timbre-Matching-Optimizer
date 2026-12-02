// LPC, rate/source choice and the browser fit (LPC start, then Adam via tfloss.js).
// Mirrors timbre/lpc.py, timbre/params.py and timbre/fit.py (prepare_target).
// No DOM code; Node's tests/parity.mjs imports this file.
import { cepstralDistance, envelopeRate, estimateRate, makeSource, powerSpectrum, render, timbreFeatures } from "./dsp.js";
import { adamRefine } from "./tfloss.js";

/** r[k] = sum_n x[n] x[n+k], k = 0..maxLag. */
export function autocorrelation(x, maxLag) {
  const r = new Float64Array(maxLag + 1);
  for (let k = 0; k <= maxLag; k++) for (let n = 0; n + k < x.length; n++) r[k] += x[n] * x[n + k];
  return r;
}

/** Levinson-Durbin: solve the LPC normal equations. Returns [1, a1, ..., a_order]. */
export function levinsonDurbin(r, order) {
  let a = new Float64Array(order + 1);
  a[0] = 1;
  let error = r[0];
  for (let i = 1; i <= order; i++) {
    let acc = r[i];
    for (let j = 1; j < i; j++) acc += a[j] * r[i - j];
    const reflection = -acc / error; // unexplained lag-i correlation
    const prev = a.slice();
    for (let j = 1; j < i; j++) a[j] = prev[j] + reflection * prev[i - j];
    a[i] = reflection;
    error *= 1 - reflection * reflection;
  }
  return a;
}

/** LPC polynomial of a Hann-windowed segment (with a tiny white-noise correction). */
export function lpcCoefficients(segment, order) {
  const n = segment.length;
  const x = Float64Array.from(segment, (v, i) => v * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1))));
  const r = autocorrelation(x, order);
  r[0] *= 1 + 1e-9;
  return levinsonDurbin(r, order);
}

/**
 * Roots of the monic polynomial a[0] z^p + ... + a[p] by Durand-Kerner
 * iteration (all roots updated together). Returns [re, im] pairs.
 */
export function polynomialRoots(a) {
  const p = a.length - 1;
  let roots = Array.from({ length: p }, (_, i) => {
    const ang = 2 * Math.PI * i / p + 0.4; // spread starting points on a circle
    return [0.9 * Math.cos(ang), 0.9 * Math.sin(ang)];
  });
  const mul = (x, y) => [x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]];
  const div = (x, y) => { const d = y[0] * y[0] + y[1] * y[1]; return [(x[0] * y[0] + x[1] * y[1]) / d, (x[1] * y[0] - x[0] * y[1]) / d]; };
  for (let iter = 0; iter < 500; iter++) {
    let change = 0;
    roots = roots.map((z, i) => {
      let value = [a[0], 0];
      for (let k = 1; k <= p; k++) value = [value[0] * z[0] - value[1] * z[1] + a[k], value[0] * z[1] + value[1] * z[0]];
      let denom = [a[0], 0];
      roots.forEach((w, j) => { if (j !== i) denom = mul(denom, [z[0] - w[0], z[1] - w[1]]); });
      const step = div(value, denom);
      change = Math.max(change, Math.hypot(step[0], step[1]));
      return [z[0] - step[0], z[1] - step[1]];
    });
    if (change < 1e-14) break;
  }
  return roots;
}

/** Complex root pairs -> {f, q} sorted by frequency (inverse of the synth's pole placement). */
export function rootsToResonators(a, fs) {
  const out = polynomialRoots(a).filter(([, im]) => im > 1e-9).map(([re, im]) => {
    const f = Math.atan2(im, re) * fs / (2 * Math.PI);
    const bandwidth = -Math.log(Math.hypot(re, im)) * fs / Math.PI;
    return { f, q: f / Math.max(bandwidth, 1e-9) };
  });
  out.sort((x, y) => x.f - y.f);
  return { f: out.map((r) => r.f), q: out.map((r) => r.q) };
}

/** K resonators {f, q, g (dB, resonator 1 = 0)} from LPC of order 2K, padded and clipped like lpc.lpc_resonators. */
export function lpcResonators(segment, k, cfg) {
  const a = lpcCoefficients(segment, 2 * k);
  let { f, q } = rootsToResonators(a, cfg.fs);
  const missing = k - f.length;
  for (let i = 0; i < missing; i++) {
    const lo = cfg.f_min_hz * 2, hi = cfg.f_max_hz / 2;
    f.push(missing === 1 ? lo : lo * (hi / lo) ** (i / (missing - 1)));
    q.push(2);
  }
  const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const pairs = f.slice(0, k).map((fi, i) => {
    const fc = clip(fi, cfg.f_min_hz, cfg.f_max_hz);
    return [fc, clip(q[i], cfg.q_min, fc / cfg.min_bandwidth_hz)];
  });
  pairs.sort((x, y) => x[0] - y[0]);
  // Gains: the LPC model's |1 / A(e^jw)| at each resonator, in dB relative to resonator 1.
  const responseDb = pairs.map(([fc]) => {
    const w = 2 * Math.PI * fc / cfg.fs;
    let re = 0, im = 0;
    a.forEach((ai, i) => { re += ai * Math.cos(w * i); im -= ai * Math.sin(w * i); });
    return -20 * Math.log10(Math.max(Math.hypot(re, im), 1e-12));
  });
  const g = responseDb.map((d) => clip(d - responseDb[0], -cfg.gain_range_db, cfg.gain_range_db));
  return { f: pairs.map((p) => p[0]), q: pairs.map((p) => p[1]), g };
}

/** Largest allowed Q at frequency f: every resonator is at least min_bandwidth_hz wide. */
export const qCeiling = (f, cfg) => f / cfg.min_bandwidth_hz;

/**
 * Unconstrained u (3K-1) -> {f, q, g} as params.to_physical: f log-scaled in
 * its bounds, Q log-scaled in [q_min, f / min_bandwidth_hz], gains of
 * resonators 2..K in +-gain_range_db relative to resonator 1 (g[0] = 0).
 */
export function toPhysical(u, k, cfg) {
  const sigmoid = (v) => 1 / (1 + Math.exp(-v));
  const f = u.slice(0, k).map((v) => cfg.f_min_hz * (cfg.f_max_hz / cfg.f_min_hz) ** sigmoid(v));
  const q = u.slice(k, 2 * k).map((v, i) => cfg.q_min * (qCeiling(f[i], cfg) / cfg.q_min) ** sigmoid(v));
  const g = [0, ...u.slice(2 * k).map((v) => -cfg.gain_range_db + 2 * cfg.gain_range_db * sigmoid(v))];
  return { f, q, g };
}

/** Inverse of toPhysical (fractions clipped to [1e-4, 1 - 1e-4]; gains taken relative to resonator 1). */
export function toUnconstrained(f, q, g, cfg) {
  const logit = (x) => { x = Math.min(1 - 1e-4, Math.max(1e-4, x)); return Math.log(x / (1 - x)); };
  return [
    ...f.map((v) => logit(Math.log(v / cfg.f_min_hz) / Math.log(cfg.f_max_hz / cfg.f_min_hz))),
    ...q.map((v, i) => logit(Math.log(v / cfg.q_min) / Math.log(qCeiling(f[i], cfg) / cfg.q_min))),
    ...g.slice(1).map((v) => logit((v - g[0] + cfg.gain_range_db) / (2 * cfg.gain_range_db))),
  ];
}

/** Cepstral distance between the target features and the model {f, q, g} with a given source. */
export function modelDistance(cfg, source, f, q, g, targetFeatures) {
  return cepstralDistance(timbreFeatures(render(cfg, source, f, q, g), cfg), targetFeatures);
}

/**
 * Source type and click rate, as fit.choose_excitation: two rate detectors
 * (cepstrum, confident above voicing_threshold; amplitude envelope, confident
 * above envelope_threshold).
 *   cepstrum confident, envelope not or agreeing (< 50 cents) -> clicks at the cepstral rate
 *   only the envelope confident                              -> clicks at the envelope rate
 *   both confident, disagreeing                              -> clicks at either rate
 *   neither, weak cepstral rate < weak_cepstrum_min_rate_hz  -> noise
 *   neither                                                  -> clicks at the cepstral rate, or noise
 * Two candidates are settled by rendering the LPC fit with each and keeping
 * the smaller cepstral distance. Returns {sourceType, rateHz}.
 */
export function chooseExcitation(segment, features, k, cfg) {
  const cep = estimateRate(segment, cfg), env = envelopeRate(segment, cfg);
  const envOk = env.confidence >= cfg.envelope_threshold;
  const agree = envOk && Math.abs(1200 * Math.log2(cep.rateHz / env.rateHz)) < 50;
  if (cep.voiced && (agree || !envOk)) return { sourceType: "clicks", rateHz: cep.rateHz };
  if (envOk && !cep.voiced) return { sourceType: "clicks", rateHz: env.rateHz };
  if (!cep.voiced && cep.rateHz < cfg.weak_cepstrum_min_rate_hz) return { sourceType: "noise", rateHz: cep.rateHz };
  const candidates = cep.voiced
    ? [{ sourceType: "clicks", rateHz: cep.rateHz }, { sourceType: "clicks", rateHz: env.rateHz }]
    : [{ sourceType: "clicks", rateHz: cep.rateHz }, { sourceType: "noise", rateHz: cep.rateHz }];
  const init = lpcResonators(segment, k, cfg);
  const distance = (c) => modelDistance(cfg, makeSource(cfg, c.rateHz, c.sourceType), init.f, init.q, init.g, features);
  return distance(candidates[0]) <= distance(candidates[1]) ? candidates[0] : candidates[1];
}

/** Excitation, source signal and features of a target segment (as fit.prepare_target). */
export function prepareTarget(segment, cfg, k) {
  const features = timbreFeatures(segment, cfg);
  const { sourceType, rateHz } = chooseExcitation(segment, features, k, cfg);
  return { features, rateHz, sourceType, source: makeSource(cfg, rateHz, sourceType) };
}

/**
 * Start index of a loud, steady segment_len window inside a longer selection,
 * like io.pick_steady_segment: windows hop a quarter segment, keep those with
 * at least the median energy, and take the one whose two halves have the most
 * similar (level-normalized) spectra. Spectra here are zero-padded to n_fft,
 * so the choice can differ slightly from Python's.
 */
export function pickSteadySegment(x, cfg) {
  const len = cfg.segment_len, hop = len / 4, half = len / 2;
  const shape = (seg) => { const p = powerSpectrum(seg, cfg).map(Math.sqrt); const s = p.reduce((a, b) => a + b, 1e-12); return p.map((v) => v / s); };
  const windows = [];
  for (let s = 0; s + len <= x.length; s += hop) windows.push({ s, e: x.subarray(s, s + len).reduce((a, v) => a + v * v, 0) });
  const energies = windows.map((w) => w.e).sort((a, b) => a - b);
  const median = energies[Math.floor(energies.length / 2)];
  let best = { s: 0, flux: Infinity };
  for (const w of windows.filter((w) => w.e >= median)) {
    const a = shape(x.subarray(w.s, w.s + half)), b = shape(x.subarray(w.s + half, w.s + len));
    const flux = a.reduce((acc, v, i) => acc + Math.abs(v - b[i]), 0);
    if (flux < best.flux) best = { s: w.s, flux };
  }
  return best.s;
}

/**
 * Full browser fit: rate + source -> LPC -> Adam on the cepstral distance with
 * exact TensorFlow.js gradients (tfloss.js). The reported distance is the
 * float64 time-domain loss (modelDistance), the same one Python reports.
 * Returns {rateHz, sourceType, lpc: {f, q, g, distance}, refined: {f, q, g, distance}, steps, timeS};
 * g = peak gains in dB, the loudest resonator at 0 dB.
 */
export async function fitSegment(segment, k, cfg, onProgress) {
  const t0 = performance.now();
  const target = prepareTarget(segment, cfg, k);
  const init = lpcResonators(segment, k, cfg);
  const lpc = { ...init, distance: modelDistance(cfg, target.source, init.f, init.q, init.g, target.features) };
  const result = await adamRefine(cfg, k, { sourceType: target.sourceType, rateHz: target.rateHz }, target.features,
    toUnconstrained(init.f, init.q, init.g, cfg), { steps: cfg.browser_adam_steps, learningRate: cfg.browser_adam_lr, onProgress });
  const p = toPhysical(result.u, k, cfg);
  const order = p.f.map((_, i) => i).sort((i, j) => p.f[i] - p.f[j]);
  const loudest = Math.max(...p.g);
  const f = order.map((i) => p.f[i]), q = order.map((i) => p.q[i]), g = order.map((i) => p.g[i] - loudest);
  const refined = { f, q, g, distance: modelDistance(cfg, target.source, f, q, g, target.features) };
  return { rateHz: target.rateHz, sourceType: target.sourceType, lpc, refined, steps: result.steps, timeS: (performance.now() - t0) / 1000 };
}
