// LPC, rate/source choice and Nelder-Mead refinement for the browser.
// Mirrors timbre/lpc.py, timbre/params.py and timbre/fit.py (prepare_target).
// No DOM code; Node's tests/parity.mjs imports this file.
import { cepstralDistance, estimateRate, makeSource, powerSpectrum, render, timbreFeatures } from "./dsp.js";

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

/** K resonators from LPC of order 2K, padded and clipped like lpc.lpc_resonators. */
export function lpcResonators(segment, k, cfg) {
  let { f, q } = rootsToResonators(lpcCoefficients(segment, 2 * k), cfg.fs);
  const missing = k - f.length;
  for (let i = 0; i < missing; i++) {
    const lo = cfg.f_min_hz * 2, hi = cfg.f_max_hz / 2;
    f.push(missing === 1 ? lo : lo * (hi / lo) ** (i / (missing - 1)));
    q.push(2);
  }
  const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const pairs = f.slice(0, k).map((fi, i) => [clip(fi, cfg.f_min_hz, cfg.f_max_hz), clip(q[i], cfg.q_min, cfg.q_max)]);
  pairs.sort((x, y) => x[0] - y[0]);
  return { f: pairs.map((p) => p[0]), q: pairs.map((p) => p[1]) };
}

/** Unconstrained u (2K) -> {f, q}: sigmoid then log-scale placement inside the bounds. */
export function toPhysical(u, k, cfg) {
  const place = (v, lo, hi) => lo * (hi / lo) ** (1 / (1 + Math.exp(-v)));
  return {
    f: u.slice(0, k).map((v) => place(v, cfg.f_min_hz, cfg.f_max_hz)),
    q: u.slice(k).map((v) => place(v, cfg.q_min, cfg.q_max)),
  };
}

/** Inverse of toPhysical (fractions clipped to [1e-4, 1 - 1e-4]). */
export function toUnconstrained(f, q, cfg) {
  const logit = (v, lo, hi) => {
    const x = Math.min(1 - 1e-4, Math.max(1e-4, Math.log(v / lo) / Math.log(hi / lo)));
    return Math.log(x / (1 - x));
  };
  return [...f.map((v) => logit(v, cfg.f_min_hz, cfg.f_max_hz)), ...q.map((v) => logit(v, cfg.q_min, cfg.q_max))];
}

/** Cepstral distance between the target features and the model {f, q} with a given source. */
export function modelDistance(cfg, source, f, q, targetFeatures) {
  return cepstralDistance(timbreFeatures(render(cfg, source, f, q), cfg), targetFeatures);
}

/**
 * Rate, source type ("clicks"/"noise") and features of a target segment.
 * Clicks if the cepstral peak clears voicing_threshold; otherwise the source
 * whose LPC-fit render is closer in cepstral distance (as fit.choose_source).
 */
export function prepareTarget(segment, cfg, k) {
  const features = timbreFeatures(segment, cfg);
  const { rateHz, voiced } = estimateRate(segment, cfg);
  let sourceType = "clicks";
  if (!voiced) {
    const { f, q } = lpcResonators(segment, k, cfg);
    const dClicks = modelDistance(cfg, makeSource(cfg, rateHz, "clicks"), f, q, features);
    const dNoise = modelDistance(cfg, makeSource(cfg, rateHz, "noise"), f, q, features);
    sourceType = dClicks < dNoise ? "clicks" : "noise";
  }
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
 * Nelder-Mead simplex minimization with restarts at the best point while the
 * evaluation budget lasts. Yields to the browser every 20 evaluations and
 * reports progress via onProgress(evals, best).
 */
export async function nelderMead(fn, x0, { maxEvals = 800, step = 0.3, onProgress = () => {} } = {}) {
  const n = x0.length;
  let evals = 0, best = { x: x0.slice(), v: Infinity };
  const evaluate = async (x) => {
    const v = fn(x);
    evals++;
    if (v < best.v) best = { x: x.slice(), v };
    if (evals % 20 === 0) { onProgress(evals, best.v); await new Promise((r) => setTimeout(r, 0)); }
    return v;
  };
  const combine = (a, b, t) => a.map((ai, i) => ai + t * (b[i] - ai)); // a + t (b - a)
  while (evals < maxEvals - n - 1) {
    let simplex = [{ x: best.x.slice() }];
    for (let i = 0; i < n; i++) { const x = best.x.slice(); x[i] += step; simplex.push({ x }); }
    for (const s of simplex) s.v = await evaluate(s.x);
    const startBest = best.v;
    while (evals < maxEvals) {
      simplex.sort((a, b) => a.v - b.v);
      if (simplex[n].v - simplex[0].v < 1e-6) break;
      const centroid = simplex.slice(0, n).reduce((c, s) => c.map((ci, i) => ci + s.x[i] / n), new Array(n).fill(0));
      const worst = simplex[n];
      const reflected = combine(centroid, worst.x, -1), vr = await evaluate(reflected);
      if (vr < simplex[0].v) {
        const expanded = combine(centroid, worst.x, -2), ve = await evaluate(expanded);
        simplex[n] = ve < vr ? { x: expanded, v: ve } : { x: reflected, v: vr };
      } else if (vr < simplex[n - 1].v) {
        simplex[n] = { x: reflected, v: vr };
      } else {
        const contracted = combine(centroid, worst.x, 0.5), vc = await evaluate(contracted);
        if (vc < worst.v) simplex[n] = { x: contracted, v: vc };
        else for (let i = 1; i <= n; i++) {
          const x = combine(simplex[0].x, simplex[i].x, 0.5);
          simplex[i] = { x, v: await evaluate(x) };
        }
      }
    }
    if (best.v > startBest - 1e-6 && startBest !== Infinity) break; // a restart found nothing better
  }
  onProgress(evals, best.v);
  return { x: best.x, value: best.v, evals };
}

/**
 * Full browser fit: rate + source -> LPC -> Nelder-Mead on cepstral distance.
 * Returns {rateHz, sourceType, lpc: {f, q, distance}, refined: {f, q, distance}, evals, timeS}.
 */
export async function fitSegment(segment, k, cfg, onProgress) {
  const t0 = performance.now();
  const target = prepareTarget(segment, cfg, k);
  const init = lpcResonators(segment, k, cfg);
  const lpc = { ...init, distance: modelDistance(cfg, target.source, init.f, init.q, target.features) };
  const objective = (u) => { const p = toPhysical(u, k, cfg); return modelDistance(cfg, target.source, p.f, p.q, target.features); };
  // Two Nelder-Mead runs from the LPC start: a small initial simplex polishes a
  // good start, a large one escapes a poor start. Each gets half the budget.
  const u0 = toUnconstrained(init.f, init.q, cfg), half = Math.floor(cfg.browser_max_evals / 2);
  const small = await nelderMead(objective, u0, { maxEvals: half, step: 0.3, onProgress });
  const large = await nelderMead(objective, u0, { maxEvals: half, step: 1.0, onProgress: (n, v) => onProgress(small.evals + n, Math.min(v, small.value)) });
  const result = large.value < small.value ? large : small;
  result.evals = small.evals + large.evals;
  const p = toPhysical(result.x, k, cfg);
  const order = p.f.map((_, i) => i).sort((i, j) => p.f[i] - p.f[j]);
  const refined = { f: order.map((i) => p.f[i]), q: order.map((i) => p.q[i]), distance: result.value };
  return { rateHz: target.rateHz, sourceType: target.sourceType, lpc, refined, evals: result.evals + 1, timeS: (performance.now() - t0) / 1000 };
}
