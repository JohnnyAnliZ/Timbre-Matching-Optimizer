// Differentiable cepstral-distance loss in TensorFlow.js, and Adam refinement.
//
// The browser cannot afford to differentiate through a full render + FFT on
// TF.js's CPU backend (and TF.js core has no FFT gradients). Instead we use
// that the mel band energies of the model are LINEAR in its power response
// |H(w)|^2 on a fixed frequency grid, H(w) = sum_k g_k n_k / A_k(e^jw) for
// the parallel resonator bank (see dsp.js):
//
//   E_m = sum_g M[m, g] |H(w_g)|^2,
//   M[m, g] = sum_b mel[m, b] (|W(w_b - w_g)|^2 + |W(w_b + w_g)|^2) * weight_g
//
// where W is the Hann window's spectrum (closed form below) and b runs over FFT bins.
//   clicks: w_g are the harmonics h * rate. The source is a sum of equal
//           cosines, so this is the exact windowed power spectrum, except for
//           cross terms between harmonics, which are tiny because harmonics
//           (>= 50 Hz apart) are far outside the window's ~16 Hz main lobe.
//   noise:  w_g is a grid of one point per FFT bin, giving the EXPECTED
//           spectrum of filtered white noise (a smoother objective than one
//           noise realization; the reported distance still uses the realization).
// M is precomputed once per fit in float64; each step is then a sum of K
// resonator responses and one matrix product with M for all starts at once
// ([S x G] times [G x n_mels]), with exact tf.grad gradients. Then log, DCT,
// lifter and distance as in analysis.timbre_features.
// No DOM code here, so tests/parity.mjs can import it in Node.
import * as tf from "../vendor/tf.js";
import { dctBasis, lifterWeights, melFilterbank } from "./dsp.js";

let ready = null;
/** Select the plain-JavaScript CPU backend once (float32 everywhere). */
export function initTf() {
  ready ||= tf.setBackend("cpu").then(() => tf.ready());
  return ready;
}

/**
 * |W(nu)|^2 for the symmetric Hann window of length L, from its closed form:
 * w[m] = 0.5 - 0.25 e^{j a m} - 0.25 e^{-j a m} with a = 2 pi / (L - 1), so
 * W(nu) = 0.5 D(nu) - 0.25 D(nu - a) - 0.25 D(nu + a), where
 * D(nu) = sum_{m<L} e^{-j nu m} = e^{-j nu (L-1)/2} sin(L nu / 2) / sin(nu / 2).
 */
function hannPower(nu, L) {
  const a = 2 * Math.PI / (L - 1);
  let re = 0, im = 0;
  for (const [weight, x] of [[0.5, nu], [-0.25, nu - a], [-0.25, nu + a]]) {
    const s = Math.sin(x / 2);
    const magnitude = Math.abs(s) < 1e-12 ? L : Math.sin(L * x / 2) / s;
    re += weight * magnitude * Math.cos(-x * (L - 1) / 2);
    im += weight * magnitude * Math.sin(-x * (L - 1) / 2);
  }
  return re * re + im * im;
}

/**
 * The [n_mels x G] matrix M above, for grid frequencies `omegas` (radians per
 * sample) with integration weights. Only FFT bins within +-40 bins of +-w_g
 * contribute (the Hann spectrum is below -100 dB beyond that).
 */
function bandEnergyMatrix(cfg, omegas, weights) {
  const nBins = cfg.n_fft / 2 + 1, binW = 2 * Math.PI / cfg.n_fft, L = cfg.segment_len;
  const melDense = melFilterbank(cfg).map(({ start, weights: w }) => {
    const row = new Float64Array(nBins);
    w.forEach((v, i) => (row[start + i] = v));
    return row;
  });
  const out = new Float32Array(cfg.n_mels * omegas.length);
  omegas.forEach((omega, g) => {
    // Images of the grid line at +omega, -omega and 2 pi - omega (real signal, periodic spectrum).
    for (const center of [omega, -omega, 2 * Math.PI - omega]) {
      const mid = Math.round(center / binW);
      for (let b = Math.max(0, mid - 40); b <= Math.min(nBins - 1, mid + 40); b++) {
        const p = hannPower(b * binW - center, L) * weights[g];
        for (let m = 0; m < cfg.n_mels; m++) if (melDense[m][b]) out[m * omegas.length + g] += melDense[m][b] * p;
      }
    }
  });
  return tf.tensor2d(out, [cfg.n_mels, omegas.length]);
}

/** Grid frequencies and weights: the harmonics of the click rate, or a fine grid for noise. */
function frequencyGrid(cfg, sourceType, rateHz) {
  if (sourceType === "noise") {
    // One point per FFT bin over [0, pi]. The windowed segment (segment_len
    // <= n_fft samples) has a power spectrum that is fully determined by its
    // n_fft-point samples, so a finer grid changes the loss by ~1e-7 (and the
    // gradient by < 0.1%) while costing proportionally more per Adam step.
    const count = cfg.n_fft / 2 + 1;
    const omegas = Array.from({ length: count }, (_, g) => Math.PI * g / (count - 1));
    return { omegas, weights: omegas.map((_, g) => (g === 0 || g === count - 1 ? 0.5 : 1)) };
  }
  const harmonics = Math.floor(cfg.fs / 2 / rateHz); // as dsp.clickTrain
  const omegas = Array.from({ length: harmonics }, (_, i) => 2 * Math.PI * (i + 1) * rateHz / cfg.fs);
  return { omegas, weights: omegas.map(() => 1) };
}

/**
 * u [S, 3K-1] (one row per start) -> {f, q, gainDb} tensors [S, K], as
 * params.to_physical: f log-scaled in its bounds, Q log-scaled in
 * [q_min, f / min_bandwidth_hz], gains of resonators 2..K in
 * +-gain_range_db (resonator 1 fixed at 0 dB).
 */
function toPhysicalTf(u, k, cfg) {
  const col = (first, count) => tf.slice(u, [0, first], [-1, count]);
  const f = tf.exp(tf.add(Math.log(cfg.f_min_hz), tf.mul(tf.sigmoid(col(0, k)), Math.log(cfg.f_max_hz / cfg.f_min_hz))));
  const logCeiling = tf.log(tf.div(f, cfg.min_bandwidth_hz * cfg.q_min)); // log(q_ceiling / q_min)
  const q = tf.exp(tf.add(Math.log(cfg.q_min), tf.mul(tf.sigmoid(col(k, k)), logCeiling)));
  const first = tf.zeros([u.shape[0], 1]);
  if (k === 1) return { f, q, gainDb: first };
  const others = tf.add(-cfg.gain_range_db, tf.mul(tf.sigmoid(col(2 * k, k - 1)), 2 * cfg.gain_range_db));
  return { f, q, gainDb: tf.concat([first, others], 1) };
}

/**
 * Build loss(u) for K resonators, a fixed source (type and rate) and target
 * features (liftered c1..cL). u is [S, 3K-1], one row per start; loss(u)
 * returns the S cepstral distances. Returns {loss, dispose}.
 */
export function makeTfLoss(cfg, k, { sourceType, rateHz }, targetFeatures) {
  const { omegas, weights } = frequencyGrid(cfg, sourceType, rateHz);
  const M = bandEnergyMatrix(cfg, omegas, weights);
  const row = (fn) => tf.tensor2d(omegas.map(fn), [1, omegas.length]); // [1, G], broadcast over starts
  const cos1 = row(Math.cos), sin1 = row(Math.sin);
  const cos2 = row((w) => Math.cos(2 * w)), sin2 = row((w) => Math.sin(2 * w));
  const dctRows = new Float32Array(cfg.n_ceps * cfg.n_mels);
  for (let n = 1; n <= cfg.n_ceps; n++) for (let m = 0; m < cfg.n_mels; m++) dctRows[(n - 1) * cfg.n_mels + m] = dctBasis(n, m, cfg.n_mels);
  const dct = tf.tensor2d(dctRows, [cfg.n_ceps, cfg.n_mels]);
  const lifter = tf.tensor2d(lifterWeights(cfg), [1, cfg.n_ceps]), target = tf.tensor2d(targetFeatures, [1, cfg.n_ceps]);

  function loss(u) {
    const { f, q, gainDb } = toPhysicalTf(u, k, cfg);
    // Section k: A_k = 1 + a1 e^-jw + a2 e^-2jw, r = exp(-pi (f/Q) / fs), a1 = -2 r cos(theta), a2 = r^2,
    // numerator c_k = g_k n_k with n_k = (1 - r) sqrt(1 - 2 r cos(2 theta) + r^2) (unit gain at the peak).
    const theta = tf.mul(f, 2 * Math.PI / cfg.fs);
    const r = tf.exp(tf.mul(tf.div(f, q), -Math.PI / cfg.fs));
    const a1 = tf.mul(tf.mul(r, tf.cos(theta)), -2), a2 = tf.square(r);
    const norm = tf.mul(tf.sub(1, r), tf.sqrt(tf.add(tf.sub(1, tf.mul(tf.mul(r, 2), tf.cos(tf.mul(theta, 2)))), a2)));
    const c = tf.mul(tf.pow(10, tf.div(gainDb, 20)), norm);
    // H(w) = sum_k c_k / A_k = sum_k c_k conj(A_k) / |A_k|^2, as real and imaginary parts, [S, G].
    let hRe = null, hIm = null;
    for (let i = 0; i < k; i++) {
      const pick = (t) => tf.slice(t, [0, i], [-1, 1]); // [S, 1]
      const s1 = pick(a1), s2 = pick(a2), ci = pick(c);
      const aRe = tf.add(1, tf.add(tf.mul(s1, cos1), tf.mul(s2, cos2)));
      const aIm = tf.neg(tf.add(tf.mul(s1, sin1), tf.mul(s2, sin2)));
      const scale = tf.div(ci, tf.add(tf.square(aRe), tf.square(aIm)));
      const re = tf.mul(scale, aRe), im = tf.neg(tf.mul(scale, aIm));
      hRe = hRe ? tf.add(hRe, re) : re;
      hIm = hIm ? tf.add(hIm, im) : im;
    }
    const power = tf.add(tf.square(hRe), tf.square(hIm));
    const energies = tf.matMul(power, M, false, true); // [S, n_mels]
    const logMel = tf.log(tf.add(energies, tf.mul(tf.max(energies, 1, true), cfg.log_floor_rel)));
    const features = tf.mul(tf.matMul(logMel, dct, false, true), lifter); // [S, n_ceps]
    return tf.sqrt(tf.add(tf.sum(tf.square(tf.sub(features, target)), 1), 1e-12));
  }

  const dispose = () => [M, cos1, sin1, cos2, sin2, dct, lifter, target].forEach((t) => t.dispose());
  return { loss, dispose };
}

/** Loss value and gradient at one point u (plain array), for the parity test. */
export function valueAndGrad(cfg, k, source, targetFeatures, u) {
  const { loss, dispose } = makeTfLoss(cfg, k, source, targetFeatures);
  const { value, grad } = tf.tidy(() => tf.valueAndGrad((x) => tf.sum(loss(x)))(tf.tensor2d([u])));
  const out = { value: value.dataSync()[0], grad: Array.from(grad.dataSync()) };
  value.dispose(); grad.dispose(); dispose();
  return out;
}

/**
 * Adam from several starts at once, with exact TF.js gradients.
 * starts: array of u vectors (each 3K-1 long). All starts are one [S, 3K-1]
 * variable and Adam minimizes the sum of their distances; Adam's update is
 * per parameter, so each start follows its own independent trajectory. The
 * learning rate follows a cosine decay from learningRate to learningRate /
 * 100. Keeps the best point seen by each start; yields to the browser every
 * 10 steps and reports onProgress(step, bestValue over all starts).
 * Returns {u, value} of the best start, plus every start's best value (values) and steps.
 */
export async function adamRefine(cfg, k, source, targetFeatures, starts, { steps, learningRate, onProgress = () => {} }) {
  await initTf();
  const { loss, dispose } = makeTfLoss(cfg, k, source, targetFeatures);
  const u = tf.variable(tf.tensor2d(starts));
  const optimizer = tf.train.adam(learningRate);
  const best = starts.map((s) => ({ u: s.slice(), value: Infinity }));
  const n = starts[0].length;
  for (let step = 1; step <= steps; step++) {
    const progress = (step - 1) / Math.max(1, steps - 1);
    optimizer.learningRate = learningRate * (0.01 + 0.99 * 0.5 * (1 + Math.cos(Math.PI * progress)));
    const current = u.dataSync().slice();
    let perStart = null;
    const cost = optimizer.minimize(() => {
      const d = loss(u);
      perStart = tf.keep(d.clone());
      return tf.sum(d);
    }, true, [u]);
    const values = perStart.dataSync(); // distances at `current`, before this update
    perStart.dispose(); cost.dispose();
    values.forEach((v, i) => {
      if (Number.isFinite(v) && v < best[i].value) best[i] = { u: Array.from(current.subarray(i * n, (i + 1) * n)), value: v };
    });
    if (step % 10 === 0) { onProgress(step, Math.min(...best.map((b) => b.value))); await new Promise((r) => setTimeout(r, 0)); }
  }
  const winner = best.reduce((a, b) => (b.value < a.value ? b : a));
  onProgress(steps, winner.value);
  u.dispose(); optimizer.dispose(); dispose();
  return { u: winner.u, value: winner.value, values: best.map((b) => b.value), steps };
}
