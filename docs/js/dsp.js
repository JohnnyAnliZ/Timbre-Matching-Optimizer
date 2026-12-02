// Synth + timbre analysis. Mirrors timbre/synth.py and timbre/analysis.py.
// The synth is a click train or noise through K PARALLEL resonators:
// H(z) = sum_k g_k n_k / A_k(z), where n_k makes section k peak at gain 1
// and g_k = 10^(gainDb_k / 20) is that resonator's peak gain.
// No DOM code here, so tests/parity.mjs can import it in Node.
// `cfg` is the parsed docs/config.json.

/** One resonator's denominator [1, -2r cos(theta), r^2]; r = exp(-pi (f/Q) / fs). */
export function resonatorDenominator(f, q, fs) {
  const r = Math.exp(-Math.PI * (f / q) / fs);
  return [1, -2 * r * Math.cos(2 * Math.PI * f / fs), r * r];
}

/** Product of the resonator polynomials: the polynomial with all the poles, length 2K+1 (used by LPC tests). */
export function cascadeDenominator(fList, qList, fs) {
  let a = [1];
  for (let k = 0; k < fList.length; k++) {
    const s = resonatorDenominator(fList[k], qList[k], fs);
    const out = new Array(a.length + 2).fill(0);
    for (let i = 0; i < a.length; i++) for (let j = 0; j < 3; j++) out[i + j] += a[i] * s[j];
    a = out;
  }
  return a;
}

/**
 * Band-limited click train: equal cosine harmonics of rate up to Nyquist,
 * scaled so each click peaks at 1. Exactly periodic for any rate.
 */
export function clickTrain(n, rate, fs, phase = 0) {
  const harmonics = Math.floor(fs / 2 / rate);
  const out = new Float64Array(n);
  for (let h = 1; h <= harmonics; h++) {
    const w = 2 * Math.PI * h * rate / fs;
    for (let i = 0; i < n; i++) out[i] += Math.cos(w * (i - phase));
  }
  for (let i = 0; i < n; i++) out[i] /= harmonics;
  return out;
}

/** Seeded Gaussian white noise (mulberry32 + Box-Muller). Not the same numbers as NumPy. */
export function whiteNoise(n, seed) {
  let state = seed >>> 0;
  const uniform = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
  };
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
  return out;
}

/** Excitation of length n (default warm-up + segment): "clicks" or "noise". */
export function makeSource(cfg, rate, type, n = cfg.warmup_len + cfg.segment_len) {
  return type === "noise" ? whiteNoise(n, cfg.random_seed) : clickTrain(n, rate, cfg.fs, 0);
}

/** y = filter([gain], a, x), the same recursion as scipy.signal.lfilter. */
export function allPoleFilter(a, x, gain = 1) {
  const y = new Float64Array(x.length);
  for (let n = 0; n < x.length; n++) {
    let acc = gain * x[n];
    for (let i = 1; i < a.length && i <= n; i++) acc -= a[i] * y[n - i];
    y[n] = acc;
  }
  return y;
}

/** n = (1 - r) sqrt(1 - 2 r cos(2 theta) + r^2), so that |n / A(e^{j theta})| = 1 at the center frequency. */
export function peakNormalization(f, q, fs) {
  const r = Math.exp(-Math.PI * (f / q) / fs), theta = 2 * Math.PI * f / fs;
  return (1 - r) * Math.sqrt(1 - 2 * r * Math.cos(2 * theta) + r * r);
}

/** Numerator of each section: g_k n_k (gainDb defaults to 0 dB each). */
export function sectionGains(fList, qList, gainDb, fs) {
  return fList.map((f, k) => 10 ** ((gainDb ? gainDb[k] : 0) / 20) * peakNormalization(f, qList[k], fs));
}

/** Sum of each resonator's output (parallel bank); keep the last `keep` samples (steady state). */
export function render(cfg, source, fList, qList, gainDb = null, keep = cfg.segment_len) {
  const out = new Float64Array(source.length);
  sectionGains(fList, qList, gainDb, cfg.fs).forEach((g, k) => {
    const y = allPoleFilter(resonatorDenominator(fList[k], qList[k], cfg.fs), source, g);
    for (let i = 0; i < out.length; i++) out[i] += y[i];
  });
  return out.subarray(out.length - keep);
}

/** In-place iterative radix-2 complex FFT (length must be a power of two). */
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(ang * k), wi = Math.sin(ang * k);
        const a = i + k, b = a + len / 2;
        const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
      }
    }
  }
}

/** Hann-windowed (symmetric), zero-padded power spectrum: n_fft/2 + 1 bins. */
export function powerSpectrum(segment, cfg) {
  const n = segment.length, nfft = cfg.n_fft;
  const re = new Float64Array(nfft), im = new Float64Array(nfft);
  for (let i = 0; i < n; i++) re[i] = segment[i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1)));
  fft(re, im);
  const power = new Float64Array(nfft / 2 + 1);
  for (let i = 0; i < power.length; i++) power[i] = re[i] * re[i] + im[i] * im[i];
  return power;
}

const hzToMel = (f) => 2595 * Math.log10(1 + f / 700);
const melToHz = (m) => 700 * (10 ** (m / 2595) - 1);

/** n_mels + 2 equally spaced mel points in Hz (band edges and centers). */
function bandEdgesHz(cfg) {
  const lo = hzToMel(cfg.mel_fmin_hz), hi = hzToMel(cfg.mel_fmax_hz), n = cfg.n_mels + 2;
  return Array.from({ length: n }, (_, i) => melToHz(lo + (hi - lo) * i / (n - 1)));
}

let bankCache = null;
/** Triangle mel filters, each row summing to 1, stored as {start, weights} per band. */
export function melFilterbank(cfg) {
  if (bankCache && bankCache.cfg === cfg) return bankCache.bank;
  const edges = bandEdgesHz(cfg), binHz = cfg.fs / cfg.n_fft, bins = cfg.n_fft / 2 + 1;
  const bank = [];
  for (let m = 0; m < cfg.n_mels; m++) {
    const [lo, c, hi] = [edges[m], edges[m + 1], edges[m + 2]];
    const w = [];
    let start = -1, sum = 0;
    for (let b = 0; b < bins; b++) {
      const v = Math.max(0, Math.min((b * binHz - lo) / (c - lo), (hi - b * binHz) / (hi - c)));
      if (v > 0) { if (start < 0) start = b; w.push(v); sum += v; } else if (start >= 0) break;
    }
    bank.push({ start, weights: w.map((v) => v / sum) });
  }
  bankCache = { cfg, bank };
  return bank;
}

/** Orthonormal DCT-II basis row n evaluated at a (possibly fractional) band position. */
export function dctBasis(n, position, nIn) {
  return n === 0 ? Math.sqrt(1 / nIn) : Math.sqrt(2 / nIn) * Math.cos(Math.PI * n * (position + 0.5) / nIn);
}

/** Unliftered mel cepstrum c0..cL of a segment. */
export function melCepstrum(segment, cfg) {
  const power = powerSpectrum(segment, cfg);
  const energies = melFilterbank(cfg).map(({ start, weights }) =>
    weights.reduce((acc, w, i) => acc + w * power[start + i], 0));
  const floor = cfg.log_floor_rel * Math.max(...energies);
  const logMel = energies.map((e) => Math.log(e + floor));
  const c = new Float64Array(cfg.n_ceps + 1);
  for (let n = 0; n <= cfg.n_ceps; n++) {
    for (let m = 0; m < cfg.n_mels; m++) c[n] += dctBasis(n, m, cfg.n_mels) * logMel[m];
  }
  return c;
}

/** Sinusoidal lifter weights for c1..cL. */
export function lifterWeights(cfg) {
  const L = cfg.lifter;
  return Array.from({ length: cfg.n_ceps }, (_, i) => 1 + 0.5 * L * Math.sin(Math.PI * (i + 1) / L));
}

/** Liftered c1..cL: the vector compared by cepstralDistance. */
export function timbreFeatures(segment, cfg) {
  const c = melCepstrum(segment, cfg);
  return lifterWeights(cfg).map((w, i) => c[i + 1] * w);
}

/** Euclidean distance between two feature vectors (gain- and mostly pitch-invariant). */
export function cepstralDistance(a, b) {
  let s = 1e-12;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}

/**
 * Real cepstrum (inverse FFT of the log power spectrum), n_fft values; index =
 * quefrency in samples. A click train with period P samples peaks at index P.
 * Mirrors analysis.real_cepstrum (low floor rate_log_floor_rel).
 */
export function realCepstrum(segment, cfg) {
  const power = powerSpectrum(segment, cfg), nfft = cfg.n_fft;
  let max = 0;
  for (const p of power) max = Math.max(max, p);
  const re = new Float64Array(nfft), im = new Float64Array(nfft);
  for (let i = 0; i <= nfft / 2; i++) {
    re[i] = Math.log(power[i] + cfg.rate_log_floor_rel * max);
    if (i > 0 && i < nfft / 2) re[nfft - i] = re[i];
  }
  fft(re, im); // The log spectrum is real and even, so a forward FFT / n is the inverse FFT.
  return re.map((v) => v / nfft);
}

/**
 * Click rate from the real-cepstrum peak between fs/rate_max and fs/rate_min,
 * with the same multiple-period (octave error) check and parabolic refinement
 * as analysis.estimate_rate. Returns {rateHz, peak, peakIndex, voiced}.
 */
export function estimateRate(segment, cfg) {
  const ceps = realCepstrum(segment, cfg);
  const qLo = Math.ceil(cfg.fs / cfg.rate_max_hz), qHi = Math.floor(cfg.fs / cfg.rate_min_hz);
  let tallest = qLo;
  for (let q = qLo; q <= qHi; q++) if (ceps[q] > ceps[tallest]) tallest = q;
  let peak = tallest;
  for (let d = 2; d <= 6; d++) {
    const guess = Math.round(tallest / d);
    if (guess - 1 < qLo) break;
    let cand = guess - 1;
    for (let q = guess; q <= guess + 1; q++) if (ceps[q] > ceps[cand]) cand = q;
    if (ceps[cand] >= cfg.subharmonic_ratio * ceps[tallest]) peak = cand;
  }
  const [l, m, r] = [ceps[peak - 1], ceps[peak], ceps[peak + 1]];
  const curve = l - 2 * m + r;
  const offset = Math.min(0.5, Math.max(-0.5, curve < 0 ? 0.5 * (l - r) / curve : 0)); // vertex between neighbours
  return { rateHz: cfg.fs / (peak + offset), peak: m, peakIndex: peak, voiced: m >= cfg.voicing_threshold };
}

/** Smooth envelope in dB from c0..cL at envelope_points positions; returns {freqs, db}. */
export function logEnvelopeDb(c, cfg) {
  const n = cfg.envelope_points, M = cfg.n_mels;
  const centers = bandEdgesHz(cfg).slice(1, -1).map(hzToMel);
  const freqs = [], db = [];
  for (let i = 0; i < n; i++) {
    const pos = (M - 1) * i / (n - 1), lo = Math.min(Math.floor(pos), M - 2);
    freqs.push(melToHz(centers[lo] + (centers[lo + 1] - centers[lo]) * (pos - lo)));
    let v = 0;
    for (let k = 0; k < c.length; k++) v += c[k] * dctBasis(k, pos, M);
    db.push(10 * v / Math.LN10);
  }
  return { freqs, db };
}

/** Power spectrum in dB at the given frequencies (max over each frequency's bin range). */
export function logSpectrumDb(segment, cfg, freqs) {
  const power = powerSpectrum(segment, cfg), binHz = cfg.fs / cfg.n_fft;
  let max = 0;
  for (const p of power) max = Math.max(max, p);
  const out = [];
  for (let i = 0; i < freqs.length; i++) {
    const a = i === 0 ? freqs[0] : (freqs[i - 1] + freqs[i]) / 2;
    const b = i === freqs.length - 1 ? freqs[i] : (freqs[i] + freqs[i + 1]) / 2;
    const lo = Math.floor(a / binHz), hi = Math.max(lo + 1, Math.ceil(b / binHz));
    let best = -Infinity;
    for (let k = lo; k < hi; k++) best = Math.max(best, 10 * Math.log10(power[k] + cfg.rate_log_floor_rel * max));
    out.push(best);
  }
  return out;
}

/**
 * Hilbert envelope with the mean removed (as analysis.amplitude_envelope):
 * FFT zero-padded to n_fft, keep DC and Nyquist, double bins 1..n/2-1, zero
 * the negative half, inverse FFT, magnitude.
 */
export function amplitudeEnvelope(segment, cfg) {
  const n = cfg.n_fft, re = new Float64Array(n), im = new Float64Array(n);
  re.set(segment);
  fft(re, im);
  for (let i = 1; i < n; i++) {
    const w = i < n / 2 ? 2 : i === n / 2 ? 1 : 0;
    re[i] *= w; im[i] *= w;
  }
  // Inverse FFT via the conjugate trick: ifft(x) = conj(fft(conj(x))) / n.
  for (let i = 0; i < n; i++) im[i] = -im[i];
  fft(re, im);
  const env = Array.from({ length: segment.length }, (_, i) => Math.hypot(re[i], im[i]) / n);
  const mean = env.reduce((a, v) => a + v, 0) / env.length;
  return env.map((v) => v - mean);
}

/**
 * Pulse rate from the envelope's normalized autocorrelation (as
 * analysis.envelope_rate): search after rho's first dip, take the first local
 * maximum reaching subharmonic_ratio times the tallest, refine with a
 * parabola. Returns {rateHz, confidence} (confidence 0 when there is no peak).
 */
export function envelopeRate(segment, cfg) {
  const env = amplitudeEnvelope(segment, cfg), n = env.length;
  const lagLo = Math.ceil(cfg.fs / cfg.rate_max_hz), lagHi = Math.min(Math.floor(cfg.fs / cfg.rate_min_hz), Math.floor(n / 2));
  const rho = new Float64Array(lagHi + 2);
  rho[0] = 1;
  for (let lag = 1; lag <= lagHi + 1; lag++) {
    let ab = 0, aa = 0, bb = 0;
    for (let i = 0; i + lag < n; i++) { ab += env[i] * env[i + lag]; aa += env[i] * env[i]; bb += env[i + lag] * env[i + lag]; }
    rho[lag] = ab / Math.max(Math.sqrt(aa * bb), 1e-30);
  }
  let firstDip = 1;
  while (firstDip < lagHi && !(rho[firstDip] <= rho[firstDip - 1] && rho[firstDip] < rho[firstDip + 1])) firstDip++;
  const peaks = [];
  for (let lag = Math.max(lagLo, firstDip + 1); lag <= lagHi; lag++) if (rho[lag] > rho[lag - 1] && rho[lag] >= rho[lag + 1]) peaks.push(lag);
  const tallest = peaks.reduce((m, lag) => Math.max(m, rho[lag]), 0);
  if (tallest <= 0) return { rateHz: NaN, confidence: 0 };
  const peak = peaks.find((lag) => rho[lag] >= cfg.subharmonic_ratio * tallest);
  const [l, m, r] = [rho[peak - 1], rho[peak], rho[peak + 1]];
  const curve = l - 2 * m + r;
  const offset = Math.min(0.5, Math.max(-0.5, curve < 0 ? 0.5 * (l - r) / curve : 0));
  return { rateHz: cfg.fs / (peak + offset), confidence: m };
}
