// Checks docs/js/*.js against Python reference outputs in tests/parity.json.
// Run: node tests/parity.mjs   (after: python scripts/export_parity.py)
import { readFileSync } from "node:fs";
import { amplitudeEnvelope, cascadeDenominator, cepstralDistance, envelopeRate, estimateRate, logEnvelopeDb, makeSource, melCepstrum, realCepstrum, render, sectionGains, timbreFeatures } from "../docs/js/dsp.js";
import { initTf, valueAndGrad } from "../docs/js/tfloss.js";
import { lpcCoefficients, lpcResonators, toPhysical, toUnconstrained } from "../docs/js/fit.js";

const cfg = JSON.parse(readFileSync(new URL("../docs/config.json", import.meta.url)));
const ref = JSON.parse(readFileSync(new URL("./parity.json", import.meta.url)));
let failures = 0;

/** Largest |a - b| relative to max |b| (or absolute when `relative` is false). */
function compare(label, actual, expected, tolerance, relative = true) {
  const scale = relative ? Math.max(...expected.map(Math.abs), 1e-300) : 1;
  let worst = 0;
  for (let i = 0; i < expected.length; i++) worst = Math.max(worst, Math.abs(actual[i] - expected[i]) / scale);
  const ok = actual.length === expected.length && worst <= tolerance;
  if (!ok) failures++;
  console.log(`${ok ? "ok  " : "FAIL"} ${label}: max ${relative ? "rel" : "abs"} error ${worst.toExponential(2)} (tol ${tolerance})`);
}

ref.cases.forEach((c, i) => {
  const tag = `case ${i} (K=${c.f_hz.length}, rate ${c.rate_hz})`;
  compare(`${tag} denominator`, cascadeDenominator(c.f_hz, c.q, cfg.fs), c.denominator, 1e-12);
  compare(`${tag} section gains`, sectionGains(c.f_hz, c.q, c.gain_db, cfg.fs), c.section_gains, 1e-12);
  const segment = render(cfg, makeSource(cfg, c.rate_hz, "clicks"), c.f_hz, c.q, c.gain_db);
  compare(`${tag} rendered segment`, Array.from(segment), c.segment, 1e-9);
  const ceps = melCepstrum(Float64Array.from(c.segment), cfg);
  compare(`${tag} mel cepstrum`, Array.from(ceps), c.mel_cepstrum, 1e-9, false);
  compare(`${tag} envelope dB`, logEnvelopeDb(ceps, cfg).db, c.envelope_db, 1e-8, false);
  const rate = estimateRate(Float64Array.from(c.segment), cfg);
  compare(`${tag} rate estimate`, [rate.rateHz, rate.peak], [c.rate.rate_hz, c.rate.peak], 1e-9);
  compare(`${tag} amplitude envelope`, amplitudeEnvelope(Float64Array.from(c.segment), cfg), c.envelope, 1e-9);
  const env = envelopeRate(Float64Array.from(c.segment), cfg);
  compare(`${tag} envelope rate`, [env.rateHz, env.confidence], [c.envelope_rate.rate_hz, c.envelope_rate.confidence], 1e-9);
  compare(`${tag} real cepstrum`, Array.from(realCepstrum(Float64Array.from(c.segment), cfg).subarray(0, c.real_cepstrum.length)), c.real_cepstrum, 1e-9, false);
  if (rate.voiced !== c.rate.voiced) { failures++; console.log(`FAIL ${tag} voiced flag`); }
  const k = c.f_hz.length;
  compare(`${tag} LPC coefficients`, Array.from(lpcCoefficients(c.segment, 2 * k)), c.lpc_a, 1e-9);
  const res = lpcResonators(c.segment, k, cfg);
  compare(`${tag} LPC resonators (f, Q)`, [...res.f, ...res.q], [...c.lpc_f_hz, ...c.lpc_q], 1e-7);
  compare(`${tag} LPC gains (dB)`, res.g, c.lpc_gain_db, 1e-6, false);
});

const f0 = timbreFeatures(Float64Array.from(ref.cases[0].segment), cfg);
const f1 = timbreFeatures(Float64Array.from(ref.cases[1].segment), cfg);
compare("cepstral distance", [cepstralDistance(f0, f1)], [ref.distance_0_1], 1e-9);
compare("to_unconstrained", toUnconstrained([500, 2000], [5, 80], [0, -7], cfg), ref.unconstrained, 1e-9);
const back = toPhysical(ref.unconstrained, 2, cfg);
compare("to_physical", [...back.f, ...back.q, ...back.g], [...ref.physical_f_hz, ...ref.physical_q, ...ref.physical_gain_db], 1e-9);

// TensorFlow.js loss (float32, harmonic steady state, see tfloss.js) vs. JAX
// (float64, full render): agreement within 0.1% (value) and 1% (gradient).
await initTf();
const tfLoss = valueAndGrad(cfg, 2, { sourceType: "clicks", rateHz: ref.loss.rate_hz }, f0, ref.loss.u);
compare("TF.js loss value vs JAX", [tfLoss.value], [ref.loss.value], 1e-3);
compare("TF.js loss gradient vs JAX", tfLoss.grad, ref.loss.grad, 1e-2);

console.log(failures === 0 ? "\nAll parity checks passed." : `\n${failures} parity check(s) failed.`);
process.exit(failures === 0 ? 0 : 1);
