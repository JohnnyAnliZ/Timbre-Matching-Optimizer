// UI wiring only: file loading, selection, fitting, editing, and result plots.
// All DSP lives in dsp.js and fit.js.
import * as dsp from "./dsp.js";
import { fitSegment, pickSteadySegment } from "./fit.js";
import { barPlot, linePlot } from "./plot.js";

const $ = (id) => document.getElementById(id);
const COLORS = ["--c1", "--c2", "--c3", "--c4"];
let cfg, audioCtx, upload = null;
const selection = { start: 0, len: 0.25 };
// The match currently shown in the plot, table and sliders.
// f, q, g: per-resonator frequency (Hz), Q and peak gain (dB); levelDb: overall playback level.
const match = { segment: null, k: 0, rate: 200, source: "clicks", f: [], q: [], g: [], levelDb: 0, note: "", playTarget: null };
const redraw = {}; // plot redraw functions, re-run on resize
const sourceCache = new Map();

function status(message, isError = false) {
  $("status").textContent = message;
  $("status").className = isError ? "error" : "";
}

async function getJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

const rms = (x) => Math.sqrt(x.reduce((a, v) => a + v * v, 0) / x.length);
const fmt = (v, digits = 3) => Number(v).toPrecision(digits);
/** HTML for a table: one header row, then data rows (cells may contain HTML). */
const tableHtml = (headers, rows) =>
  `<tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr>` + rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("");

/** Play mono samples at cfg.fs. The AudioContext is created on the first click, as browsers require. */
function play(samples) {
  audioCtx ||= new AudioContext();
  const buffer = audioCtx.createBuffer(1, samples.length, cfg.fs);
  buffer.getChannelData(0).set(samples);
  const node = audioCtx.createBufferSource();
  node.buffer = buffer;
  node.connect(audioCtx.destination);
  node.start();
}

/** Decode an audio file to mono Float32 samples at cfg.fs (the OfflineAudioContext resamples). */
async function decode(arrayBuffer) {
  const buffer = await new OfflineAudioContext(1, 1, cfg.fs).decodeAudioData(arrayBuffer);
  const out = new Float32Array(buffer.length);
  for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < data.length; i++) out[i] += data[i] / buffer.numberOfChannels;
  }
  return out;
}

// ---------- Waveform and selection ----------

function drawWave() {
  const canvas = $("wave"), ratio = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * ratio; canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const style = getComputedStyle(document.documentElement);
  ctx.fillStyle = style.getPropertyValue("--grid");
  ctx.fillRect(0, 0, w, h);
  if (!upload) return;
  const duration = upload.length / cfg.fs, perPixel = upload.length / w;
  ctx.fillStyle = style.getPropertyValue("--c1");
  ctx.globalAlpha = 0.3;
  ctx.fillRect(selection.start / duration * w, 0, selection.len / duration * w, h);
  ctx.globalAlpha = 1;
  ctx.fillStyle = style.getPropertyValue("--fg");
  for (let x = 0; x < w; x++) {
    let lo = 0, hi = 0;
    for (let i = Math.floor(x * perPixel); i < Math.floor((x + 1) * perPixel); i++) { lo = Math.min(lo, upload[i]); hi = Math.max(hi, upload[i]); }
    ctx.fillRect(x, h / 2 - hi * h / 2, 1, Math.max(1, (hi - lo) * h / 2));
  }
}

function setSelection(start, len) {
  const duration = upload ? upload.length / cfg.fs : 0;
  selection.len = Math.min(1, Math.max(0.01, len), duration);
  selection.start = Math.min(Math.max(0, start), Math.max(0, duration - selection.len));
  $("selStart").value = selection.start.toFixed(2);
  $("selLen").value = selection.len.toFixed(2);
  drawWave();
}

function selectionSamples() {
  const a = Math.round(selection.start * cfg.fs);
  return upload.subarray(a, a + Math.round(selection.len * cfg.fs));
}

function setupSelection() {
  const canvas = $("wave");
  const timeAt = (e) => (e.offsetX / canvas.clientWidth) * (upload.length / cfg.fs);
  let anchor = null;
  canvas.addEventListener("pointerdown", (e) => { if (!upload) return; anchor = timeAt(e); canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (anchor === null) return;
    const t = timeAt(e);
    if (Math.abs(t - anchor) > 0.01) setSelection(Math.min(t, anchor), Math.abs(t - anchor));
  });
  canvas.addEventListener("pointerup", (e) => {
    if (anchor !== null && Math.abs(timeAt(e) - anchor) <= 0.01) setSelection(anchor, selection.len); // a click moves the selection
    anchor = null;
  });
  $("selStart").addEventListener("change", () => setSelection(+$("selStart").value, selection.len));
  $("selLen").addEventListener("change", () => setSelection(selection.start, +$("selLen").value));
  $("playSel").addEventListener("click", () => (upload ? play(selectionSamples()) : status("Load an audio file first.", true)));
  $("file").addEventListener("change", async () => {
    const file = $("file").files[0];
    if (!file) return;
    try {
      upload = await decode(await file.arrayBuffer());
      setSelection(0, 0.25);
      status(`Loaded ${file.name}: ${(upload.length / cfg.fs).toFixed(2)} s. Drag on the waveform to select a section.`);
    } catch (err) {
      upload = null;
      drawWave();
      status(`Could not decode "${file.name}" as audio.`, true);
    }
  });
}

// ---------- Fitting ----------

async function onFit() {
  if (!upload) return status("Load an audio file first.", true);
  const samples = selectionSamples();
  if (samples.length < cfg.segment_len) return status(`Selection too short: it must be at least ${cfg.segment_len / cfg.fs} s.`, true);
  if (rms(samples) < 1e-4) return status("The selection is silent; choose a louder section.", true);
  const offset = pickSteadySegment(samples, cfg);
  const segment = Float64Array.from(samples.subarray(offset, offset + cfg.segment_len));
  const k = +$("k").value;
  const excitation = readExcitation();
  if (!excitation) return;
  $("fit").disabled = true;
  try {
    const result = await fitSegment(segment, k, cfg, excitation, (n, best) =>
      status(`Fitting with Adam from ${excitation.sourceType === "noise" ? cfg.browser_adam_starts_noise : cfg.browser_adam_starts} starts at once (TensorFlow.js gradients)... step ${n} / ${cfg.browser_adam_steps}, best distance ${fmt(best)}`));
    loadMatch({
      segment, k, rate: result.rateHz, source: result.sourceType, f: result.refined.f, q: result.refined.q, g: result.refined.g,
      playTarget: samples, methodFeatures: null,
      note: `LPC alone: distance ${fmt(result.lpc.distance)} (f = ${result.lpc.f.map((v) => v.toFixed(0)).join(", ")} Hz). After Adam from ${result.starts} starts: ${fmt(result.refined.distance)} (best start: ${result.fromLpc ? "the LPC one" : "a random one"}).`,
    });
    status(`Fitted K=${k} in ${result.timeS.toFixed(1)} s (${result.starts} starts x ${result.steps} Adam steps), using the steadiest 0.25 s at ${(selection.start + offset / cfg.fs).toFixed(2)} s.`);
  } catch (err) {
    status(`Fit failed: ${err.message}`, true);
  }
  $("fit").disabled = false;
}

/** The source type and click rate from the controls, or null (with a message) when the rate is invalid. */
function readExcitation() {
  const sourceType = $("source").value, rateHz = +$("rate").value;
  if (sourceType === "clicks" && !(rateHz >= cfg.rate_min_hz && rateHz <= cfg.rate_max_hz)) {
    status(`Click rate must be between ${cfg.rate_min_hz} and ${cfg.rate_max_hz} Hz.`, true);
    return null;
  }
  return { sourceType, rateHz: sourceType === "clicks" ? rateHz : 0 };
}

/** Show an excitation in the controls (after a fit or when an example loads). */
function showExcitation(sourceType, rateHz) {
  $("source").value = sourceType;
  if (sourceType === "clicks") $("rate").value = +rateHz.toFixed(2);
  $("rate").disabled = sourceType !== "clicks";
}

/** Source or rate changed: re-render the current match with it (no refit). */
function onExcitationChange() {
  $("rate").disabled = $("source").value !== "clicks";
  const excitation = readExcitation();
  if (!excitation || !match.segment) return;
  match.source = excitation.sourceType;
  if (excitation.sourceType === "clicks") match.rate = excitation.rateHz;
  updateMatch();
  status("Excitation changed: the match is re-rendered with the same resonators. Press Fit to refit them.");
}

// ---------- Match display and editing ----------

function cachedSource(n) {
  const key = `${match.source}|${match.rate}|${n}`;
  if (!sourceCache.has(key)) { if (sourceCache.size > 20) sourceCache.clear(); sourceCache.set(key, dsp.makeSource(cfg, match.rate, match.source, n)); }
  return sourceCache.get(key);
}

/** Show a new target + parameters: compute the target curves once, rebuild sliders, redraw. */
function loadMatch(m) {
  Object.assign(match, { levelDb: 0 }, m);
  match.f = [...m.f]; match.q = [...m.q]; match.g = m.g ? [...m.g] : m.f.map(() => 0); match.k = m.f.length;
  match.targetCeps = dsp.melCepstrum(match.segment, cfg);
  match.targetFeatures = dsp.timbreFeatures(match.segment, cfg);
  match.envelope = dsp.logEnvelopeDb(match.targetCeps, cfg);
  match.spectrum = dsp.logSpectrumDb(match.segment, cfg, match.envelope.freqs);
  match.targetRateCeps = dsp.realCepstrum(match.segment, cfg);
  showExcitation(match.source, match.rate);
  buildSliders();
  updateMatch();
}

/** Re-render the model, recompute its envelope and distance, and redraw plot and table. */
function updateMatch() {
  const model = dsp.render(cfg, cachedSource(cfg.warmup_len + cfg.segment_len), match.f, match.q, match.g);
  const ceps = dsp.melCepstrum(model, cfg);
  const distance = dsp.cepstralDistance(dsp.timbreFeatures(model, cfg), match.targetFeatures);
  ceps[0] = match.targetCeps[0]; // gain is free, so draw the model at the target's level
  const modelEnv = dsp.logEnvelopeDb(ceps, cfg).db;
  const top = Math.max(...match.envelope.db, ...match.spectrum) + 5;
  redraw.env = () => linePlot($("envPlot"), [
    { x: match.envelope.freqs, y: match.spectrum, label: "target spectrum", color: "--muted", width: 0.7 },
    { x: match.envelope.freqs, y: match.envelope.db, label: "target envelope", color: "--c1", width: 2 },
    { x: match.envelope.freqs, y: modelEnv, label: "matched envelope", color: "--c2", width: 2, dash: [6, 3] },
  ], { xLog: true, xRange: [50, 8000], yRange: [top - 80, top], xLabel: "frequency (Hz)", yLabel: "dB" });
  redraw.env();
  drawCepstra(model);
  const source = match.source === "clicks" ? `clicks at ${match.rate.toFixed(1)} Hz` : "noise";
  $("paramTable").innerHTML = `<caption>${match.note}</caption>` + tableHtml(["Resonator", "f (Hz)", "Q", "Gain (dB)"], [
    ...match.f.map((f, i) => [i + 1, f.toFixed(1), match.q[i].toFixed(2), match.g[i].toFixed(1)]),
    ["Source", source, "", ""], ["Level", `${match.levelDb.toFixed(1)} dB`, "", ""], ["Cepstral distance", `<b>${fmt(distance)}</b>`, "", ""],
  ]);
}

const METHOD_COLORS = { "LPC": "--c3", "LPC + refine": "--c4", "CMA-ES": "--c5", "Adam (random)": "--c6" };

/**
 * The two cepstrum views for the current match:
 *  - timbre coefficients: liftered c1..cL of target, match and (for examples)
 *    every method; the cepstral distance is the length of target - match;
 *  - rate cepstrum: real cepstrum vs. quefrency, with a marker at the
 *    click rate in use (none for noise).
 */
function drawCepstra(model) {
  const n = Array.from({ length: cfg.n_ceps }, (_, i) => i + 1);
  const series = [
    { x: n, y: match.targetFeatures, label: "target", color: "--c1", width: 2.5 },
    { x: n, y: dsp.timbreFeatures(model, cfg), label: "current match", color: "--c2", width: 2.5, dash: [6, 3] },
    ...Object.entries(match.methodFeatures || {}).map(([name, y]) => ({ x: n, y, label: name, color: METHOD_COLORS[name], width: 1 })),
  ];
  redraw.ceps = () => linePlot($("cepsPlot"), series, { xRange: [1, cfg.n_ceps], xLabel: "coefficient n (liftered)", yLabel: "value" });
  redraw.ceps();

  const qLo = Math.ceil(cfg.fs / cfg.rate_max_hz), qHi = Math.floor(cfg.fs / cfg.rate_min_hz);
  const ms = Array.from({ length: qHi - qLo + 1 }, (_, i) => (qLo + i) / cfg.fs * 1000);
  const cut = (c) => Array.from(c.subarray(qLo, qHi + 1));
  const target = cut(match.targetRateCeps), matched = cut(dsp.realCepstrum(model, cfg));
  const yMax = Math.max(0.2, ...target, ...matched) * 1.1;
  const markers = match.source === "clicks" ? [{ x: 1000 / match.rate, label: `click rate ${match.rate.toFixed(1)} Hz` }] : [];
  redraw.rateCeps = () => linePlot($("rateCepsPlot"), [
    { x: ms, y: target, label: "target", color: "--c1", width: 1.5 },
    { x: ms, y: matched, label: "current match", color: "--c2", width: 1, dash: [6, 3] },
  ], {
    xRange: [ms[0], ms[ms.length - 1]], yRange: [Math.min(-0.1, ...target, ...matched), yMax], xLabel: "quefrency (ms) = 1000 / rate (Hz)", yLabel: "cepstrum",
    markers,
  });
  redraw.rateCeps();
}

/** A labelled slider on a log scale (or linear when log=false). Returns {set(v)} to move it from code. */
function slider(label, value, lo, hi, onInput, { log = true, unit = "" } = {}) {
  const toPos = (v) => (log ? Math.log(v / lo) / Math.log(hi / lo) : (v - lo) / (hi - lo)) * 1000;
  const fromPos = (p) => (log ? lo * (hi / lo) ** (p / 1000) : lo + (hi - lo) * p / 1000);
  const row = document.createElement("label");
  const input = Object.assign(document.createElement("input"), { type: "range", min: 0, max: 1000, value: toPos(value) });
  const shown = document.createElement("span");
  const show = (v) => (shown.textContent = ` ${v.toFixed(v < 100 ? 2 : 0)} ${unit}`);
  input.addEventListener("input", () => { const v = fromPos(+input.value); show(v); onInput(v); updateMatch(); });
  row.append(`${label} `, input, shown);
  show(value);
  $("sliders").append(row);
  return { set: (v) => { input.value = toPos(v); show(v); } };
}

function buildSliders() {
  $("sliders").innerHTML = "";
  // Q is capped at f / min_bandwidth_hz (the bandwidth floor): moving f down
  // pulls Q down with it, and the Q slider stops at the cap.
  const ceiling = (i) => match.f[i] / cfg.min_bandwidth_hz;
  match.f.forEach((f, i) => {
    let qSlider = null;
    slider(`f${i + 1}`, f, cfg.f_min_hz, cfg.f_max_hz, (v) => {
      match.f[i] = v;
      if (match.q[i] > ceiling(i)) { match.q[i] = ceiling(i); qSlider.set(match.q[i]); }
    }, { unit: "Hz" });
    qSlider = slider(`Q${i + 1}`, match.q[i], cfg.q_min, cfg.f_max_hz / cfg.min_bandwidth_hz, (v) => {
      match.q[i] = Math.min(v, ceiling(i));
      if (v > match.q[i]) qSlider.set(match.q[i]);
    });
    slider(`Gain${i + 1}`, match.g[i], -2 * cfg.gain_range_db, cfg.gain_range_db / 3, (v) => (match.g[i] = v), { log: false, unit: "dB" });
  });
  slider("Level", 0, -24, 24, (v) => (match.levelDb = v), { log: false, unit: "dB" });
}

/** Render play_seconds of the current match at the target's level plus the Level slider. */
function playMatch() {
  if (!match.segment) return status("Fit a selection or choose an example first.", true);
  const n = Math.round(cfg.fs * cfg.play_seconds);
  const audio = Float32Array.from(dsp.render(cfg, cachedSource(cfg.warmup_len + n), match.f, match.q, match.g, n));
  let scale = rms(match.segment) / Math.max(rms(audio), 1e-12) * 10 ** (match.levelDb / 20);
  const peak = Math.max(...audio.map(Math.abs)) * scale;
  if (peak > 0.99) scale *= 0.99 / peak; // avoid clipping
  play(audio.map((v) => v * scale));
}

// ---------- Examples ----------

async function loadExample(entry) {
  try {
    const ex = await getJson(`data/${entry.file}`);
    const wav = await decode(await (await fetch(`data/${ex.target_wav}`)).arrayBuffer());
    // Every method's timbre coefficients, rendered here with the example's source, for the cepstrum plot.
    const source = dsp.makeSource(cfg, ex.rate_hz, ex.source_type);
    const methodFeatures = Object.fromEntries(ex.methods.map((m) => [m.name, dsp.timbreFeatures(dsp.render(cfg, source, m.f_hz, m.q, m.gain_db), cfg)]));
    const useMethod = (m) => loadMatch({
      segment: Float64Array.from(wav.subarray(0, cfg.segment_len)), rate: ex.source_type === "clicks" ? ex.rate_hz : match.rate, source: ex.source_type, methodFeatures,
      f: m.f_hz, q: m.q, g: m.gain_db, playTarget: wav, note: `${ex.title}: ${m.name} result (Python distance ${fmt(m.distance)}).`,
    });
    useMethod(ex.methods.find((m) => m.name === "LPC + refine") || ex.methods[0]);
    const truth = ex.truth ? `Truth: f = ${ex.truth.f_hz.join(", ")} Hz, Q = ${ex.truth.q.join(", ")}, rate ${ex.truth.rate_hz} Hz. ` : "";
    const headers = ["Method", "f (Hz)", "Distance", ...(ex.truth ? ["Max error (cents)"] : []), "Time (s)", "Evals", ""];
    const rows = ex.methods.map((m, i) => [m.name, m.f_hz.map((v) => v.toFixed(0)).join(", "), fmt(m.distance),
      ...(ex.truth ? [Math.max(...m.cents).toFixed(1)] : []), m.time_s.toFixed(2), m.evals,
      `<button data-play="${i}">Play</button> <button data-edit="${i}">Edit</button>`]);
    const excitation = ex.source_type === "clicks" ? `clicks at ${ex.rate_hz.toFixed(1)} Hz` : "noise";
    $("methodTable").innerHTML = `<caption>${truth}Excitation used for every method: ${excitation}.</caption>` + tableHtml(headers, rows);
    $("methodTable").querySelectorAll("button").forEach((b) => b.addEventListener("click", async () => {
      const m = ex.methods[+(b.dataset.play ?? b.dataset.edit)];
      if (b.dataset.edit !== undefined) return useMethod(m);
      play(await decode(await (await fetch(`data/${m.wav}`)).arrayBuffer()));
    }));
  } catch (err) {
    status(`Could not load example: ${err.message}`, true);
  }
}

// ---------- Precomputed experiment plots ----------

function showBenchmark(b) {
  const groups = b.methods;
  const series = b.k_values.map((k, j) => ({ label: `K=${k}`, color: COLORS[j], values: groups.map((m) => b.summary[m][k].success_rate) }));
  redraw.bench = () => barPlot($("benchPlot"), groups, series, { yRange: [0, 1], yLabel: "success rate" });
  redraw.bench();
  $("benchNote").textContent = `${b.targets_per_k} random targets per K; success = every resonator within ${b.success_cents} cents. ` +
    `CMA-ES and Adam use the best of ${b.starts} random starts; "per run" is the success rate of a single start.`;
  const rows = groups.flatMap((m) => b.k_values.map((k) => {
    const s = b.summary[m][k];
    return [m, k, s.success_rate.toFixed(2), s.success_rate_per_run.toFixed(2), fmt(s.median_distance), fmt(s.median_cents), s.median_time_s.toFixed(3), s.median_evals];
  }));
  $("benchTable").innerHTML = tableHtml(["Method", "K", "Success", "Per run", "Median distance", "Median cents", "Median time (s)", "Median evals"], rows);
}

function showStress(s) {
  const series = Object.entries(s.mean_abs_cents).map(([name, cents], i) =>
    ({ x: s.rates_hz, y: cents.map((c) => Math.log10(Math.max(c, 0.1))), label: name, color: COLORS[i] }));
  redraw.stress = () => linePlot($("stressPlot"), series, { xLog: true, yRange: [-1, 4], xLabel: "click rate (Hz)", yLabel: "log10 error (cents)" });
  redraw.stress();
}

function showLandscape(l) {
  const norm = (y) => { const lo = Math.min(...y), hi = Math.max(...y); return y.map((v) => (v - lo) / (hi - lo)); };
  redraw.landscape = () => linePlot($("landscapePlot"), [
    { x: l.f1_hz, y: norm(l.cepstral_distance), label: "cepstral distance", color: "--c1", width: 2 },
    { x: l.f1_hz, y: norm(l.spectral_mse_db2), label: "spectral MSE", color: "--c2" },
  ], { xLog: true, yRange: [0, 1.05], xLabel: "f1 (Hz)", yLabel: "normalized loss", markers: [{ x: l.true_f1_hz, label: "true f1" }] });
  redraw.landscape();
}

async function main() {
  cfg = await getJson("config.json");
  setupSelection();
  drawWave();
  $("fit").addEventListener("click", onFit);
  $("rate").min = cfg.rate_min_hz; $("rate").max = cfg.rate_max_hz;
  $("source").addEventListener("change", onExcitationChange);
  $("rate").addEventListener("change", onExcitationChange);
  $("playMatch").addEventListener("click", playMatch);
  $("playTarget").addEventListener("click", () => (match.playTarget ? play(match.playTarget) : status("Nothing loaded yet.", true)));
  window.addEventListener("resize", () => { drawWave(); Object.values(redraw).forEach((f) => f()); });

  const optional = async (path, show) => { try { show(await getJson(path)); } catch (err) { console.warn(err.message); } };
  await optional("data/benchmark.json", showBenchmark);
  await optional("data/stress.json", showStress);
  await optional("data/landscape.json", showLandscape);
  await optional("data/examples/index.json", (index) => {
    $("exampleSelect").innerHTML = index.map((e, i) => `<option value="${i}">${e.title}</option>`).join("");
    $("exampleSelect").addEventListener("change", () => loadExample(index[+$("exampleSelect").value]));
    const credited = index.filter((e) => e.credit);
    $("credits").innerHTML = credited.length ? "Clips: " + credited.map((e) =>
      `${e.credit.filename} (<a href="https://freesound.org/s/${e.credit.freesound_id}/">freesound ${e.credit.freesound_id}</a>)`).join(", ") + "." : "";
    if (index.length) loadExample(index[0]);
  });
}

main().catch((err) => status(`Page failed to start: ${err.message}`, true));
