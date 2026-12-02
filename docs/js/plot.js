// Tiny canvas plotting helper: line series, grouped bars, ticks, labels, legend.
// Colors come from CSS variables (--fg, --muted, --grid, --c1..--c4).

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const PAD = { left: 52, right: 12, top: 26, bottom: 36 };

/** Size the canvas for the device pixel ratio and return a cleared 2D context plus its CSS size. */
function setup(canvas) {
  const ratio = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "11px system-ui, sans-serif";
  return { ctx, w, h };
}

/** About 5 "nice" tick values (1, 2, 5 x 10^n steps) covering [lo, hi]. */
function niceTicks(lo, hi) {
  const raw = (hi - lo) / 5, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(+v.toPrecision(6));
  return ticks;
}

/** Ticks for a log axis: 1, 2, 5 x 10^n inside [lo, hi]. */
function logTicks(lo, hi) {
  const ticks = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
    for (const m of [1, 2, 5]) { const v = m * 10 ** e; if (v >= lo && v <= hi) ticks.push(v); }
  return ticks;
}

/** Draw axes, grid, tick labels and axis titles; returns x/y mapping functions. */
function axes(ctx, w, h, { xRange, yRange, xLog, xLabel, yLabel, xTicks }) {
  const fx = xLog ? Math.log10 : (v) => v;
  const [x0, x1] = xRange.map(fx), [y0, y1] = yRange;
  const X = (v) => PAD.left + (fx(v) - x0) / (x1 - x0) * (w - PAD.left - PAD.right);
  const Y = (v) => h - PAD.bottom - (v - y0) / (y1 - y0) * (h - PAD.top - PAD.bottom);
  ctx.strokeStyle = css("--grid");
  ctx.fillStyle = css("--muted");
  ctx.lineWidth = 1;
  ctx.textAlign = "center";
  for (const t of xTicks || (xLog ? logTicks(...xRange) : niceTicks(...xRange))) {
    ctx.beginPath(); ctx.moveTo(X(t), PAD.top); ctx.lineTo(X(t), h - PAD.bottom); ctx.stroke();
    ctx.fillText(t >= 1000 ? `${t / 1000}k` : String(t), X(t), h - PAD.bottom + 14);
  }
  ctx.textAlign = "right";
  for (const t of niceTicks(y0, y1)) {
    ctx.beginPath(); ctx.moveTo(PAD.left, Y(t)); ctx.lineTo(w - PAD.right, Y(t)); ctx.stroke();
    ctx.fillText(String(t), PAD.left - 4, Y(t) + 4);
  }
  ctx.textAlign = "center";
  ctx.fillText(xLabel || "", (PAD.left + w - PAD.right) / 2, h - 6);
  ctx.save(); ctx.translate(12, (PAD.top + h - PAD.bottom) / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel || "", 0, 0); ctx.restore();
  return { X, Y };
}

/** Legend entries in a row along the top edge. */
function legend(ctx, items) {
  let x = PAD.left;
  ctx.textAlign = "left";
  for (const { label, color } of items) {
    ctx.fillStyle = color; ctx.fillRect(x, 8, 10, 10);
    ctx.fillStyle = css("--fg"); ctx.fillText(label, x + 14, 17);
    x += ctx.measureText(label).width + 28;
  }
}

/**
 * Line plot. series: [{x, y, label, color (CSS var name), width, dash}].
 * opts: xRange, yRange (auto if missing), xLog, xLabel, yLabel,
 * markers: [{x, label}] (vertical lines), hlines: [{y, label}] (horizontal lines).
 */
export function linePlot(canvas, series, opts = {}) {
  const { ctx, w, h } = setup(canvas);
  const ys = series.flatMap((s) => s.y.filter(Number.isFinite));
  const xRange = opts.xRange || [Math.min(...series[0].x), Math.max(...series[0].x)];
  const yRange = opts.yRange || [Math.min(...ys), Math.max(...ys)];
  const { X, Y } = axes(ctx, w, h, { ...opts, xRange, yRange });
  ctx.save();
  ctx.beginPath(); ctx.rect(PAD.left, PAD.top, w - PAD.left - PAD.right, h - PAD.top - PAD.bottom); ctx.clip();
  for (const s of series) {
    ctx.strokeStyle = css(s.color); ctx.lineWidth = s.width || 1.5; ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    s.x.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(s.y[i])) : ctx.moveTo(X(x), Y(s.y[i]))));
    ctx.stroke();
  }
  ctx.setLineDash([4, 3]); ctx.strokeStyle = css("--fg"); ctx.fillStyle = css("--fg");
  for (const m of opts.markers || []) {
    ctx.beginPath(); ctx.moveTo(X(m.x), PAD.top); ctx.lineTo(X(m.x), h - PAD.bottom); ctx.stroke();
    ctx.fillText(m.label, X(m.x) + 4, PAD.top + 12);
  }
  ctx.textAlign = "right";
  for (const l of opts.hlines || []) {
    ctx.beginPath(); ctx.moveTo(PAD.left, Y(l.y)); ctx.lineTo(w - PAD.right, Y(l.y)); ctx.stroke();
    ctx.fillText(l.label, w - PAD.right - 4, Y(l.y) - 4);
  }
  ctx.restore();
  legend(ctx, series.filter((s) => s.label).map((s) => ({ label: s.label, color: css(s.color) })));
}

/** Grouped bars. groups: category labels; series: [{label, values, color}] (one value per group). */
export function barPlot(canvas, groups, series, opts = {}) {
  const { ctx, w, h } = setup(canvas);
  const { X, Y } = axes(ctx, w, h, { ...opts, xRange: [0, groups.length], xTicks: [] });
  const slot = X(1) - X(0), bar = slot * 0.8 / series.length;
  ctx.textAlign = "center";
  groups.forEach((g, i) => {
    series.forEach((s, j) => {
      ctx.fillStyle = css(s.color);
      const x = X(i) + slot * 0.1 + j * bar;
      ctx.fillRect(x, Y(s.values[i]), bar - 2, Y(opts.yRange[0]) - Y(s.values[i]));
    });
    ctx.fillStyle = css("--fg");
    ctx.fillText(g, X(i) + slot / 2, h - PAD.bottom + 14);
  });
  legend(ctx, series.map((s) => ({ label: s.label, color: css(s.color) })));
}
