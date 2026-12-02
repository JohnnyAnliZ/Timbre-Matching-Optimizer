# Matching Creature Timbre with a Source–Resonator Synthesizer

An 18-660 (Optimization) course project. A tiny synthesizer, made of a click train or noise passed through up to four two-pole resonators, imitates insect and animal calls. We measure timbre with a cepstral distance (the shape of the log mel spectrum, ignoring loudness and pitch). We then compare four ways to fit the resonators: LPC, LPC followed by gradient refinement, CMA-ES and Adam from random starts.

- `timbre/` is the Python research code (JAX + NumPy). It runs the experiments and exports the results.
- `docs/` is a static page for GitHub Pages. It shows the results and lets visitors fit the synth to their own audio in the browser, with gradients from a vendored copy of TensorFlow.js.

## Layout

```
docs/config.json         shared constants, read by Python (timbre/config.py) and by the page
requirements.txt         pinned Python dependencies
timbre/                  synth, analysis, lpc, params, fit, io (+ config loader)
scripts/                 fetch_clips, run_benchmark, run_stress, run_landscape, run_examples, export_parity, fit_local
tests/                   pytest suites + parity.mjs (Node check of docs/js against tests/parity.json)
docs/                    index.html, style.css, js/{dsp,fit,tfloss,plot,app}.js, data/ (exported JSON + WAV)
docs/vendor/tf.js        TensorFlow.js core + gradients + CPU backend, bundled by `npm run vendor`
tools/tf_entry.js        entry point for that bundle
package.json             dev tooling only (TensorFlow.js + esbuild for the bundle); the page has no build step
```

## Setup

```bash
python -m venv .venv                 # create an isolated Python environment in .venv
source .venv/bin/activate            # activate it for this shell (Windows: .venv\Scripts\activate)
pip install -r requirements.txt      # install the pinned dependencies (JAX, optax, pycma, ...)
npm install                          # dev tooling: TensorFlow.js packages + esbuild (only to rebuild docs/vendor/tf.js)
```

`docs/vendor/tf.js` is committed, so the page and the parity test work without `npm install`. To rebuild it:

```bash
npm run vendor                       # bundle tools/tf_entry.js (tfjs-core, all gradients, CPU backend) into docs/vendor/tf.js
```

## Running the experiments

Run the scripts from the repository root. Each one writes into `docs/data/` (or `tests/`).

```bash
python scripts/fetch_clips.py        # download ESC-50 crickets/insects/frog clips, rank by steadiness, keep the best 4
python scripts/run_examples.py       # fit 3 synthetic + the downloaded clips -> docs/data/examples/*.json, *.wav
python scripts/run_benchmark.py      # synthetic benchmark, 30 targets per K -> docs/data/benchmark.json (about 10 min)
python scripts/run_benchmark.py 5    # 5: targets per K instead of 30, for a quick trial
python scripts/run_stress.py         # click-rate sweep 100-1600 Hz -> docs/data/stress.json
python scripts/run_landscape.py      # loss vs. f1 slice -> docs/data/landscape.json
python scripts/export_parity.py      # Python reference outputs for the JS parity test -> tests/parity.json
python scripts/fit_local.py 3        # 3: K; fit your own files in data_raw/ (local only) -> data_raw/local_out/*.wav
```

**Choosing the example clips.** `fetch_clips.py` scores every clip with `timbre.io.clip_steadiness` and keeps the steadiest 2 crickets, 1 insects and 1 frog clip, at most one per freesound recording. The score is the sum of three parts (lower is steadier):

- the median spectral flux of the loud 0.25 s windows;
- the spread of the click rate across those windows, in cents / 1200;
- a penalty when less than half the clip is loud.

All random draws use fixed seeds (`random_seed` in the config, plus fixed per-script seeds), so reruns give the same targets. Timings vary from machine to machine.

## Tests

```bash
python -m pytest -q                  # -q: quiet output; runs tests/test_*.py
node tests/parity.mjs                # checks docs/js/*.js against tests/parity.json (needs Node 18+)
```

The pytest suites check that:

- the JAX renderer matches `scipy.signal.lfilter`;
- LPC recovers 800/2600 Hz within 1% at a 200 Hz click rate;
- the rate estimate is within 2%;
- the cepstral distance is about 0 for identical input and ignores gain;
- source detection works;
- refinement improves on LPC;
- the steadiness score ranks a steady click train above a gliding one.

The parity test compares, between Python and JavaScript:

- the filter coefficients, the rendered audio and the mel cepstrum;
- the envelope, the rate estimate and the LPC coefficients and resonators;
- the cepstral distance and the parameter mapping;
- the real cepstrum;
- the TensorFlow.js fitting loss and its gradient against JAX's `value_and_grad` (agreement about 1e-6).

## Viewing the page locally

```bash
python -m http.server 8000 -d docs   # -d docs: serve the docs/ folder at http://localhost:8000
```

## Deploying

Push to GitHub, then open Settings → Pages and set Source to "Deploy from a branch", branch `main`, folder `/docs`. All paths are relative, and `docs/.nojekyll` turns off Jekyll processing.

## Method summary

- **Synth:** resonator k has poles at radius `r = exp(-pi f_k / (Q_k fs))` and angle `2 pi f_k / fs`. The cascade is the product of the sections. Python renders in the frequency domain for JAX (tested against `lfilter`); JavaScript filters in the time domain.
- **Timbre measure:** Hann window → |FFT|² → 40 area-normalized mel bands → log with a relative floor → orthonormal DCT → lifter. We keep c1..c20 and take the Euclidean distance.
- **Rate:** the real-cepstrum peak (with a check for multiples of the period). The source is clicks when the peak clears `voicing_threshold`. Otherwise it is whichever of clicks or noise gives the LPC fit the smaller distance.
- **Fitting:** unconstrained variables pass through a sigmoid onto log-scaled bounds.
  - LPC + refine uses optax L-BFGS (zoom line search, 60 iterations) with exact JAX gradients.
  - CMA-ES uses pycma with a vmapped, jitted population evaluation (10 starts × 600 evaluations).
  - Adam uses 10 starts × 300 steps, vmapped over starts.
  - The browser uses LPC followed by 300 Adam steps (learning rate 0.1 with cosine decay) with exact gradients from TensorFlow.js. This takes about 0.5 s for a click source and 2.5 s for noise. On the synthetic examples it reaches the same distance as Python's L-BFGS.
- **Page cepstrum views:**
  - the 20 liftered coefficients the distance compares, for the target, the current match and every method;
  - the real cepstrum, with the rate peak and the voicing threshold marked.

## Deviations from the original spec

- **Config location:** `config.json` lives in `docs/`, not at the repository root, because GitHub Pages serves only `docs/` and the page must read the same file. Python loads it from there, so there is still exactly one copy.
- **Band-limited clicks:** the click train is a sum of cosine harmonics up to Nyquist, not unit impulses rounded to whole samples. Rounding makes the train periodic only every few periods, and the cepstrum then reported the wrong rate (for example 50 Hz for a 150 Hz train). The band-limited train is exactly periodic for any rate and has the same flat harmonic spectrum.
- **Two log floors:**
  - The timbre analysis uses `log_floor_rel = 1e-4` (−40 dB). With a deeper floor, the near-empty valleys between harmonics dominated the distance: a 0.1% rate error cost as much as a 25-cent resonator error.
  - Rate estimation and the plotted spectrum use `rate_log_floor_rel = 1e-8`, so harmonics in quiet regions still count.
- **Source decision:** a cepstral-peak threshold alone could not separate clicks from noise. Low bodies hide the harmonics, and noise through narrow resonators makes tall peaks. So below `voicing_threshold`, the source with the smaller LPC-fit distance wins. On 300 random bodies this misclassified 0 click trains and 6 noise cases.
- **Fast-click stress test:** the source is declared as clicks, so the test isolates the resonator fit. The rate is still estimated. Above about 800 Hz the voicing test alone would often call fast clicks noise, because the harmonics are too sparse in 0.25 s.
- **Gain:** there is one overall gain (the cepstral distance ignores it). It is set after fitting by matching RMS level, and the page has one gain slider rather than one per resonator.
- **Long selections:** the page analyzes 0.25 s windows. For a longer selection (up to 1 s), it fits the steadiest 0.25 s inside it, using the same rule as the Python segment picker.
- **TensorFlow.js in the page:** the spec ruled out libraries, but gradients in the browser were requested later. TensorFlow.js is vendored in `docs/vendor/tf.js` (426 KB, about 120 KB gzipped) rather than loaded from a CDN, so the page stays self-contained.
- **Browser loss formulation:** TF.js core registers no gradients for its FFT and complex ops, and differentiating a full render on its CPU backend took about 0.25 s per step. The browser loss therefore uses the fact that the mel band energies are linear in the model's power response |H(ω)|². A matrix (the mel weights convolved with the Hann window's spectrum) is precomputed once per fit, and each step is one small matrix product.
  - **Clicks:** this is the steady-state spectrum, apart from cross terms between harmonics that are about −60 dB. It matches JAX's loss to about 1e-6.
  - **Noise:** it is the *expected* spectrum of filtered noise, not one noise realization. The reported distance still uses the realization, the same way Python does.
- **Page size:** `docs/*.html|js|css` comes to about 58 KB (about 19 KB gzipped), plus the TF.js bundle. This is over the 40 KB target; I kept the comments and readable code instead of compressing it.
- **Noise in parity:** NumPy and JavaScript use different random generators, so noise-source renders are not compared, only click-train renders.

## Credits

Real examples come from [ESC-50](https://github.com/karolpiczak/ESC-50) by Karol J. Piczak, licensed CC BY-NC 3.0. The clips are from freesound.org:

- `5-216213-A-13.wav`, crickets (freesound 216213)
- `2-83270-A-13.wav`, crickets (freesound 83270)
- `1-80785-A-7.wav`, insects (freesound 80785)
- `5-187201-A-4.wav`, frog (freesound 187201)

The clips may be used for non-commercial purposes only, with attribution.

TensorFlow.js (`docs/vendor/tf.js`) is © Google LLC, Apache License 2.0; its license notices are kept at the end of the bundle.

Code: MIT License.
