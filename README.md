# Matching Creature Timbre with a Source–Resonator Synthesizer

An 18-660 (Optimization) course project. A tiny synthesizer, made of a click train or noise passed through up to four two-pole resonators in parallel (each with its own gain), imitates insect and animal calls. We measure timbre with a cepstral distance (the shape of the log mel spectrum, ignoring loudness and pitch). We then compare four ways to fit the resonators: LPC, LPC followed by gradient refinement, CMA-ES and Adam from random starts.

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
python scripts/fetch_clips.py        # optional: download ESC-50 crickets/insects/frog clips, rank by steadiness (not used by the page)
python scripts/run_examples.py       # fit 3 synthetic + 4 real recordings from data_raw/ -> docs/data/examples/*.json, *.wav
python scripts/run_benchmark.py      # synthetic benchmark, 30 targets per K -> docs/data/benchmark.json (about 10 min)
python scripts/run_benchmark.py 5    # 5: targets per K instead of 30, for a quick trial
python scripts/run_stress.py         # click-rate sweep 100-1600 Hz -> docs/data/stress.json
python scripts/run_landscape.py      # loss vs. f1 slice -> docs/data/landscape.json
python scripts/export_parity.py      # Python reference outputs for the JS parity test -> tests/parity.json
python scripts/fit_local.py "Voiceless_palato-alveolar_sibilant.ogg" --source noise --start 1.58 --length 0.28
                                     # fit one of your own files in data_raw/ (local only) -> data_raw/local_out/*.wav
                                     # --source clicks|noise: excitation (required); --rate HZ: click rate (needed with clicks)
                                     # --k N: resonators (default 3); --start/--length S: selection in seconds (default: whole file)
```

**The real examples.** `REAL_EXAMPLES` in `scripts/run_examples.py` lists four recordings that must be in `data_raw/`, each with a hand-chosen window and excitation:

| Example | File | Window start | Excitation |
|---|---|---|---|
| Wind blowing | `soundreality-wind-blowing-457954.mp3` | 11.19 s (the steadiest window) | noise |
| Rattlesnake hiss | `Rattlesnake.ogg` | 8.75 s | noise |
| Canada goose hiss | `canada-goose-hissing-highpass-300hz.wav` | 1.26 s (the first of two hisses) | noise |
| Spoken "ah" | `Voiceless_palato-alveolar_sibilant.ogg` | 1.90 s (the second vowel) | clicks at 120 Hz |

The "ah" rate was chosen by fitting 110–130 Hz and keeping the closest. An example whose file is missing is skipped.

`fetch_clips.py` (optional) scores ESC-50 clips with `timbre.io.clip_steadiness`: the median spectral flux of the loud 0.25 s windows, plus a penalty when less than half the clip is loud.

All random draws use fixed seeds (`random_seed` in the config, plus fixed per-script seeds), so reruns give the same targets. Timings vary from machine to machine.

## Tests

```bash
python -m pytest -q                  # -q: quiet output; runs tests/test_*.py
node tests/parity.mjs                # checks docs/js/*.js against tests/parity.json (needs Node 18+)
```

The pytest suites check that:

- the JAX renderer matches `scipy.signal.lfilter`;
- the parallel bank is the sum of its sections, and each section peaks at its own gain;
- LPC recovers 800/2600 Hz within 1% at a 200 Hz click rate (on an all-pole signal, where LPC is exact);
- the real cepstrum (plotted on the page) peaks at the click period;
- the cepstral distance is about 0 for identical input and ignores gain;
- the fit uses exactly the source type and click rate it is given, and rejects a click source without a rate;
- refinement improves on LPC, and Adam from random starts recovers a three-resonator parallel body;
- the parameter mapping round-trips and never breaks the bandwidth floor;
- the steadiness score ranks a steady sound above one whose resonance glides.

The parity test compares, between Python and JavaScript:

- the filter coefficients, the section gains, the rendered audio and the mel cepstrum;
- the spectral envelope;
- the LPC coefficients, resonators and gains;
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

- **Synth:** resonator k has poles at radius `r = exp(-pi f_k / (Q_k fs))` and angle `2 pi f_k / fs`. The resonators run in parallel: `H(z) = sum_k g_k n_k / A_k(z)`, where `n_k = (1 - r)·sqrt(1 - 2r cos 2θ + r²)` makes section k peak at exactly `g_k` (its gain in dB is a fit parameter). Python renders in the frequency domain for JAX (tested against `lfilter`); JavaScript filters in the time domain.
- **Timbre measure:** Hann window → |FFT|² → 40 area-normalized mel bands → log with a relative floor → orthonormal DCT → lifter. We keep c1..c20 and take the Euclidean distance.
- **Source and click rate are inputs, not estimates.** The user chooses a click train at a given rate (20–2000 Hz) or noise, on the page or with `fit_local.py --source/--rate`. The fit then searches only the resonators. Synthetic experiments use each target's true rate. Automatic detection was removed because it failed on real sounds in ways the user could hear: a steady "sh" was called clicks, and a vowel's formant pattern was read as a 1200 Hz pitch instead of its ~125 Hz voice.
- **Fitting:** 3K−1 unconstrained variables pass through a sigmoid onto bounds:
  - frequency on a log scale;
  - Q on a log scale in `[q_min, f / min_bandwidth_hz]`;
  - the gains of resonators 2..K within ±`gain_range_db` of resonator 1 (overall level doesn't affect the distance).
  - LPC + refine uses optax L-BFGS (zoom line search, 60 iterations) with exact JAX gradients.
  - CMA-ES uses pycma with a vmapped, jitted population evaluation (10 starts × 600 evaluations).
  - Adam uses 10 starts × 300 steps, vmapped over starts.
  - The browser runs Adam from several starts at once (300 steps, learning rate 0.1 with cosine decay), with exact gradients from TensorFlow.js, and keeps the best start. The starts are the LPC result plus random points uniform in [−2, 2] in the unconstrained space (as Python's random-start Adam): 16 starts for a click source (about 2 s), 4 for noise (about 9 s; its loss is costlier).
    - On the first 10 benchmark K=3 targets, 16 starts recovered 5 (median distance 0.26) where the LPC start alone recovered none (median 13.4).
- **Page cepstrum views:**
  - the 20 liftered coefficients the distance compares, for the target, the current match and every method;
  - the real cepstrum, with a marker at the click rate in use, to help choose the rate.

## Deviations from the original spec

- **Config location:** `config.json` lives in `docs/`, not at the repository root, because GitHub Pages serves only `docs/` and the page must read the same file. Python loads it from there, so there is still exactly one copy.
- **Band-limited clicks:** the click train is a sum of cosine harmonics up to Nyquist, not unit impulses rounded to whole samples. Rounding makes the train periodic only every few periods, and the cepstrum then reported the wrong rate (for example 50 Hz for a 150 Hz train). The band-limited train is exactly periodic for any rate and has the same flat harmonic spectrum.
- **Bandwidth floor instead of a Q ceiling:** `q_max` was replaced by `min_bandwidth_hz` = 15 Hz, so Q may reach f / 15: Q 10 at 150 Hz, Q 200 at 3 kHz.
  - Cricket pulses are a sharp 2–3 kHz tone that rings for about 10 ms, which needs Q of 100 or more.
  - A plain higher `q_max` would let low resonators ring past the 0.25 s render warm-up. With the floor, every resonator decays with a time constant of at most 21 ms.
  - Benchmark targets draw Q in 3–30 and cap it at f / 15.
- **Rate range 20–2000 Hz** (was 50–2000), so slow pulse trains such as a cricket chirping at 24 Hz are reachable.
- **Two log floors:**
  - The timbre analysis uses `log_floor_rel = 1e-4` (−40 dB). With a deeper floor, the near-empty valleys between harmonics dominated the distance: a 0.1% rate error cost as much as a 25-cent resonator error.
  - The plotted real cepstrum and spectrum use `rate_log_floor_rel = 1e-8`, so harmonics in quiet regions still show.
- **No automatic source decision:** earlier versions estimated the rate and detected the source automatically. Several detectors were tried (a cepstral peak with a voicing threshold, an amplitude-envelope rhythm detector, and comparing candidate excitations by fit distance). They worked on synthetic sounds but kept failing on real recordings, so the excitation is now chosen by the user.
- **Fast-click stress test:** the fits use a click source at the true rate, so the test isolates the resonator fit.
- **Parallel resonators instead of a cascade** (requested after the first version): each resonator now has its own peak gain, which is fitted. The overall level is still set after fitting by matching RMS level. The page has f, Q and gain sliders per resonator plus one Level slider.
  - **Effect on LPC:** LPC fits an all-pole model. That is exact for a cascade but not for a parallel bank, whose sum has zeros (dips between peaks). LPC alone and LPC + refine became much less reliable for K ≥ 2 (see the benchmark), while random-start methods are less affected.
  - **The spec's LPC test** (800/2600 Hz within 1%) now runs on an all-pole signal.
- **Long selections:** the page analyzes 0.25 s windows. For a longer selection (up to 1 s), it fits the steadiest 0.25 s inside it, using the same rule as the Python segment picker.
- **TensorFlow.js in the page:** the spec ruled out libraries, but gradients in the browser were requested later. TensorFlow.js is vendored in `docs/vendor/tf.js` (426 KB, about 120 KB gzipped) rather than loaded from a CDN, so the page stays self-contained.
- **Browser loss formulation:** TF.js core registers no gradients for its FFT and complex ops, and differentiating a full render on its CPU backend took about 0.25 s per step. The browser loss therefore uses the fact that the mel band energies are linear in the model's power response |H(ω)|². A matrix (the mel weights convolved with the Hann window's spectrum) is precomputed once per fit, and each step is one small matrix product.
  - **Clicks:** this is the steady-state spectrum, apart from cross terms between harmonics that are about −60 dB. It matches JAX's loss to about 1e-6.
  - **Noise:** it is the *expected* spectrum of filtered noise, not one noise realization. The reported distance still uses the realization, the same way Python does.
- **Page size:** `docs/*.html|js|css` comes to about 58 KB (about 19 KB gzipped), plus the TF.js bundle. This is over the 40 KB target; I kept the comments and readable code instead of compressing it.
- **Noise in parity:** NumPy and JavaScript use different random generators, so noise-source renders are not compared, only click-train renders.

## Credits

The real examples on the page (1 s excerpts in `docs/data/examples/`) come from these recordings:

- `soundreality-wind-blowing-457954.mp3` (wind)
- `Rattlesnake.ogg` (rattlesnake)
- `canada-goose-hissing-highpass-300hz.wav` (Canada goose, high-passed at 300 Hz)
- `Voiceless_palato-alveolar_sibilant.ogg` (spoken "ah")

The optional ESC-50 clips (`fetch_clips.py`) are by Karol J. Piczak, CC BY-NC 3.0, from freesound.org.

TensorFlow.js (`docs/vendor/tf.js`) is © Google LLC, Apache License 2.0; its license notices are kept at the end of the bundle.

Code: MIT License.
