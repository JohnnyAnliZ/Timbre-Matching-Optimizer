"""Fast-click stress test: frequency error vs. click rate.

Fixed body: 800 Hz (Q 10) and 2600 Hz (Q 13). The click rate sweeps from
100 to 1600 Hz. As the rate rises, the harmonics sample the envelope more
sparsely, so LPC (which fits the spectrum's harmonic peaks) degrades. The
source is declared as clicks so the test isolates the resonator fit; the
rate itself is still estimated from the cepstrum.

Writes docs/data/stress.json.
"""
import numpy as np

from _common import DOCS_DATA
from timbre import fit
from timbre.config import load_config
from timbre.io import write_json
from timbre.params import cents_error
from timbre.synth import make_source, render_reference

TRUE_F = np.array([800.0, 2600.0])
TRUE_Q = np.array([10.0, 13.0])
RATES = [100, 150, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400, 1600]
PHASES = [0.0, 3.7, 11.2]
SETTINGS = {"CMA-ES": {"n_starts": 4}, "Adam (random)": {"n_starts": 10}}


def main():
    cfg = load_config()
    errors = {name: [] for name in fit.METHODS}
    estimated_rates = []
    for rate in RATES:
        per_method = {name: [] for name in fit.METHODS}
        rates_here = []
        for phase in PHASES:
            segment = render_reference(make_source(cfg, rate, phase_samples=phase), TRUE_F, TRUE_Q, cfg)
            target = fit.prepare_target(segment, cfg, 2, source_type="clicks")
            rates_here.append(target.rate_hz)
            for name, method in fit.METHODS.items():
                result = method(target, 2, cfg, **SETTINGS.get(name, {}))
                per_method[name].append(float(np.mean(cents_error(result.f_hz, TRUE_F))))
        for name in fit.METHODS:
            errors[name].append(float(np.median(per_method[name])))
        estimated_rates.append(float(np.median(rates_here)))
        print(f"rate {rate:5d} Hz (est. {estimated_rates[-1]:7.1f}): " +
              "  ".join(f"{name} {errors[name][-1]:7.1f}c" for name in fit.METHODS), flush=True)

    write_json(DOCS_DATA / "stress.json", {
        "rates_hz": RATES, "estimated_rates_hz": estimated_rates, "true_f_hz": TRUE_F, "true_q": TRUE_Q,
        "mean_abs_cents": errors,
    })


if __name__ == "__main__":
    main()
