"""Loss landscape: sweep f1 with everything else at the truth.

Compares the cepstral distance with a plain log-magnitude-spectrum MSE
(dB, per FFT bin). The spectral MSE is dominated by the harmonic ripple, so
it is bumpy; the cepstral distance compares smoothed envelopes and is
smoother, with a wider basin around the true f1.

Writes docs/data/landscape.json.
"""
import numpy as np

from _common import DOCS_DATA
from timbre.analysis import cepstral_distance, power_spectrum, timbre_features
from timbre.config import load_config
from timbre.io import write_json
from timbre.synth import make_source, render_reference

TRUE_F = [800.0, 2600.0]
TRUE_Q = [10.0, 13.0]
RATE_HZ = 200.0


def log_spectrum_db(segment, cfg):
    """Power spectrum in dB with the same relative floor as the analysis."""
    power = np.asarray(power_spectrum(segment, cfg))
    return 10.0 * np.log10(power + cfg["log_floor_rel"] * power.max())


def main():
    cfg = load_config()
    source = make_source(cfg, RATE_HZ)
    target = render_reference(source, TRUE_F, TRUE_Q, cfg)
    target_features = timbre_features(target, cfg)
    target_db = log_spectrum_db(target, cfg)
    target_db -= target_db.mean()

    f1_grid = np.geomspace(300.0, 3500.0, 240)
    cepstral, spectral = [], []
    for f1 in f1_grid:
        model = render_reference(source, [f1, TRUE_F[1]], TRUE_Q, cfg)
        cepstral.append(float(cepstral_distance(timbre_features(model, cfg), target_features)))
        model_db = log_spectrum_db(model, cfg)
        # Remove the mean dB so the MSE also ignores gain, like the cepstral distance.
        spectral.append(float(np.mean((model_db - model_db.mean() - target_db) ** 2)))

    write_json(DOCS_DATA / "landscape.json", {
        "f1_hz": f1_grid, "true_f1_hz": TRUE_F[0], "cepstral_distance": cepstral, "spectral_mse_db2": spectral,
    })
    print("landscape: min cepstral at", round(f1_grid[int(np.argmin(cepstral))], 1),
          "Hz, min spectral MSE at", round(f1_grid[int(np.argmin(spectral))], 1), "Hz")


if __name__ == "__main__":
    main()
