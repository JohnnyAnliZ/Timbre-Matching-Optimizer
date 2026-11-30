"""Reference outputs for the JavaScript parity test (tests/parity.mjs).

For a few click-train cases, saves the rendered segment, mel cepstrum,
envelope, rate estimate, LPC coefficients and LPC resonators, plus the
parameter mapping and one cepstral distance. Noise is excluded because
the two languages use different random generators.

Writes tests/parity.json.
"""
import numpy as np

from _common import REPO_ROOT
from timbre.analysis import cepstral_distance, estimate_rate, log_envelope_db, mel_cepstrum, timbre_features
from timbre.config import load_config
from timbre.io import write_json
from timbre.lpc import lpc_coefficients, lpc_resonators
from timbre.params import to_physical, to_unconstrained
from timbre.synth import cascade_denominator, make_source, render_reference

CASES = [
    {"f_hz": [800.0, 2600.0], "q": [10.0, 13.0], "rate_hz": 200.0, "phase": 0.0},
    {"f_hz": [450.0, 1700.0, 5200.0], "q": [4.0, 22.0, 9.0], "rate_hz": 137.5, "phase": 0.0},
    {"f_hz": [3000.0], "q": [30.0], "rate_hz": 640.0, "phase": 0.0},
]


def main():
    cfg = load_config()
    cases = []
    for case in CASES:
        k = len(case["f_hz"])
        source = make_source(cfg, case["rate_hz"], phase_samples=case["phase"])
        segment = render_reference(source, case["f_hz"], case["q"], cfg)
        cepstrum = np.asarray(mel_cepstrum(segment, cfg))
        rate_hz, peak, voiced = estimate_rate(segment, cfg)
        lpc_f, lpc_q = lpc_resonators(segment, k, cfg)
        cases.append({
            **case,
            "denominator": cascade_denominator(case["f_hz"], case["q"], cfg["fs"]),
            "segment": segment,
            "mel_cepstrum": cepstrum,
            "envelope_db": log_envelope_db(cepstrum, cfg)[1],
            "rate": {"rate_hz": rate_hz, "peak": peak, "voiced": voiced},
            "lpc_a": lpc_coefficients(segment, 2 * k),
            "lpc_f_hz": lpc_f, "lpc_q": lpc_q,
        })

    features = [np.asarray(timbre_features(np.asarray(c["segment"]), cfg)) for c in cases]
    u = to_unconstrained([500.0, 2000.0], [5.0, 20.0], cfg)
    f_back, q_back = to_physical(u, 2, cfg)
    write_json(REPO_ROOT / "tests" / "parity.json", {
        "cases": cases,
        "distance_0_1": float(cepstral_distance(features[0], features[1])),
        "unconstrained": u, "physical_f_hz": np.asarray(f_back), "physical_q": np.asarray(q_back),
    }, digits=15)
    print("wrote tests/parity.json")


if __name__ == "__main__":
    main()
