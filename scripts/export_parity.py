"""Reference outputs for the JavaScript parity test (tests/parity.mjs).

For a few click-train cases (parallel resonators with gains), saves the
section gains, rendered segment, mel cepstrum, envelope, both rate
estimates (cepstrum and amplitude envelope), LPC coefficients and LPC
resonators, plus the
parameter mapping and one cepstral distance, the real cepstrum, and a
JAX value_and_grad of the fitting loss for the TensorFlow.js loss to match.
Noise renders are excluded because the two languages use different random
generators.

Writes tests/parity.json.
"""
import numpy as np

from _common import REPO_ROOT
import jax.numpy as jnp

from timbre.analysis import (amplitude_envelope, cepstral_distance, envelope_rate, estimate_rate, log_envelope_db,
                             mel_cepstrum, real_cepstrum, timbre_features)
from timbre.fit import loss_functions
from timbre.config import load_config
from timbre.io import write_json
from timbre.lpc import lpc_coefficients, lpc_resonators
from timbre.params import to_physical, to_unconstrained
from timbre.synth import cascade_denominator, make_source, render_reference, section_gains

CASES = [
    {"f_hz": [800.0, 2600.0], "q": [10.0, 13.0], "gain_db": [0.0, -6.0], "rate_hz": 200.0, "phase": 0.0},
    {"f_hz": [450.0, 1700.0, 5200.0], "q": [4.0, 22.0, 9.0], "gain_db": [0.0, 3.0, -12.0], "rate_hz": 137.5,
     "phase": 0.0},
    {"f_hz": [3000.0], "q": [150.0], "gain_db": [0.0], "rate_hz": 64.0, "phase": 0.0},
]


def main():
    cfg = load_config()
    cases = []
    for case in CASES:
        k = len(case["f_hz"])
        source = make_source(cfg, case["rate_hz"], phase_samples=case["phase"])
        segment = render_reference(source, case["f_hz"], case["q"], cfg, gain_db=case["gain_db"])
        cepstrum = np.asarray(mel_cepstrum(segment, cfg))
        rate_hz, peak, voiced = estimate_rate(segment, cfg)
        lpc_f, lpc_q, lpc_gain = lpc_resonators(segment, k, cfg)
        env_rate, env_conf = envelope_rate(segment, cfg)
        cases.append({
            **case,
            "denominator": cascade_denominator(case["f_hz"], case["q"], cfg["fs"]),
            "section_gains": section_gains(case["f_hz"], case["q"], case["gain_db"], cfg["fs"]),
            "envelope": amplitude_envelope(segment, cfg),
            "envelope_rate": {"rate_hz": env_rate, "confidence": env_conf},
            "segment": segment,
            "mel_cepstrum": cepstrum,
            "envelope_db": log_envelope_db(cepstrum, cfg)[1],
            "rate": {"rate_hz": rate_hz, "peak": peak, "voiced": voiced},
            "real_cepstrum": real_cepstrum(segment, cfg)[:int(cfg["fs"] / cfg["rate_min_hz"]) + 2],
            "lpc_a": lpc_coefficients(segment, 2 * k),
            "lpc_f_hz": lpc_f, "lpc_q": lpc_q, "lpc_gain_db": lpc_gain,
        })

    features = [np.asarray(timbre_features(np.asarray(c["segment"]), cfg)) for c in cases]
    u = to_unconstrained([500.0, 2000.0], [5.0, 80.0], [0.0, -7.0], cfg)
    f_back, q_back, gain_back = to_physical(u, 2, cfg)
    # Fitting loss and its gradient at a point away from the optimum: target =
    # case 0, model = 2 resonators with a phase-0 click source at the same rate.
    loss_u = to_unconstrained([900.0, 2400.0], [8.0, 15.0], [0.0, -5.0], cfg)
    loss_source = make_source(cfg, CASES[0]["rate_hz"])
    value, grad = loss_functions(2, cfg)["value_and_grad"](jnp.asarray(loss_u), loss_source, jnp.asarray(features[0]))

    write_json(REPO_ROOT / "tests" / "parity.json", {
        "loss": {"u": loss_u, "rate_hz": CASES[0]["rate_hz"], "value": float(value), "grad": np.asarray(grad)},
        "cases": cases,
        "distance_0_1": float(cepstral_distance(features[0], features[1])),
        "unconstrained": u, "physical_f_hz": np.asarray(f_back), "physical_q": np.asarray(q_back),
        "physical_gain_db": np.asarray(gain_back),
    }, digits=15)
    print("wrote tests/parity.json")


if __name__ == "__main__":
    main()
