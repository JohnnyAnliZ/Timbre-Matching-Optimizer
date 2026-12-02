"""Synthetic benchmark: how often does each method find the true resonators?

For K in {1, 2, 3}: 30 random targets (rate 100-400 Hz, random click phase),
10 random starts per target for CMA-ES and Adam. Every fit uses a click
source at the target's true rate (phase 0), so only the resonators are
searched for. A fit succeeds when every
sorted frequency is within 25 cents of the truth.

Writes docs/data/benchmark.json and prints a summary table.
Usage: python scripts/run_benchmark.py [targets_per_K]
"""
import sys

import numpy as np

from _common import DOCS_DATA
from timbre import fit
from timbre.config import load_config
from timbre.io import write_json
from timbre.params import cents_error
from timbre.synth import make_source, render_reference

K_VALUES = [1, 2, 3]
N_STARTS = 10
SUCCESS_CENTS = 25.0


def random_body(k, rng, cfg):
    """K parallel resonators.

    f log-uniform in 200-6000 Hz, at least 300 cents apart; Q log-uniform in
    3-30, then capped at f / min_bandwidth_hz so the body is inside the
    model's bounds; peak gains uniform in -15..0 dB.
    """
    while True:
        f_hz = np.sort(np.exp(rng.uniform(np.log(200.0), np.log(6000.0), k)))
        if k == 1 or np.min(np.diff(1200.0 * np.log2(f_hz))) >= 300.0:
            break
    q = np.minimum(np.exp(rng.uniform(np.log(3.0), np.log(30.0), k)), f_hz / cfg["min_bandwidth_hz"])
    gain_db = rng.uniform(-15.0, 0.0, k)
    return f_hz, q, gain_db


def random_target(k, rng, cfg):
    """Render one random synthetic target; returns (Target, true_f, true_q)."""
    f_hz, q, gain_db = random_body(k, rng, cfg)
    rate_hz = rng.uniform(100.0, 400.0)
    phase = rng.uniform(0.0, cfg["fs"] / rate_hz)
    segment = render_reference(make_source(cfg, rate_hz, phase_samples=phase), f_hz, q, cfg, gain_db=gain_db)
    return fit.prepare_target(segment, cfg, "clicks", rate_hz), f_hz, q


def run_method(name, target, k, cfg, seed):
    """Call a method with the benchmark's settings."""
    if name in ("CMA-ES", "Adam (random)"):
        return fit.METHODS[name](target, k, cfg, n_starts=N_STARTS, seed=seed)
    return fit.METHODS[name](target, k, cfg)


def summarize(records):
    """Medians and success rates over a list of per-target records."""
    return {
        "success_rate_per_run": float(np.mean([r["run_success"] for r in records])),
        "success_rate": float(np.mean([r["success"] for r in records])),
        "median_distance": float(np.median([r["distance"] for r in records])),
        "median_cents": float(np.median([r["cents"] for r in records])),
        "median_time_s": float(np.median([r["time_s"] for r in records])),
        "median_evals": float(np.median([r["evals"] for r in records])),
    }


def main():
    cfg = load_config()
    n_targets = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    summary = {name: {} for name in fit.METHODS}

    for k in K_VALUES:
        rng = np.random.default_rng(cfg["random_seed"] + 100 * k)
        # Compile every jitted function once so timings exclude compilation.
        warm_target, _, _ = random_target(k, np.random.default_rng(999), cfg)
        for name in fit.METHODS:
            run_method(name, warm_target, k, cfg, seed=0)

        records = {name: [] for name in fit.METHODS}
        for i in range(n_targets):
            target, true_f, _ = random_target(k, rng, cfg)
            for name in fit.METHODS:
                result = run_method(name, target, k, cfg, seed=i)
                cents = cents_error(result.f_hz, true_f)
                runs = result.runs or [(result.f_hz, result.q, result.gain_db, result.distance)]
                run_success = np.mean([np.all(cents_error(run[0], true_f) < SUCCESS_CENTS) for run in runs])
                records[name].append({
                    "success": bool(np.all(cents < SUCCESS_CENTS)),
                    "run_success": float(run_success),
                    "distance": result.distance,
                    "cents": float(np.median(cents)),
                    "time_s": result.time_s,
                    "evals": result.evals,
                })
            print(f"K={k} target {i + 1}/{n_targets}", flush=True)
        for name in fit.METHODS:
            summary[name][str(k)] = summarize(records[name])

    write_json(DOCS_DATA / "benchmark.json", {
        "methods": list(fit.METHODS), "k_values": K_VALUES, "targets_per_k": n_targets,
        "starts": N_STARTS, "success_cents": SUCCESS_CENTS, "summary": summary,
    })

    print(f"\n{'method':15s} K  success  per-run  med.dist  med.cents  med.time  med.evals")
    for name in fit.METHODS:
        for k in K_VALUES:
            s = summary[name][str(k)]
            print(f"{name:15s} {k}  {s['success_rate']:7.2f}  {s['success_rate_per_run']:7.2f}  "
                  f"{s['median_distance']:8.3f}  {s['median_cents']:9.1f}  {s['median_time_s']:7.3f}s  "
                  f"{s['median_evals']:9.0f}")


if __name__ == "__main__":
    main()
