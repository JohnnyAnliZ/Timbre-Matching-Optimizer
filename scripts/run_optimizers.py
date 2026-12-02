"""Search-method comparison on the benchmark's 30 K=3 parallel targets.

Methods, all on the same loss (a click source at the target's true rate,
render_jax, and the liftered mel-cepstral distance):
    random search        -- i.i.d. points uniform over the parameter bounds
                            (uniform fractions of each range); keep the best.
    Nelder-Mead (multi)  -- scipy Nelder-Mead (adaptive) from each start.
    Adam (multi)         -- Adam (lr 0.05, as fit.fit_adam_random) from each start.

Starts: one scrambled Sobol set per target, fractions 0.05..0.95 of every
range (f, Q, gain), shared by Nelder-Mead and Adam. A budget is
(S starts) x (E evaluations per start); random search gets S x E points.
One evaluation is one loss value for random search and Nelder-Mead, and one
value-and-gradient for Adam (about twice the cost; wall-clock time shows it).
Each method reports the best-loss patch over its starts; "any start" says
whether at least one start found the truth.

For each target the true patch is scored with the same loss, and Adam is
run from the true patch (1000 steps) to see whether the loss keeps the truth
as a local minimum.

Writes docs/data/optimizers.json and prints a summary table.
Usage: python scripts/run_optimizers.py [n_targets]
"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.optimize import minimize
from scipy.stats import qmc

from _common import DOCS_DATA
from run_benchmark import SUCCESS_CENTS, random_body
from timbre import fit
from timbre.config import load_config
from timbre.io import write_json
from timbre.params import cents_error, n_params, sort_by_frequency, to_physical, to_unconstrained
from timbre.synth import make_source, render_reference

K = 3
STARTS = [1, 4, 16, 32]
PER_START = [100, 300, 1000]
ADAM_LR = 0.05
NM_STEP = 0.5        # initial simplex edge in u
RANDOM_CHUNK = 100   # random-search batch size (all budgets are multiples)


def logit(p):
    return np.log(p / (1.0 - p))


def sorted_f(u, cfg):
    return sort_by_frequency(*to_physical(jnp.asarray(u), K, cfg))[0]


def recovered(u, true_f, cfg):
    return bool(np.all(cents_error(sorted_f(u, cfg), true_f) < SUCCESS_CENTS))


def make_target(rng, cfg):
    """As run_benchmark.random_target (same draws in the same order), keeping the truth."""
    f_hz, q, gain_db = random_body(K, rng, cfg)
    rate_hz = rng.uniform(100.0, 400.0)
    phase = rng.uniform(0.0, cfg["fs"] / rate_hz)
    segment = render_reference(make_source(cfg, rate_hz, phase_samples=phase), f_hz, q, cfg, gain_db=gain_db)
    return fit.prepare_target(segment, cfg, "clicks", rate_hz), {"f_hz": f_hz, "q": q, "gain_db": gain_db, "rate_hz": rate_hz}


def score_truth(target, truth, cfg, losses, adam_init, adam_segment):
    """Loss of the true patch under the fit's loss, and Adam started from it."""
    u_true = to_unconstrained(truth["f_hz"], truth["q"], truth["gain_db"], cfg)
    true_loss = float(losses["single"](jnp.asarray(u_true), target.source, target.features))
    polished = run_adam(u_true[None, :], target, adam_init, adam_segment)[max(PER_START)]
    return {
        "f_hz": truth["f_hz"].tolist(), "q": truth["q"].tolist(), "gain_db": truth["gain_db"].tolist(),
        "rate_hz": float(truth["rate_hz"]),
        "true_loss": true_loss, "polished_loss": float(polished[1][0]),
        "polished_recovered": recovered(polished[0][0], truth["f_hz"], cfg),
        "polished_f_hz": sorted_f(polished[0][0], cfg).tolist(),
    }


def adam_segments(cfg):
    """Jitted, vmapped Adam that runs a given number of steps and carries its state,
    so one trajectory can be checkpointed at 100, 300 and 1000 steps."""
    raw = fit.loss_functions(K, cfg)["raw"]
    optimizer = optax.adam(ADAM_LR)

    def run(carry, source, features, steps):
        def step(c, _):
            u, opt_state, best_u, best_v = c
            value, grad = jax.value_and_grad(raw)(u, source, features)
            better = value < best_v
            best_u, best_v = jnp.where(better, u, best_u), jnp.where(better, value, best_v)
            updates, opt_state = optimizer.update(grad, opt_state)
            return (optax.apply_updates(u, updates), opt_state, best_u, best_v), None
        return jax.lax.scan(step, carry, None, length=steps)[0]

    runners = {}

    def segment(carry, source, features, steps):
        if steps not in runners:
            runners[steps] = jax.jit(jax.vmap(lambda c, s, f: run(c, s, f, steps), in_axes=(0, None, None)))
        return runners[steps](carry, source, features)

    def init(u0):
        u0 = jnp.asarray(u0)
        return jax.vmap(lambda u: (u, optimizer.init(u), u, jnp.inf))(u0)

    return init, segment


def run_adam(starts, target, init, segment):
    """Adam from each start; returns {E: (best_u [S,n], best_v [S], seconds)} cumulative."""
    out, carry, elapsed, done = {}, init(starts), 0.0, 0
    for e in PER_START:
        t0 = time.perf_counter()
        carry = segment(carry, target.source, target.features, e - done)
        jax.block_until_ready(carry)
        elapsed += time.perf_counter() - t0
        done = e
        out[e] = (np.asarray(carry[2]), np.asarray(carry[3]), elapsed)
    return out


def run_nelder_mead(x0, target, single):
    """One Nelder-Mead run; best point and cumulative time at each checkpoint in PER_START."""
    marks, state = {}, {"n": 0, "best_v": np.inf, "best_u": x0, "t0": time.perf_counter()}

    def objective(u):
        v = float(single(jnp.asarray(u), target.source, target.features))
        v = v if np.isfinite(v) else 1e6
        state["n"] += 1
        if v < state["best_v"]:
            state["best_v"], state["best_u"] = v, np.array(u)
        if state["n"] in PER_START:
            marks[state["n"]] = (state["best_u"], state["best_v"], time.perf_counter() - state["t0"])
        return v

    simplex = np.vstack([x0, x0 + NM_STEP * np.eye(len(x0))])
    minimize(objective, x0, method="Nelder-Mead",
             options={"maxfev": max(PER_START), "adaptive": True, "initial_simplex": simplex,
                      "xatol": 1e-8, "fatol": 1e-8})
    for e in PER_START:  # converged early: the final answer holds for larger budgets
        marks.setdefault(e, (state["best_u"], state["best_v"], time.perf_counter() - state["t0"]))
    return marks


def run_random(target, batch, rng, cfg):
    """Best-so-far after every RANDOM_CHUNK points, up to the largest budget."""
    total = max(STARTS) * max(PER_START)
    best_v, best_u, elapsed, trace = np.inf, None, 0.0, {}
    for done in range(RANDOM_CHUNK, total + 1, RANDOM_CHUNK):
        u = logit(np.clip(rng.uniform(size=(RANDOM_CHUNK, n_params(K))), 1e-4, 1 - 1e-4))
        t0 = time.perf_counter()
        values = np.asarray(batch(jnp.asarray(u), target.source, target.features))
        elapsed += time.perf_counter() - t0
        values = np.where(np.isfinite(values), values, np.inf)
        i = int(np.argmin(values))
        if values[i] < best_v:
            best_v, best_u = float(values[i]), u[i]
        trace[done] = (best_u, best_v, elapsed)
    return trace


def main():
    cfg = load_config()
    n_targets = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    losses = fit.loss_functions(K, cfg)
    adam_init, adam_segment = adam_segments(cfg)

    # Same targets as run_benchmark.py for K=3 (same generator and seed).
    rng = np.random.default_rng(cfg["random_seed"] + 100 * K)
    targets = [make_target(rng, cfg) for _ in range(n_targets)]

    # Compile everything once, outside the timings.
    warm = targets[0][0]
    run_adam(np.zeros((1, n_params(K))), warm, adam_init, adam_segment)
    for s in STARTS:
        run_adam(np.zeros((s, n_params(K))), warm, adam_init, adam_segment)
    losses["single"](jnp.zeros(n_params(K)), warm.source, warm.features)
    losses["batch"](jnp.zeros((RANDOM_CHUNK, n_params(K))), warm.source, warm.features)

    methods = ["Random search", "Nelder-Mead", "Adam"]
    records = {m: {f"{s}x{e}": [] for s in STARTS for e in PER_START} for m in methods}
    truth_records = []

    for i, (target, truth) in enumerate(targets):
        true_f = truth["f_hz"]
        sobol = qmc.Sobol(n_params(K), scramble=True, seed=1000 + i)
        starts = logit(0.05 + 0.9 * sobol.random(max(STARTS)))

        adam = {s: run_adam(starts[:s], target, adam_init, adam_segment) for s in STARTS}
        nm = [run_nelder_mead(x0, target, losses["single"]) for x0 in starts]
        rand = run_random(target, losses["batch"], np.random.default_rng(2000 + i), cfg)

        for s in STARTS:
            for e in PER_START:
                key = f"{s}x{e}"
                bu, bv, sec = adam[s][e]
                j = int(np.argmin(bv))
                records["Adam"][key].append({
                    "loss": float(bv[j]), "recovered": recovered(bu[j], true_f, cfg),
                    "any": any(recovered(u, true_f, cfg) for u in bu), "time_s": sec})
                runs = [nm[j][e] for j in range(s)]
                j = int(np.argmin([r[1] for r in runs]))
                records["Nelder-Mead"][key].append({
                    "loss": float(runs[j][1]), "recovered": recovered(runs[j][0], true_f, cfg),
                    "any": any(recovered(r[0], true_f, cfg) for r in runs),
                    "time_s": float(sum(r[2] for r in runs))})
                ru, rv, sec = rand[s * e]
                records["Random search"][key].append({
                    "loss": rv, "recovered": recovered(ru, true_f, cfg), "any": None, "time_s": sec})

        truth_records.append(score_truth(target, truth, cfg, losses, adam_init, adam_segment))
        best_any = min(records[m][f"{max(STARTS)}x{max(PER_START)}"][-1]["loss"] for m in methods)
        tr = truth_records[-1]
        print(f"target {i + 1}/{n_targets}: true loss {tr['true_loss']:.2f}, Adam from truth {tr['polished_loss']:.2f} "
              f"({'stays' if tr['polished_recovered'] else 'drifts'}), best found {best_any:.2f}", flush=True)

    summary = {}
    for m in methods:
        summary[m] = {}
        for key, rs in records[m].items():
            summary[m][key] = {
                "recovery": float(np.mean([r["recovered"] for r in rs])),
                "any_start_recovery": None if rs[0]["any"] is None else float(np.mean([r["any"] for r in rs])),
                "median_loss": float(np.median([r["loss"] for r in rs])),
                "median_time_s": float(np.median([r["time_s"] for r in rs])),
                "beats_truth": float(np.mean([r["loss"] < t["true_loss"] - 1e-6 for r, t in zip(rs, truth_records)])),
            }

    write_json(DOCS_DATA / "optimizers.json", {
        "k": K, "targets": n_targets, "starts": STARTS, "per_start_evals": PER_START,
        "success_cents": SUCCESS_CENTS, "summary": summary, "truth": truth_records,
    })

    print(f"\n{'method':14s} {'starts x evals':>14s} {'total':>6s}  recov  any-start  med.loss  beats-truth  med.time")
    for m in methods:
        for s in STARTS:
            for e in PER_START:
                x = summary[m][f"{s}x{e}"]
                anys = "    -    " if x["any_start_recovery"] is None else f"{x['any_start_recovery']:9.2f}"
                print(f"{m:14s} {f'{s} x {e}':>14s} {s * e:6d}  {x['recovery']:5.2f}  {anys}  {x['median_loss']:8.2f}  "
                      f"{x['beats_truth']:11.2f}  {x['median_time_s']:7.2f}s")
    t = truth_records
    print(f"\ntrue patch: median loss {np.median([r['true_loss'] for r in t]):.2f}; "
          f"Adam from the truth stays within 25 cents on {sum(r['polished_recovered'] for r in t)}/{len(t)} "
          f"(median loss {np.median([r['polished_loss'] for r in t]):.2f})")


if __name__ == "__main__":
    main()
