"""Four ways to fit K resonators to a target segment.

All methods share the same objective: render the model (K parallel
resonators with their own gains, see synth.py) with the target's estimated
click rate (or noise), run the same analysis on model and target, and take
the cepstral distance (see analysis.py). The rate and source type are chosen
once (choose_excitation) and held fixed.

    fit_lpc          -- LPC of order 2K, resonators from the polynomial roots.
    fit_lpc_refine   -- start at the LPC result, then L-BFGS (optax) on the
                        cepstral distance with exact JAX gradients.
    fit_cmaes        -- CMA-ES (pycma) from random starts; the population is
                        evaluated in one vmapped, jitted call.
    fit_adam_random  -- Adam from random starts (baseline showing local minima).

Every method reports its number of loss evaluations and wall-clock time.
For a gradient method one evaluation is one value-and-gradient call.
"""
import json
import time
from dataclasses import dataclass, field

import cma
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .analysis import cepstral_distance, envelope_rate, estimate_rate, timbre_features
from .lpc import lpc_resonators
from .params import n_params, sort_by_frequency, to_physical, to_unconstrained
from .synth import make_source, render_jax, render_reference


@dataclass
class Target:
    """A segment plus everything the fit needs that does not depend on K."""
    segment: np.ndarray
    features: np.ndarray
    rate_hz: float
    source_type: str
    source: np.ndarray


@dataclass
class FitResult:
    """Outcome of one method on one target.

    runs holds (f_hz, q, gain_db, distance) for each random start; the
    top-level fields describe the best run. gain_db is relative to the
    loudest resonator (0 dB).
    """
    method: str
    f_hz: np.ndarray
    q: np.ndarray
    gain_db: np.ndarray
    rate_hz: float
    source_type: str
    distance: float
    evals: int
    time_s: float
    runs: list = field(default_factory=list)


def lpc_fit_distance(segment, features, source_type, rate_hz, k, cfg):
    """Cepstral distance of the LPC resonators rendered with a given excitation."""
    f_hz, q, gain_db = lpc_resonators(segment, k, cfg)
    source = make_source(cfg, rate_hz, source_type, seed=cfg["random_seed"])
    model = render_reference(source, f_hz, q, cfg, gain_db=gain_db)
    return float(cepstral_distance(timbre_features(model, cfg), features))


def choose_excitation(segment, features, k, cfg):
    """Choose the source ("clicks" or "noise") and the click rate.

    Two rate detectors, each with a confidence:
      cepstrum (estimate_rate)  -- regular harmonics across the spectrum;
                                   confident when its peak >= voicing_threshold.
      envelope (envelope_rate)  -- the loudness outline repeats; catches a
                                   narrow tone pulsed at a rate (crickets),
                                   where the cepstrum fails; confident when
                                   its correlation >= envelope_threshold.
    Decision:
      cepstrum confident, envelope not or agreeing (within 50 cents)
                                    -> clicks at the cepstral rate
      both confident, disagreeing   -> clicks at either rate
      only the envelope confident   -> clicks at the envelope rate (noise
                                       envelopes stay far below the threshold)
      neither, cepstral rate below weak_cepstrum_min_rate_hz
                                    -> noise (a weak peak at a slow rate is
                                       usually chance: slow click trains are
                                       caught by the envelope instead)
      neither                       -> clicks at the cepstral rate, or noise
    With two candidates, the LPC resonators are rendered with each and the
    candidate with the smaller cepstral distance wins.

    Returns (source_type, rate_hz).
    """
    cep_rate, _, cep_ok = estimate_rate(segment, cfg)
    env_rate, env_conf = envelope_rate(segment, cfg)
    env_ok = env_conf >= cfg["envelope_threshold"]
    agree = env_ok and abs(1200.0 * np.log2(cep_rate / env_rate)) < 50.0
    if cep_ok and (agree or not env_ok):
        return "clicks", cep_rate
    if env_ok and not cep_ok:
        return "clicks", env_rate
    if cep_ok:
        candidates = [("clicks", cep_rate), ("clicks", env_rate)]
    elif cep_rate < cfg["weak_cepstrum_min_rate_hz"]:
        return "noise", cep_rate
    else:
        candidates = [("clicks", cep_rate), ("noise", cep_rate)]
    return min(candidates, key=lambda c: lpc_fit_distance(segment, features, c[0], c[1], k, cfg))


def prepare_target(segment, cfg, k, source_type=None):
    """Choose the excitation and compute the target features.

    source_type=None decides with choose_excitation; pass "clicks" or
    "noise" to force the source type (the rate is still chosen
    automatically). The model source has phase 0 and a fixed noise seed, so
    the loss is deterministic.
    """
    segment = np.asarray(segment, float)
    features = np.asarray(timbre_features(jnp.asarray(segment), cfg))
    chosen_type, rate_hz = choose_excitation(segment, features, k, cfg)
    if source_type is None:
        source_type = chosen_type
    source = make_source(cfg, rate_hz, source_type, phase_samples=0.0, seed=cfg["random_seed"])
    return Target(segment, features, rate_hz, source_type, source)


_LOSS_CACHE = {}


def loss_functions(k, cfg):
    """Jitted loss functions for K resonators (built once per K and config).

    Returns a dict with:
        "single":          distance(u, source, features)
        "batch":           vmapped over a population of u
        "value_and_grad":  (distance, gradient) for one u
        "raw":             the un-jitted distance function
    """
    key = (k, json.dumps(cfg, sort_keys=True))
    if key in _LOSS_CACHE:
        return _LOSS_CACHE[key]

    def distance_from_u(u, source, target_features):
        f_hz, q, gain_db = to_physical(u, k, cfg)
        audio = render_jax(source, f_hz, q, cfg, gain_db)
        return cepstral_distance(timbre_features(audio, cfg), target_features)

    functions = {
        "single": jax.jit(distance_from_u),
        "batch": jax.jit(jax.vmap(distance_from_u, in_axes=(0, None, None))),
        "value_and_grad": jax.jit(jax.value_and_grad(distance_from_u)),
        "raw": distance_from_u,
    }
    _LOSS_CACHE[key] = functions
    return functions


def _result(method, u, k, cfg, target, distance, evals, start_time, runs=()):
    f_hz, q, gain_db = sort_by_frequency(*to_physical(jnp.asarray(u), k, cfg))
    return FitResult(method, f_hz, q, gain_db, target.rate_hz, target.source_type, float(distance),
                     int(evals), time.perf_counter() - start_time, list(runs))


def fit_lpc(target, k, cfg):
    """LPC of order 2K; one extra loss evaluation reports its distance."""
    start = time.perf_counter()
    u = to_unconstrained(*lpc_resonators(target.segment, k, cfg), cfg)
    distance = loss_functions(k, cfg)["single"](jnp.asarray(u), target.source, target.features)
    return _result("LPC", u, k, cfg, target, distance, 1, start)


def _lbfgs_runner(k, cfg):
    """A jitted L-BFGS step with a zoom line search on the cepstral distance."""
    key = ("lbfgs", k, json.dumps(cfg, sort_keys=True))
    if key in _LOSS_CACHE:
        return _LOSS_CACHE[key]
    raw = loss_functions(k, cfg)["raw"]
    solver = optax.lbfgs()

    @jax.jit
    def step(u, state, source, features):
        def objective(params):
            return raw(params, source, features)
        value, grad = optax.value_and_grad_from_state(objective)(u, state=state)
        updates, state = solver.update(grad, state, u, value=value, grad=grad, value_fn=objective)
        line_search_steps = optax.tree_utils.tree_get(state, "num_linesearch_steps")
        return optax.apply_updates(u, updates), state, value, line_search_steps

    _LOSS_CACHE[key] = (solver, step)
    return solver, step


def fit_lpc_refine(target, k, cfg, iterations=60):
    """Start at the LPC answer and run L-BFGS on the cepstral distance.

    Keeps the best point seen, in case the last step is worse or not finite.
    Evaluations count one value-and-gradient call per iteration plus every
    line-search trial.
    """
    start = time.perf_counter()
    u = jnp.asarray(to_unconstrained(*lpc_resonators(target.segment, k, cfg), cfg))
    solver, step = _lbfgs_runner(k, cfg)
    state = solver.init(u)
    best_u, best_value, evals = u, np.inf, 0
    for _ in range(iterations):
        new_u, state, value, line_search_steps = step(u, state, target.source, target.features)
        evals += 1 + int(line_search_steps)
        if np.isfinite(float(value)) and float(value) < best_value:
            best_u, best_value = u, float(value)
        if not np.all(np.isfinite(np.asarray(new_u))):
            break
        u = new_u
    final_value = float(loss_functions(k, cfg)["single"](u, target.source, target.features))
    evals += 1
    if np.isfinite(final_value) and final_value < best_value:
        best_u, best_value = u, final_value
    return _result("LPC + refine", best_u, k, cfg, target, best_value, evals, start)


def fit_cmaes(target, k, cfg, n_starts=10, max_evals_per_start=600, seed=0):
    """CMA-ES from n_starts random points in the unconstrained space.

    Starts are uniform in [-2, 2] (fractions 0.12..0.88 of each range),
    initial step size 1.0. Returns the best start; all starts are in runs.
    """
    start = time.perf_counter()
    batch = loss_functions(k, cfg)["batch"]
    rng = np.random.default_rng(seed)
    runs, evals = [], 0
    best_u, best_value = None, np.inf
    for _ in range(n_starts):
        x0 = rng.uniform(-2.0, 2.0, n_params(k))
        options = {"seed": int(rng.integers(1, 2**31 - 1)), "maxfevals": max_evals_per_start, "verbose": -9}
        strategy = cma.CMAEvolutionStrategy(x0, 1.0, options)
        while not strategy.stop():
            population = strategy.ask()
            values = np.asarray(batch(jnp.asarray(np.array(population)), target.source, target.features))
            values = np.where(np.isfinite(values), values, 1e6)
            strategy.tell(population, values.tolist())
            evals += len(population)
        u, value = strategy.result.xbest, float(strategy.result.fbest)
        runs.append((*sort_by_frequency(*to_physical(jnp.asarray(u), k, cfg)), value))
        if value < best_value:
            best_u, best_value = u, value
    return _result("CMA-ES", best_u, k, cfg, target, best_value, evals, start, runs)


def _adam_runner(k, cfg, steps, learning_rate):
    """Jitted Adam over a batch of starts (vmap) for a fixed number of steps (scan)."""
    key = ("adam", k, steps, learning_rate, json.dumps(cfg, sort_keys=True))
    if key in _LOSS_CACHE:
        return _LOSS_CACHE[key]
    raw = loss_functions(k, cfg)["raw"]
    optimizer = optax.adam(learning_rate)

    def run_one(u0, source, features):
        def step(carry, _):
            u, opt_state, best_u, best_value = carry
            value, grad = jax.value_and_grad(raw)(u, source, features)
            improved = value < best_value
            best_u = jnp.where(improved, u, best_u)
            best_value = jnp.where(improved, value, best_value)
            updates, opt_state = optimizer.update(grad, opt_state)
            return (optax.apply_updates(u, updates), opt_state, best_u, best_value), None
        initial = (u0, optimizer.init(u0), u0, jnp.inf)
        (_, _, best_u, best_value), _ = jax.lax.scan(step, initial, None, length=steps)
        return best_u, best_value

    runner = jax.jit(jax.vmap(run_one, in_axes=(0, None, None)))
    _LOSS_CACHE[key] = runner
    return runner


def fit_adam_random(target, k, cfg, n_starts=10, steps=300, learning_rate=0.05, seed=0):
    """Adam from n_starts random points; keeps the best point of each trajectory."""
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    starts = jnp.asarray(rng.uniform(-2.0, 2.0, (n_starts, n_params(k))))
    best_u, best_values = _adam_runner(k, cfg, steps, learning_rate)(starts, target.source, target.features)
    best_u, best_values = np.asarray(best_u), np.asarray(best_values)
    runs = []
    for i in range(n_starts):
        runs.append((*sort_by_frequency(*to_physical(jnp.asarray(best_u[i]), k, cfg)), float(best_values[i])))
    winner = int(np.argmin(best_values))
    return _result("Adam (random)", best_u[winner], k, cfg, target, best_values[winner],
                   n_starts * steps, start, runs)


METHODS = {
    "LPC": fit_lpc,
    "LPC + refine": fit_lpc_refine,
    "CMA-ES": fit_cmaes,
    "Adam (random)": fit_adam_random,
}


def gain_for_match(target, result, cfg):
    """Linear gain that gives the model the target's RMS level.

    The cepstral distance ignores level, so gain is set after the fit.
    """
    audio = render_reference(target.source, result.f_hz, result.q, cfg, gain_db=result.gain_db)
    return float(np.sqrt(np.mean(target.segment**2)) / max(np.sqrt(np.mean(audio**2)), 1e-12))
