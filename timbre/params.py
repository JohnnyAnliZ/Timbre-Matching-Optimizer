"""Bounded parameterization used by every optimizer.

The optimizers work on an unconstrained vector u of length 3K - 1:
    u[0:K]       frequencies
    u[K:2K]      Q values
    u[2K:3K-1]   gains of resonators 2..K relative to resonator 1 (dB)
Each entry goes through a sigmoid to a fraction in (0, 1), which is placed
between bounds from config.json:
    f     log scale in [f_min_hz, f_max_hz];
    Q     log scale in [q_min, f / min_bandwidth_hz]. The ceiling depends on
          the resonator's own frequency: every resonator is at least
          min_bandwidth_hz wide, so it rings for at most about
          1 / (pi * min_bandwidth_hz) seconds per time constant, well inside
          the render warm-up. High resonators may be very sharp (Q 200 at
          3 kHz), low ones may not (Q 10 at 150 Hz);
    gain  linear in dB in [-gain_range_db, +gain_range_db].
Resonator 1's gain is fixed at 0 dB because the overall level does not
affect the cepstral distance (the level is set afterwards by matching RMS).
"""
import numpy as np
import jax.numpy as jnp


def n_params(k):
    """Length of u for K resonators."""
    return 3 * k - 1


def _sigmoid(u):
    return 1.0 / (1.0 + jnp.exp(-u))


def q_ceiling(f_hz, cfg):
    """Largest allowed Q at frequency f: f / min_bandwidth_hz."""
    return f_hz / cfg["min_bandwidth_hz"]


def to_physical(u, k, cfg):
    """jnp. Unconstrained u (3K-1,) -> (f_hz, q, gain_db), each of length K (gain_db[0] = 0)."""
    log_f = np.log(cfg["f_min_hz"]) + _sigmoid(u[:k]) * np.log(cfg["f_max_hz"] / cfg["f_min_hz"])
    f_hz = jnp.exp(log_f)
    log_q = np.log(cfg["q_min"]) + _sigmoid(u[k:2 * k]) * jnp.log(q_ceiling(f_hz, cfg) / cfg["q_min"])
    span = cfg["gain_range_db"]
    gain_db = jnp.concatenate([jnp.zeros(1), -span + 2.0 * span * _sigmoid(u[2 * k:])])
    return f_hz, jnp.exp(log_q), gain_db


def to_unconstrained(f_hz, q, gain_db, cfg):
    """Inverse of to_physical. Gains are taken relative to resonator 1; values
    at or beyond the bounds are pulled slightly inside."""
    def logit(fraction):
        fraction = np.clip(fraction, 1e-4, 1.0 - 1e-4)
        return np.log(fraction / (1.0 - fraction))
    f_hz, q, gain_db = (np.asarray(v, float) for v in (f_hz, q, gain_db))
    f_frac = np.log(f_hz / cfg["f_min_hz"]) / np.log(cfg["f_max_hz"] / cfg["f_min_hz"])
    q_frac = np.log(q / cfg["q_min"]) / np.log(q_ceiling(f_hz, cfg) / cfg["q_min"])
    span = cfg["gain_range_db"]
    g_frac = (gain_db[1:] - gain_db[0] + span) / (2.0 * span)
    return np.concatenate([logit(f_frac), logit(q_frac), logit(g_frac)])


def sort_by_frequency(f_hz, q, gain_db):
    """NumPy (f_hz, q, gain_db) sorted by frequency, gains shifted so the loudest is 0 dB."""
    f_hz, q, gain_db = (np.asarray(v, float) for v in (f_hz, q, gain_db))
    order = np.argsort(f_hz)
    return f_hz[order], q[order], gain_db[order] - gain_db.max()


def cents_error(f_est, f_true):
    """Absolute pitch error in cents for each (sorted) resonator."""
    return np.abs(1200.0 * np.log2(np.asarray(f_est) / np.asarray(f_true)))
