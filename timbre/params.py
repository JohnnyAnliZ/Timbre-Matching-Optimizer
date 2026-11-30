"""Bounded parameterization used by every optimizer.

The optimizers work on an unconstrained vector u of length 2K:
u[:K] for frequencies and u[K:] for Q. Each entry goes through a sigmoid to
a fraction in (0, 1), which is placed on a log scale between the bounds in
config.json. Log scale matches perception (cents, relative bandwidth).
The overall gain does not affect the cepstral distance, so it is not
optimized; it is set afterwards by matching RMS levels.
"""
import numpy as np
import jax.numpy as jnp


def _sigmoid(u):
    return 1.0 / (1.0 + jnp.exp(-u))


def to_physical(u, k, cfg):
    """jnp. Unconstrained u (2K,) -> (f_hz, q), each of length K."""
    log_f = np.log(cfg["f_min_hz"]) + _sigmoid(u[:k]) * np.log(cfg["f_max_hz"] / cfg["f_min_hz"])
    log_q = np.log(cfg["q_min"]) + _sigmoid(u[k:]) * np.log(cfg["q_max"] / cfg["q_min"])
    return jnp.exp(log_f), jnp.exp(log_q)


def to_unconstrained(f_hz, q, cfg):
    """Inverse of to_physical (values at the bounds are pulled slightly inside)."""
    def logit_of(value, low, high):
        fraction = np.log(np.asarray(value, float) / low) / np.log(high / low)
        fraction = np.clip(fraction, 1e-4, 1.0 - 1e-4)
        return np.log(fraction / (1.0 - fraction))
    return np.concatenate([logit_of(f_hz, cfg["f_min_hz"], cfg["f_max_hz"]),
                           logit_of(q, cfg["q_min"], cfg["q_max"])])


def sort_by_frequency(f_hz, q):
    """Return (f_hz, q) as NumPy arrays sorted by frequency."""
    f_hz, q = np.asarray(f_hz, float), np.asarray(q, float)
    order = np.argsort(f_hz)
    return f_hz[order], q[order]


def cents_error(f_est, f_true):
    """Absolute pitch error in cents for each (sorted) resonator."""
    return np.abs(1200.0 * np.log2(np.asarray(f_est) / np.asarray(f_true)))
