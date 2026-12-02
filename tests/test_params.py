"""Tests for timbre.params (bounded parameterization with a bandwidth floor)."""
import numpy as np
import jax.numpy as jnp

from timbre.params import n_params, to_physical, to_unconstrained


def test_round_trip(cfg):
    f, q, g = [300.0, 1500.0, 4000.0], [3.0, 40.0, 150.0], [0.0, -10.0, 12.0]
    back = to_physical(jnp.asarray(to_unconstrained(f, q, g, cfg)), 3, cfg)
    assert np.allclose(back[0], f) and np.allclose(back[1], q, rtol=1e-6) and np.allclose(back[2], g)


def test_q_respects_bandwidth_floor(cfg):
    """Even extreme u keeps every resonator at least min_bandwidth_hz wide."""
    for u in np.random.default_rng(0).uniform(-30, 30, (200, n_params(4))):
        f, q, g = (np.asarray(v) for v in to_physical(jnp.asarray(u), 4, cfg))
        assert np.all(f / q >= cfg["min_bandwidth_hz"] * (1 - 1e-9))
        assert np.all(np.abs(g) <= cfg["gain_range_db"] + 1e-9) and g[0] == 0.0
