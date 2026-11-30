"""Tests for timbre.synth."""
import numpy as np
import jax.numpy as jnp
from scipy.signal import lfilter

from timbre import synth


def test_jax_render_matches_lfilter(cfg):
    """The frequency-domain JAX render equals scipy.signal.lfilter."""
    f_hz, q = [800.0, 2600.0], [10.0, 13.0]
    source = synth.make_source(cfg, rate_hz=200.0, phase_samples=3.3)
    reference = synth.render_reference(source, f_hz, q, cfg)
    fast = np.asarray(synth.render_jax(jnp.asarray(source), jnp.asarray(f_hz), jnp.asarray(q), cfg))
    assert np.max(np.abs(fast - reference)) < 1e-6 * np.max(np.abs(reference))


def test_jax_render_worst_case_q(cfg):
    """Lowest frequency at the highest Q has the longest tail; still matches."""
    f_hz, q = [cfg["f_min_hz"]], [cfg["q_max"]]
    source = synth.make_source(cfg, rate_hz=120.0)
    reference = synth.render_reference(source, f_hz, q, cfg)
    fast = np.asarray(synth.render_jax(jnp.asarray(source), jnp.asarray(f_hz), jnp.asarray(q), cfg))
    assert np.max(np.abs(fast - reference)) < 1e-3 * np.max(np.abs(reference))


def test_cascade_is_product_of_sections(cfg):
    """The cascade denominator equals filtering by each section in turn."""
    x = np.random.default_rng(0).standard_normal(500)
    f_hz, q = [500.0, 1500.0, 4000.0], [5.0, 8.0, 20.0]
    sequential = x
    for f, qk in zip(f_hz, q):
        sequential = lfilter([1.0], synth.resonator_denominator(f, qk, cfg["fs"]), sequential)
    combined = lfilter([1.0], synth.cascade_denominator(f_hz, q, cfg["fs"]), x)
    assert np.allclose(sequential, combined)


def test_click_train_peaks_at_period(cfg):
    """Clicks peak at 1, fs / rate samples apart, starting at the phase."""
    clicks = synth.click_train(1600, 200.0, cfg["fs"], phase_samples=10.0)
    peaks = np.flatnonzero(clicks > 0.99)
    assert np.allclose(peaks, 10 + 80 * np.arange(len(peaks)))
    assert np.isclose(clicks.max(), 1.0)
