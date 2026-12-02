"""Tests for timbre.lpc."""
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter

from timbre import lpc, synth


def test_levinson_matches_toeplitz_solve():
    x = np.random.default_rng(2).standard_normal(400)
    r = lpc.autocorrelation(x, 6)
    a, _ = lpc.levinson_durbin(r, 6)
    direct = solve_toeplitz(r[:6], -r[1:7])
    assert np.allclose(a[1:], direct)


def test_lpc_recovers_two_resonators(cfg):
    """800 / 2600 Hz recovered within 1 % at a 200 Hz click rate.

    LPC fits an all-pole model, so this checks it on an all-pole signal: the
    click train through the two resonators in cascade. (The synth's parallel
    bank adds zeros, where LPC is only a starting point; see lpc_resonators.)
    """
    source = synth.make_source(cfg, 200.0, phase_samples=7.0)
    all_pole = lfilter([1.0], synth.cascade_denominator([800.0, 2600.0], [10.0, 13.0], cfg["fs"]), source)
    x = all_pole[-cfg["segment_len"]:]
    f_hz, q, _ = lpc.lpc_resonators(x, 2, cfg)
    assert np.all(np.abs(f_hz - [800.0, 2600.0]) / [800.0, 2600.0] < 0.01)


def test_roots_invert_pole_placement(cfg):
    """roots_to_resonators undoes synth.cascade_denominator exactly."""
    a = synth.cascade_denominator([700.0, 3100.0], [6.0, 25.0], cfg["fs"])
    f_hz, q = lpc.roots_to_resonators(a, cfg["fs"])
    assert np.allclose(f_hz, [700.0, 3100.0])
    assert np.allclose(q, [6.0, 25.0])
