"""Linear prediction (autocorrelation method) and LPC roots -> resonators.

An all-pole model x[n] ~ -sum_{i=1..p} a_i x[n-i] is fitted by solving the
Toeplitz normal equations with the Levinson-Durbin recursion. With order
p = 2K, the polynomial A(z) = 1 + a_1 z^-1 + ... + a_p z^-p has up to K
complex-conjugate root pairs. A root z = r e^{j theta} becomes a resonator
with f = theta fs / (2 pi), bandwidth = -ln(r) fs / pi and Q = f / bandwidth
(the inverse of the pole placement in synth.py).
"""
import numpy as np

from .analysis import hann_window


def autocorrelation(x, max_lag):
    """r[k] = sum_n x[n] x[n+k] for k = 0..max_lag."""
    n = len(x)
    return np.array([np.dot(x[:n - k], x[k:]) for k in range(max_lag + 1)])


def levinson_durbin(r, order):
    """Solve the LPC normal equations.

    Returns:
        a: coefficients [1, a_1, ..., a_order]
        error: final prediction error power
    """
    a = np.zeros(order + 1)
    a[0] = 1.0
    error = r[0]
    for i in range(1, order + 1):
        # Reflection coefficient: the part of the lag-i correlation that the
        # current order-(i-1) predictor does not explain.
        acc = r[i] + np.dot(a[1:i], r[i - 1:0:-1])
        reflection = -acc / error
        previous = a.copy()
        for j in range(1, i):
            a[j] = previous[j] + reflection * previous[i - j]
        a[i] = reflection
        error *= 1.0 - reflection**2
    return a, error


def lpc_coefficients(segment, order):
    """LPC polynomial of a Hann-windowed segment.

    A tiny white-noise correction (r[0] *= 1 + 1e-9) keeps the recursion
    stable for very clean synthetic input.
    """
    windowed = np.asarray(segment, float) * hann_window(len(segment))
    r = autocorrelation(windowed, order)
    r[0] *= 1.0 + 1e-9
    a, _ = levinson_durbin(r, order)
    return a


def roots_to_resonators(a, fs):
    """Complex root pairs of A(z) -> (f_hz, q) arrays sorted by frequency."""
    roots = np.roots(a)
    upper = roots[np.imag(roots) > 1e-9]
    f_hz = np.angle(upper) * fs / (2.0 * np.pi)
    bandwidth_hz = -np.log(np.abs(upper)) * fs / np.pi
    q = f_hz / np.maximum(bandwidth_hz, 1e-9)
    order = np.argsort(f_hz)
    return f_hz[order], q[order]


def default_frequencies(k, cfg):
    """K log-spaced frequencies inside the bounds, used to fill missing resonators."""
    return np.geomspace(cfg["f_min_hz"] * 2, cfg["f_max_hz"] / 2, k)


def lpc_resonators(segment, k, cfg):
    """Estimate K resonators (f, Q, gain) by LPC of order 2K.

    If LPC returns fewer than K complex pairs (some roots are real), the
    missing resonators are filled with default frequencies and Q = 2.
    f is clipped to its bounds, Q to [q_min, f / min_bandwidth_hz].

    LPC fits an all-pole model, which is exact for a cascade but only an
    approximation for the parallel bank (its sum has zeros: dips between
    peaks), so this is a starting point for refinement more than an answer.

    Gains for the parallel synth: the LPC model's magnitude at each
    resonator's frequency, in dB relative to resonator 1, clipped to
    +-gain_range_db. (A parallel section has gain g_k at its own peak; this
    makes each peak about as tall as in the LPC spectrum.)
    Returns (f_hz, q, gain_db) sorted by frequency.
    """
    a = lpc_coefficients(segment, 2 * k)
    f_hz, q = roots_to_resonators(a, cfg["fs"])
    if len(f_hz) < k:
        missing = k - len(f_hz)
        f_hz = np.concatenate([f_hz, default_frequencies(missing, cfg)])
        q = np.concatenate([q, np.full(missing, 2.0)])
    f_hz = np.clip(f_hz[:k], cfg["f_min_hz"], cfg["f_max_hz"])
    q = np.clip(q[:k], cfg["q_min"], f_hz / cfg["min_bandwidth_hz"])
    order = np.argsort(f_hz)
    f_hz, q = f_hz[order], q[order]
    omega = 2.0 * np.pi * f_hz / cfg["fs"]
    response = np.abs(1.0 / np.polyval(a, np.exp(1j * omega)))  # A(z) in powers of z^-1 = polyval at z
    gain_db = 20.0 * np.log10(np.maximum(response, 1e-12))
    gain_db = np.clip(gain_db - gain_db[0], -cfg["gain_range_db"], cfg["gain_range_db"])
    return f_hz, q, gain_db
