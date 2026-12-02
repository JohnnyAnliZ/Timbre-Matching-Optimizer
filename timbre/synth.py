"""Source-filter synthesizer: a click train or noise through K PARALLEL resonators.

Each resonator is a two-pole section. Its poles sit at radius
r = exp(-pi * bandwidth / fs) and angle theta = 2*pi*f/fs, where the
bandwidth is f / Q. The denominator of one section is

    A_k(z) = 1 - 2 r cos(theta) z^-1 + r^2 z^-2.

The resonators run side by side on the same source and their outputs are
added, each with its own gain:

    H(z) = sum_k g_k n_k / A_k(z)

n_k normalizes section k to gain 1 at its own center frequency, so g_k is
that resonator's peak gain (gain_db = 20 log10 g_k). Since
A_k(e^{j theta}) = (1 - r)(1 - r e^{-2j theta}),
n_k = (1 - r) sqrt(1 - 2 r cos(2 theta) + r^2).

Compared with a cascade (product of sections), a parallel bank lets each
peak's level be set independently, and the sum creates anti-resonances
(dips) between peaks, as many natural sound bodies have.

Two renderers are provided:
    render_reference -- NumPy + scipy.signal.lfilter (time domain). This is
                        the ground truth, and the JavaScript code mirrors it.
    render_jax       -- JAX, frequency domain, differentiable and fast.

Both filter a source of length warmup_len + segment_len and return only the
last segment_len samples, so the resonators have reached steady state.
"""
import numpy as np
import jax.numpy as jnp
from scipy.signal import lfilter


def resonator_denominator(f_hz, q, fs, xp=np):
    """Return [1, -2 r cos(theta), r^2] for one resonator.

    Args:
        f_hz: center frequency in Hz.
        q: quality factor (center frequency / bandwidth).
        fs: sample rate in Hz.
        xp: array module (numpy or jax.numpy).
    """
    bandwidth_hz = f_hz / q
    radius = xp.exp(-np.pi * bandwidth_hz / fs)
    theta = 2.0 * np.pi * f_hz / fs
    return xp.stack([xp.ones_like(radius), -2.0 * radius * xp.cos(theta), radius**2])


def peak_normalization(f_hz, q, fs, xp=np):
    """n = (1 - r) sqrt(1 - 2 r cos(2 theta) + r^2): makes |n / A(e^{j theta})| = 1."""
    radius = xp.exp(-np.pi * (f_hz / q) / fs)
    theta = 2.0 * np.pi * f_hz / fs
    return (1.0 - radius) * xp.sqrt(1.0 - 2.0 * radius * xp.cos(2.0 * theta) + radius**2)


def section_gains(f_hz, q, gain_db, fs, xp=np):
    """Numerator of each section: g_k * n_k (linear)."""
    if gain_db is None:
        gain_db = xp.zeros_like(xp.asarray(f_hz, dtype=float))
    return 10.0 ** (xp.asarray(gain_db) / 20.0) * peak_normalization(xp.asarray(f_hz), xp.asarray(q), fs, xp)


def cascade_denominator(f_hz, q, fs, xp=np):
    """Product of the resonator polynomials: the polynomial with all the poles.

    Used by LPC (whose all-pole model has exactly these poles) and its tests.
    """
    denominator = xp.ones(1)
    for k in range(len(f_hz)):
        section = resonator_denominator(f_hz[k], q[k], fs, xp)
        denominator = xp.convolve(denominator, section)
    return denominator


def click_train(n_samples, rate_hz, fs, phase_samples=0.0):
    """Band-limited click train: clicks every fs / rate_hz samples.

    Built as a sum of equal-amplitude cosine harmonics of rate_hz up to the
    Nyquist frequency, scaled so each click peaks at 1. This is a sampled
    ideal click train: its spectrum is flat at the harmonics like an
    impulse train, but it is exactly periodic for any (non-integer) period.
    Rounding click positions to whole samples would add jitter whose
    pattern repeats only every few periods, which fools the rate estimate.
    phase_samples shifts the first click.
    """
    n_harmonics = int(np.floor((fs / 2.0) / rate_hz))
    time = np.arange(n_samples) - phase_samples
    source = np.zeros(n_samples)
    for h in range(1, n_harmonics + 1):
        source += np.cos(2.0 * np.pi * h * rate_hz * time / fs)
    return source / n_harmonics


def white_noise(n_samples, seed):
    """Gaussian white noise with unit variance from a seeded generator."""
    return np.random.default_rng(seed).standard_normal(n_samples)


def make_source(cfg, rate_hz, source_type="clicks", phase_samples=0.0, seed=0, n_samples=None):
    """Build the excitation for one render (warm-up plus segment by default)."""
    if n_samples is None:
        n_samples = cfg["warmup_len"] + cfg["segment_len"]
    if source_type == "noise":
        return white_noise(n_samples, seed)
    return click_train(n_samples, rate_hz, cfg["fs"], phase_samples)


def render_reference(source, f_hz, q, cfg, gain_db=None, keep=None):
    """Sum of each section's scipy.signal.lfilter output; return the last `keep` samples.

    gain_db: per-resonator peak gains in dB (default 0 dB each).
    keep defaults to cfg["segment_len"].
    """
    if keep is None:
        keep = cfg["segment_len"]
    f_hz, q = np.asarray(f_hz, float), np.asarray(q, float)
    numerators = section_gains(f_hz, q, gain_db, cfg["fs"])
    output = np.zeros(len(source))
    for k in range(len(f_hz)):
        output += lfilter([numerators[k]], resonator_denominator(f_hz[k], q[k], cfg["fs"]), source)
    return output[-keep:]


def render_jax(source, f_hz, q, cfg, gain_db=None):
    """Differentiable render in the frequency domain.

    Y(w) = S(w) * sum_k g_k n_k / A_k(w), computed with FFTs of length 2T
    (T = source length). The zero padding to 2T keeps the circular
    convolution from wrapping the filters' tails back onto the start; the
    remaining error is the impulse response beyond T samples, which is
    negligible with the bandwidth floor (checked in tests/test_synth.py).
    """
    total_len = source.shape[0]
    fft_len = 2 * total_len
    numerators = section_gains(f_hz, q, gain_db, cfg["fs"], xp=jnp)
    response = 0.0
    for k in range(len(f_hz)):
        denominator = resonator_denominator(f_hz[k], q[k], cfg["fs"], xp=jnp)
        response = response + numerators[k] / jnp.fft.rfft(denominator, fft_len)
    output = jnp.fft.irfft(jnp.fft.rfft(source, fft_len) * response, fft_len)[:total_len]
    return output[total_len - cfg["segment_len"]:]
