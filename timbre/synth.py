"""Source-filter synthesizer: a click train or noise through K resonators.

Each resonator is a two-pole (all-pole) section. Its poles sit at radius
r = exp(-pi * bandwidth / fs) and angle theta = 2*pi*f/fs, where the
bandwidth is f / Q. The denominator of one section is

    A_k(z) = 1 - 2 r cos(theta) z^-1 + r^2 z^-2

and the cascade is the product of all sections, i.e. the convolution of
their coefficient vectors. The filter is H(z) = gain / A(z).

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


def cascade_denominator(f_hz, q, fs, xp=np):
    """Multiply the resonator polynomials into one denominator A(z).

    Args:
        f_hz, q: sequences of length K.
    Returns:
        Array of length 2K + 1, starting with 1.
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


def render_reference(source, f_hz, q, cfg, gain=1.0, keep=None):
    """Filter the source with scipy.signal.lfilter; return the last `keep` samples.

    keep defaults to cfg["segment_len"].
    """
    if keep is None:
        keep = cfg["segment_len"]
    denominator = cascade_denominator(np.asarray(f_hz, float), np.asarray(q, float), cfg["fs"])
    output = lfilter([gain], denominator, source)
    return output[-keep:]


def render_jax(source, f_hz, q, cfg, gain=1.0):
    """Differentiable render in the frequency domain.

    Y(w) = gain * S(w) / A(w), computed with FFTs of length 2T (T = source
    length). The zero padding to 2T keeps the circular convolution from
    wrapping the filter's tail back onto the start; the remaining error is
    the impulse response beyond T samples, which is negligible within the
    configured Q bounds (checked in tests/test_synth.py).
    """
    total_len = source.shape[0]
    fft_len = 2 * total_len
    denominator = cascade_denominator(f_hz, q, cfg["fs"], xp=jnp)
    source_spectrum = jnp.fft.rfft(source, fft_len)
    filter_spectrum = jnp.fft.rfft(denominator, fft_len)
    output = jnp.fft.irfft(gain * source_spectrum / filter_spectrum, fft_len)[:total_len]
    return output[total_len - cfg["segment_len"]:]
