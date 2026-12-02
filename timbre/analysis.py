"""Timbre analysis: mel cepstrum, cepstral distance and click-rate estimate.

Pipeline for one segment (the same in JavaScript, docs/js/dsp.js):
    1. Multiply by a symmetric Hann window, zero-pad to n_fft, take |FFT|^2.
    2. Mel filterbank: triangles on the HTK mel scale, each normalized to sum
       to 1, so a band's energy is the average power under its triangle.
    3. Natural log with a floor relative to the loudest band
       (log_floor_rel * max). A relative floor keeps the result gain-invariant.
    4. Orthonormal DCT-II. c0 is the mean log level (loudness), c1..L describe
       the shape of the spectral envelope.
    5. Lifter c1..L with w_n = 1 + (lifter/2) sin(pi n / lifter), which evens
       out the naturally decaying magnitudes of the higher coefficients.

Cepstral distance = Euclidean distance of the liftered c1..L. A pure gain
change only shifts c0, which is dropped, so the distance ignores loudness.
The harmonic spacing (pitch) shows up mainly in quefrencies above the ones
kept, so the distance mostly ignores pitch too.

Functions marked "jnp" accept NumPy or JAX arrays and are differentiable.
"""
from functools import lru_cache

import numpy as np
import jax.numpy as jnp


def hann_window(n):
    """Symmetric Hann window of length n."""
    i = np.arange(n)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * i / (n - 1))


def hz_to_mel(f_hz):
    """HTK mel scale."""
    return 2595.0 * np.log10(1.0 + np.asarray(f_hz) / 700.0)


def mel_to_hz(mel):
    """Inverse of hz_to_mel."""
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _band_edges_hz(cfg):
    """n_mels + 2 equally spaced mel points (band edges and centers) in Hz."""
    mels = np.linspace(hz_to_mel(cfg["mel_fmin_hz"]), hz_to_mel(cfg["mel_fmax_hz"]), cfg["n_mels"] + 2)
    return mel_to_hz(mels)


@lru_cache(maxsize=4)
def _mel_filterbank_cached(fs, n_fft, n_mels, fmin, fmax):
    edges_hz = _band_edges_hz({"mel_fmin_hz": fmin, "mel_fmax_hz": fmax, "n_mels": n_mels})
    bin_hz = np.arange(n_fft // 2 + 1) * fs / n_fft
    bank = np.zeros((n_mels, bin_hz.size))
    for m in range(n_mels):
        lower, center, upper = edges_hz[m], edges_hz[m + 1], edges_hz[m + 2]
        rising = (bin_hz - lower) / (center - lower)
        falling = (upper - bin_hz) / (upper - center)
        bank[m] = np.maximum(0.0, np.minimum(rising, falling))
        bank[m] /= bank[m].sum()
    return bank


def mel_filterbank(cfg):
    """(n_mels, n_fft/2 + 1) triangle filters, each row summing to 1."""
    return _mel_filterbank_cached(cfg["fs"], cfg["n_fft"], cfg["n_mels"],
                                  cfg["mel_fmin_hz"], cfg["mel_fmax_hz"])


def dct_matrix(n_out, n_in, positions=None):
    """Orthonormal DCT-II basis, shape (n_out, len(positions)).

    positions are (possibly fractional) band indices; by default 0..n_in-1.
    Evaluating at fractional positions gives a smooth envelope curve.
    """
    if positions is None:
        positions = np.arange(n_in)
    n = np.arange(n_out)[:, None]
    basis = np.sqrt(2.0 / n_in) * np.cos(np.pi * n * (np.asarray(positions)[None, :] + 0.5) / n_in)
    basis[0] = np.sqrt(1.0 / n_in)
    return basis


def lifter_weights(cfg):
    """Sinusoidal lifter for c1..L."""
    n = np.arange(1, cfg["n_ceps"] + 1)
    return 1.0 + 0.5 * cfg["lifter"] * np.sin(np.pi * n / cfg["lifter"])


def power_spectrum(segment, cfg):
    """jnp. Hann-windowed, zero-padded power spectrum (n_fft/2 + 1 bins)."""
    windowed = segment * hann_window(segment.shape[0])
    spectrum = jnp.fft.rfft(windowed, cfg["n_fft"])
    return jnp.real(spectrum) ** 2 + jnp.imag(spectrum) ** 2


def log_with_floor(values, cfg):
    """jnp. log(values + floor), floor = log_floor_rel * max(values)."""
    return jnp.log(values + cfg["log_floor_rel"] * jnp.max(values))


def mel_cepstrum(segment, cfg):
    """jnp. Unliftered mel cepstrum c0..cL of a segment."""
    log_mel = log_with_floor(mel_filterbank(cfg) @ power_spectrum(segment, cfg), cfg)
    return dct_matrix(cfg["n_ceps"] + 1, cfg["n_mels"]) @ log_mel


def timbre_features(segment, cfg):
    """jnp. Liftered c1..cL: the vector compared by cepstral_distance."""
    return mel_cepstrum(segment, cfg)[1:] * lifter_weights(cfg)


def cepstral_distance(features_a, features_b):
    """jnp. Euclidean distance between two timbre feature vectors.

    The tiny constant keeps the gradient finite when the distance is zero.
    """
    return jnp.sqrt(jnp.sum((features_a - features_b) ** 2) + 1e-12)


def log_envelope_db(cepstrum, cfg, n_points=None):
    """Smooth spectral envelope (dB) from c0..cL, for plotting.

    The inverse DCT is evaluated at n_points fractional band positions and
    the positions are mapped to Hz through the band centers, so the curve is
    smooth. Returns (frequencies_hz, envelope_db).
    """
    if n_points is None:
        n_points = cfg["envelope_points"]
    positions = np.linspace(0, cfg["n_mels"] - 1, n_points)
    basis = dct_matrix(cfg["n_ceps"] + 1, cfg["n_mels"], positions)
    log_energy = np.asarray(cepstrum) @ basis
    center_mels = hz_to_mel(_band_edges_hz(cfg)[1:-1])
    frequencies_hz = mel_to_hz(np.interp(positions, np.arange(cfg["n_mels"]), center_mels))
    return frequencies_hz, 10.0 * log_energy / np.log(10.0)


def log_spectrum_db(segment, cfg, frequencies_hz):
    """Power spectrum in dB (floor rate_log_floor_rel), sampled at the given frequencies (for plotting).

    Each point takes the maximum bin between neighbouring frequencies so that
    harmonic peaks survive the downsampling.
    """
    power = np.asarray(power_spectrum(np.asarray(segment, float), cfg))
    db = 10.0 * np.log10(power + cfg["rate_log_floor_rel"] * power.max())
    bin_hz = cfg["fs"] / cfg["n_fft"]
    mids = 0.5 * (frequencies_hz[1:] + frequencies_hz[:-1])
    edges = np.concatenate([[frequencies_hz[0]], mids, [frequencies_hz[-1]]])
    out = np.empty(len(frequencies_hz))
    for i in range(len(frequencies_hz)):
        lo = int(np.floor(edges[i] / bin_hz))
        hi = max(lo + 1, int(np.ceil(edges[i + 1] / bin_hz)))
        out[i] = db[lo:hi].max()
    return out


def real_cepstrum(segment, cfg):
    """Real cepstrum: inverse FFT of the log power spectrum (n_fft values).

    Index q is the quefrency in samples; a click train with period P samples
    gives a peak at q = P. Uses the low floor rate_log_floor_rel.
    """
    power = np.asarray(power_spectrum(np.asarray(segment, float), cfg))
    return np.fft.irfft(np.log(power + cfg["rate_log_floor_rel"] * power.max()), cfg["n_fft"])


def estimate_rate(segment, cfg):
    """Click rate from the real-cepstrum peak.

    The log power spectrum of a click train through resonators is a smooth
    envelope plus a ripple with period rate_hz (the harmonics). The real
    cepstrum (inverse FFT of the log spectrum) turns that ripple into a peak
    at quefrency fs / rate_hz samples. We search between fs/rate_max and
    fs/rate_min and refine with a parabola through the peak and its
    neighbours. The log uses the low floor rate_log_floor_rel (not the
    timbre floor) so harmonic ripple in quiet regions still counts. The
    "voiced" flag means the peak clears voicing_threshold; below it,
    fit.choose_excitation makes the decision (with envelope_rate).

    The cepstrum also has peaks at multiples of the period, and one of
    them can be the tallest (for example with a low, narrow body). To
    avoid these octave errors we look at peak/d for d = 2..6 and take the
    shortest quefrency whose cepstrum reaches subharmonic_ratio times the
    tallest peak.

    Returns:
        (rate_hz, peak_value, voiced)
    """
    cepstrum = real_cepstrum(segment, cfg)
    q_lo = int(np.ceil(cfg["fs"] / cfg["rate_max_hz"]))
    q_hi = int(np.floor(cfg["fs"] / cfg["rate_min_hz"]))
    tallest = q_lo + int(np.argmax(cepstrum[q_lo:q_hi + 1]))
    peak = tallest
    for divisor in range(2, 7):
        guess = int(round(tallest / divisor))
        if guess - 1 < q_lo:
            break
        candidate = guess - 1 + int(np.argmax(cepstrum[guess - 1:guess + 2]))
        if cepstrum[candidate] >= cfg["subharmonic_ratio"] * cepstrum[tallest]:
            peak = candidate
    left, mid, right = cepstrum[peak - 1], cepstrum[peak], cepstrum[peak + 1]
    curvature = left - 2.0 * mid + right
    offset = 0.5 * (left - right) / curvature if curvature < 0 else 0.0
    offset = min(0.5, max(-0.5, offset))  # the vertex must lie between the neighbours
    rate_hz = cfg["fs"] / (peak + offset)
    return float(rate_hz), float(mid), bool(mid >= cfg["voicing_threshold"])


def amplitude_envelope(segment, cfg):
    """Magnitude of the analytic signal (Hilbert envelope), mean removed.

    The analytic signal keeps only positive frequencies: FFT (zero-padded to
    n_fft), double bins 1..n/2-1, zero the negative half, inverse FFT. Its
    magnitude is the smooth loudness outline; a tone switched on and off
    becomes one bump per pulse, independent of the tone's frequency.
    """
    segment = np.asarray(segment, float)
    n = cfg["n_fft"]
    spectrum = np.fft.fft(segment, n)
    weights = np.zeros(n)
    weights[0] = 1.0
    weights[1:n // 2] = 2.0
    weights[n // 2] = 1.0
    envelope = np.abs(np.fft.ifft(spectrum * weights))[:len(segment)]
    return envelope - envelope.mean()


def envelope_rate(segment, cfg):
    """Click/pulse rate from the periodicity of the amplitude envelope.

    Complements estimate_rate: a narrow tone pulsed at a rate R (a cricket,
    or a click train through a very sharp resonator) has sidebands only
    near the tone, so its cepstral peak is weak, but its envelope repeats
    every 1/R seconds. We compute the normalized autocorrelation of the
    envelope,
        rho(lag) = sum e[n] e[n+lag] / sqrt(sum e[n]^2 * sum e[n+lag]^2)
    (sums over the overlap), for lags up to fs/rate_min.

    A smooth envelope always correlates highly with itself at short lags, so
    the search starts after rho's first local minimum (and at fs/rate_max at
    the earliest) and considers only local maxima. A periodic envelope
    correlates almost perfectly at EVERY multiple of its period, so we take
    the first (shortest-lag) local maximum that reaches subharmonic_ratio
    times the tallest one, then refine it with a parabola.

    Returns:
        (rate_hz, confidence) where confidence = rho at the peak (<= 1), or
        (nan, 0.0) when no peak exists in range.
    """
    envelope = amplitude_envelope(segment, cfg)
    n = len(envelope)
    lag_lo = int(np.ceil(cfg["fs"] / cfg["rate_max_hz"]))
    lag_hi = min(int(np.floor(cfg["fs"] / cfg["rate_min_hz"])), n // 2)
    rho = np.zeros(lag_hi + 2)
    rho[0] = 1.0
    for lag in range(1, lag_hi + 2):
        a, b = envelope[:n - lag], envelope[lag:]
        rho[lag] = np.dot(a, b) / max(np.sqrt(np.dot(a, a) * np.dot(b, b)), 1e-30)
    first_dip = 1
    while first_dip < lag_hi and not (rho[first_dip] <= rho[first_dip - 1] and rho[first_dip] < rho[first_dip + 1]):
        first_dip += 1
    peaks = [lag for lag in range(max(lag_lo, first_dip + 1), lag_hi + 1)
             if rho[lag] > rho[lag - 1] and rho[lag] >= rho[lag + 1]]
    tallest = max((rho[lag] for lag in peaks), default=0.0)
    if tallest <= 0.0:  # no positive correlation peak: no rhythm in range
        return float("nan"), 0.0
    peak = next(lag for lag in peaks if rho[lag] >= cfg["subharmonic_ratio"] * tallest)
    left, mid, right = rho[peak - 1], rho[peak], rho[peak + 1]
    curvature = left - 2.0 * mid + right
    offset = 0.5 * (left - right) / curvature if curvature < 0 else 0.0
    offset = min(0.5, max(-0.5, offset))
    return float(cfg["fs"] / (peak + offset)), float(mid)
