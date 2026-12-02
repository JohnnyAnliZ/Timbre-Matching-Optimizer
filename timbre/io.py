"""Audio loading, steady-segment selection and file export."""
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import resample_poly

from .analysis import estimate_rate


def load_audio(path, fs):
    """Read an audio file, mix to mono and resample to fs (polyphase filter)."""
    audio, file_rate = soundfile.read(str(path), always_2d=True)
    mono = audio.mean(axis=1)
    if file_rate != fs:
        divisor = gcd(int(file_rate), int(fs))
        mono = resample_poly(mono, fs // divisor, int(file_rate) // divisor)
    return mono


def spectral_flux(segment):
    """Change between the spectra of the two halves of a segment.

    Each half's magnitude spectrum is normalized to sum to 1, so the flux
    measures a change of shape, not of level (0 = identical, 2 = disjoint).
    """
    half = len(segment) // 2
    window = np.hanning(half)
    first = np.abs(np.fft.rfft(segment[:half] * window))
    second = np.abs(np.fft.rfft(segment[half:2 * half] * window))
    first /= first.sum() + 1e-12
    second /= second.sum() + 1e-12
    return float(np.abs(first - second).sum())


def pick_steady_segment(audio, cfg):
    """Start index of a loud, steady segment of length segment_len.

    Windows hop by a quarter segment. Only windows with at least the median
    energy are considered; among those, the one with the lowest spectral
    flux wins.
    """
    length = cfg["segment_len"]
    hop = length // 4
    starts = np.arange(0, len(audio) - length + 1, hop)
    energies = np.array([np.mean(audio[s:s + length] ** 2) for s in starts])
    loud = starts[energies >= np.median(energies)]
    fluxes = [spectral_flux(audio[s:s + length]) for s in loud]
    return int(loud[int(np.argmin(fluxes))])


def clip_steadiness(audio, cfg):
    """How steady a whole clip is, for choosing example clips (lower score = steadier).

    The clip is cut into segment_len windows with a quarter-segment hop.
    A window is "loud" if its energy is at least 0.25 x the loudest window's.
        coverage    -- fraction of windows that are loud (a continuous sound
                       scores near 1; a single call in silence scores low)
        flux        -- median spectral flux of the loud windows (shape change
                       within a window; 0 = steady spectrum)
        rate_spread -- interquartile range, in cents, of the estimated click
                       rate over the loud windows that are voiced; 0 when fewer
                       than 3 are voiced (pitch glides and several animals
                       calling at different rates make this large)
    score = flux + rate_spread / 1200 + max(0, 0.5 - coverage)

    Returns a dict with the score and its three parts.
    """
    length = cfg["segment_len"]
    starts = np.arange(0, len(audio) - length + 1, length // 4)
    windows = [audio[s:s + length] for s in starts]
    energies = np.array([np.mean(w**2) for w in windows])
    loud = [w for w, e in zip(windows, energies) if e >= 0.25 * energies.max()]
    coverage = len(loud) / len(windows)
    flux = float(np.median([spectral_flux(w) for w in loud]))
    rates = [rate for rate, _, voiced in (estimate_rate(w, cfg) for w in loud) if voiced]
    rate_spread = 0.0
    if len(rates) >= 3:
        cents = 1200.0 * np.log2(np.asarray(rates))
        rate_spread = float(np.percentile(cents, 75) - np.percentile(cents, 25))
    score = flux + rate_spread / 1200.0 + max(0.0, 0.5 - coverage)
    return {"score": score, "coverage": coverage, "flux": flux, "rate_spread_cents": rate_spread}


def write_wav(path, audio, fs, peak=0.9):
    """Write 16-bit PCM WAV.

    With peak set, the audio is scaled so its largest sample is `peak`.
    With peak=None it is written as is (clipped to [-1, 1]).
    """
    audio = np.asarray(audio, float)
    if peak is not None:
        audio = peak * audio / max(np.max(np.abs(audio)), 1e-12)
    audio = np.clip(audio, -1.0, 1.0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), audio, fs, subtype="PCM_16")


def rounded(value, digits=4):
    """Recursively round floats (and convert NumPy types) so JSON stays small."""
    if isinstance(value, dict):
        return {key: rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [rounded(item, digits) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(f"{float(value):.{digits}g}")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, data, digits=4):
    """Write data as compact JSON with floats rounded to `digits` significant digits."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(rounded(data, digits), handle, separators=(",", ":"))
