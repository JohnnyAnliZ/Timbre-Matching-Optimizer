"""Tests for timbre.analysis."""
import numpy as np

from timbre import analysis, synth


def _body(cfg, rate_hz=200.0, phase=0.0):
    source = synth.make_source(cfg, rate_hz, phase_samples=phase)
    return synth.render_reference(source, [800.0, 2600.0], [10.0, 13.0], cfg)


def test_filterbank_rows_sum_to_one(cfg):
    bank = analysis.mel_filterbank(cfg)
    assert np.allclose(bank.sum(axis=1), 1.0)


def test_distance_zero_for_identical(cfg):
    x = _body(cfg)
    a = analysis.timbre_features(x, cfg)
    assert float(analysis.cepstral_distance(a, a)) < 1e-5


def test_distance_ignores_gain(cfg):
    x = _body(cfg)
    a = analysis.timbre_features(x, cfg)
    b = analysis.timbre_features(37.0 * x, cfg)
    assert float(analysis.cepstral_distance(a, b)) < 1e-5


def test_distance_sees_resonator_change(cfg):
    x = _body(cfg)
    source = synth.make_source(cfg, 200.0)
    y = synth.render_reference(source, [1000.0, 2600.0], [10.0, 13.0], cfg)
    d = float(analysis.cepstral_distance(analysis.timbre_features(x, cfg), analysis.timbre_features(y, cfg)))
    assert d > 1.0


def test_rate_estimate_within_two_percent(cfg):
    for rate in [110.0, 200.0, 333.0]:
        estimate, peak, voiced = analysis.estimate_rate(_body(cfg, rate, phase=5.0), cfg)
        assert voiced
        assert abs(estimate - rate) / rate < 0.02


def test_noise_is_unvoiced(cfg):
    source = synth.make_source(cfg, 0.0, source_type="noise", seed=1)
    x = synth.render_reference(source, [800.0, 2600.0], [10.0, 13.0], cfg)
    _, _, voiced = analysis.estimate_rate(x, cfg)
    assert not voiced
