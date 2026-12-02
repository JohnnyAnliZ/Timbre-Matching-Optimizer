"""Tests for timbre.fit (source choice and the refinement step)."""
import numpy as np

from timbre import fit, synth


def test_low_body_clicks_detected(cfg):
    """A low body hides the harmonics above it, but clicks are still chosen."""
    source = synth.make_source(cfg, 260.0, phase_samples=2.0)
    segment = synth.render_reference(source, [221.0, 366.0], [11.2, 10.7], cfg)
    assert fit.prepare_target(segment, cfg, 2).source_type == "clicks"


def test_noise_detected(cfg):
    source = synth.make_source(cfg, 0.0, "noise", seed=7)
    segment = synth.render_reference(source, [900.0, 3000.0], [8.0, 12.0], cfg)
    assert fit.prepare_target(segment, cfg, 2).source_type == "noise"


def test_pulsed_tone_gets_envelope_rate(cfg):
    """The cepstrum misreads a pulsed tone; prepare_target still picks the 65 Hz pulse rate."""
    t = np.arange(cfg["segment_len"]) / cfg["fs"]
    x = np.maximum(0.0, np.sin(2 * np.pi * 65.0 * t)) ** 4 * np.sin(2 * np.pi * 3100.0 * t)
    target = fit.prepare_target(x, cfg, 2)
    assert target.source_type == "clicks" and abs(target.rate_hz / 65.0 - 1) < 0.02


def test_refine_improves_on_lpc(cfg):
    """Refinement always lowers the distance; with one resonator it finds the body."""
    source = synth.make_source(cfg, 230.0, phase_samples=4.2)
    segment = synth.render_reference(source, [650.0, 1900.0, 4200.0], [8.0, 15.0, 6.0], cfg)
    target = fit.prepare_target(segment, cfg, 3)
    assert fit.fit_lpc_refine(target, 3, cfg).distance < fit.fit_lpc(target, 3, cfg).distance
    single = synth.render_reference(source, [1300.0], [9.0], cfg)
    refined = fit.fit_lpc_refine(fit.prepare_target(single, cfg, 1), 1, cfg)
    assert abs(1200 * np.log2(refined.f_hz[0] / 1300.0)) < 25


def test_random_starts_find_parallel_body(cfg):
    """Adam from random starts recovers a three-resonator parallel body."""
    source = synth.make_source(cfg, 230.0, phase_samples=4.2)
    segment = synth.render_reference(source, [650.0, 1900.0, 4200.0], [8.0, 15.0, 6.0], cfg)
    result = fit.fit_adam_random(fit.prepare_target(segment, cfg, 3), 3, cfg)
    assert np.all(np.abs(1200 * np.log2(result.f_hz / [650.0, 1900.0, 4200.0])) < 25)
