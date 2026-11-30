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


def test_refine_improves_on_lpc(cfg):
    source = synth.make_source(cfg, 230.0, phase_samples=4.2)
    segment = synth.render_reference(source, [650.0, 1900.0, 4200.0], [8.0, 15.0, 6.0], cfg)
    target = fit.prepare_target(segment, cfg, 3)
    lpc_result = fit.fit_lpc(target, 3, cfg)
    refined = fit.fit_lpc_refine(target, 3, cfg)
    assert refined.distance < lpc_result.distance
    assert np.all(np.abs(1200 * np.log2(refined.f_hz / [650.0, 1900.0, 4200.0])) < 25)
