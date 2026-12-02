"""Tests for timbre.fit (target preparation and the fitting methods)."""
import numpy as np
import pytest

from timbre import fit, synth


def test_prepare_target_uses_the_given_excitation(cfg):
    """Source type and rate come from the caller, unchanged."""
    segment = synth.render_reference(synth.make_source(cfg, 260.0), [900.0], [8.0], cfg)
    clicks = fit.prepare_target(segment, cfg, "clicks", 125.0)
    assert clicks.source_type == "clicks" and clicks.rate_hz == 125.0
    noise = fit.prepare_target(segment, cfg, "noise")
    assert noise.source_type == "noise" and noise.rate_hz == 0.0
    with pytest.raises(ValueError):
        fit.prepare_target(segment, cfg, "clicks")
    with pytest.raises(ValueError):
        fit.prepare_target(segment, cfg, "pulses", 100.0)


def test_refine_improves_on_lpc(cfg):
    """Refinement always lowers the distance; with one resonator it finds the body."""
    source = synth.make_source(cfg, 230.0, phase_samples=4.2)
    segment = synth.render_reference(source, [650.0, 1900.0, 4200.0], [8.0, 15.0, 6.0], cfg)
    target = fit.prepare_target(segment, cfg, "clicks", 230.0)
    assert fit.fit_lpc_refine(target, 3, cfg).distance < fit.fit_lpc(target, 3, cfg).distance
    single = synth.render_reference(source, [1300.0], [9.0], cfg)
    refined = fit.fit_lpc_refine(fit.prepare_target(single, cfg, "clicks", 230.0), 1, cfg)
    assert abs(1200 * np.log2(refined.f_hz[0] / 1300.0)) < 25


def test_random_starts_find_parallel_body(cfg):
    """Adam from random starts recovers a three-resonator parallel body."""
    source = synth.make_source(cfg, 230.0, phase_samples=4.2)
    segment = synth.render_reference(source, [650.0, 1900.0, 4200.0], [8.0, 15.0, 6.0], cfg)
    result = fit.fit_adam_random(fit.prepare_target(segment, cfg, "clicks", 230.0), 3, cfg)
    assert np.all(np.abs(1200 * np.log2(result.f_hz / [650.0, 1900.0, 4200.0])) < 25)
