"""Tests for timbre.io.clip_steadiness."""
import numpy as np

from timbre import synth
from timbre.io import clip_steadiness


def test_steady_clicks_score_better_than_glide(cfg):
    """A constant click train is steadier than one whose rate glides 150 -> 400 Hz."""
    steady = synth.render_reference(synth.make_source(cfg, 200.0, n_samples=24000), [900.0], [8.0], cfg, keep=20000)
    glide = np.concatenate([
        synth.render_reference(synth.make_source(cfg, rate, n_samples=6000), [900.0], [8.0], cfg, keep=2000)
        for rate in np.geomspace(150.0, 400.0, 10)])
    a, b = clip_steadiness(steady, cfg), clip_steadiness(glide, cfg)
    assert a["score"] < b["score"]
    assert b["rate_spread_cents"] > 100


def test_constant_sound_has_full_coverage(cfg):
    clip = synth.render_reference(synth.make_source(cfg, 250.0, n_samples=20000), [700.0], [5.0], cfg, keep=16000)
    assert clip_steadiness(clip, cfg)["coverage"] == 1.0
