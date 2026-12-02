"""Tests for timbre.io.clip_steadiness."""
import numpy as np

from timbre import synth
from timbre.io import clip_steadiness


def test_steady_clicks_score_better_than_changing_body(cfg):
    """A constant sound is steadier than one whose resonator glides 600 -> 2400 Hz."""
    steady = synth.render_reference(synth.make_source(cfg, 200.0, n_samples=24000), [900.0], [8.0], cfg, keep=20000)
    glide = np.concatenate([
        synth.render_reference(synth.make_source(cfg, 200.0, n_samples=6000), [f], [8.0], cfg, keep=2000)
        for f in np.geomspace(600.0, 2400.0, 10)])
    a, b = clip_steadiness(steady, cfg), clip_steadiness(glide, cfg)
    assert a["score"] < b["score"]


def test_constant_sound_has_full_coverage(cfg):
    clip = synth.render_reference(synth.make_source(cfg, 250.0, n_samples=20000), [700.0], [5.0], cfg, keep=16000)
    assert clip_steadiness(clip, cfg)["coverage"] == 1.0
