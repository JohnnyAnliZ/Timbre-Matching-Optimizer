"""Creature timbre matching with a source-resonator synthesizer.

Modules:
    config    -- loads the shared constants from config.json
    synth     -- resonator cascade, click/noise source, rendering
    analysis  -- mel cepstrum, cepstral distance, rate estimate
    lpc       -- linear prediction and root-to-resonator conversion
    params    -- bounded parameterization for the optimizers
    fit       -- the four fitting methods
    io        -- audio loading, segment picking, WAV/JSON export
"""
import jax

# Double precision keeps JAX in agreement with NumPy/SciPy and JavaScript.
jax.config.update("jax_enable_x64", True)
