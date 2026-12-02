"""Fit the worked examples shown on the page (3 synthetic + the chosen ESC-50 clips).

For each example this writes, under docs/data/examples/:
    <id>.json         -- rate, source, truth (synthetic), fitted parameters,
                         distances, times, and envelopes for plotting
    <id>_target.wav   -- 1 s of the target, starting at the analysed segment
    <id>_<method>.wav -- 1 s of each method's match, at the target's level
and an index.json listing the examples. The folder is cleared first, so it
holds only the current examples.

The first segment_len samples of the target WAV are exactly the segment
that was fitted, so the page can re-analyse it.
Run scripts/fetch_clips.py first for the real examples.
"""
import json
import shutil

import numpy as np

from _common import DOCS_DATA, RAW_DATA
from timbre import fit
from timbre.analysis import log_envelope_db, log_spectrum_db, mel_cepstrum
from timbre.config import load_config
from timbre.io import load_audio, pick_steady_segment, write_json, write_wav
from timbre.params import cents_error
from timbre.synth import make_source, render_reference

OUT_DIR = DOCS_DATA / "examples"
SYNTHETIC = [
    {"id": "synth_k1", "title": "Synthetic: one resonator", "k": 1, "f_hz": [1200.0], "q": [8.0], "gain_db": [0.0],
     "rate_hz": 150.0},
    {"id": "synth_k2", "title": "Synthetic: two resonators", "k": 2, "f_hz": [800.0, 2600.0], "q": [10.0, 13.0],
     "gain_db": [0.0, -6.0], "rate_hz": 250.0},
    {"id": "synth_k3", "title": "Synthetic: three resonators", "k": 3, "f_hz": [600.0, 2100.0, 4800.0],
     "q": [6.0, 12.0, 20.0], "gain_db": [0.0, -4.0, -10.0], "rate_hz": 120.0},
]
REAL_K = 3
# Excitation of each real clip, chosen by listening and from the page's rate
# cepstrum (nothing is estimated automatically): source type and click rate.
CLIP_EXCITATION = {
    "5-216213-A-13.wav": ("clicks", 24.35),   # crickets: pulses at ~24 Hz
    "2-83270-A-13.wav": ("clicks", 64.45),    # crickets: pulses at ~64 Hz
    "1-80785-A-7.wav": ("noise", None),       # insects: buzz without clear harmonics
    "5-187201-A-4.wav": ("clicks", 1386.0),   # frog: peak clusters near 1.39 and 2.77 kHz
}
METHOD_SLUGS = {"LPC": "lpc", "LPC + refine": "refine", "CMA-ES": "cmaes", "Adam (random)": "adam"}


def matched_envelope(target, result, target_c0, cfg):
    """Envelope of the model output, shifted to the target's level (c0)."""
    model = render_reference(target.source, result.f_hz, result.q, cfg, gain_db=result.gain_db)
    cepstrum = np.array(mel_cepstrum(model, cfg))  # writable copy
    cepstrum[0] = target_c0
    return log_envelope_db(cepstrum, cfg)[1]


def render_long(target, result, cfg):
    """play_seconds of the model output with the target's rate and source."""
    n_play = int(cfg["fs"] * cfg["play_seconds"])
    source = make_source(cfg, target.rate_hz, target.source_type, seed=cfg["random_seed"],
                         n_samples=cfg["warmup_len"] + n_play)
    return render_reference(source, result.f_hz, result.q, cfg, gain_db=result.gain_db, keep=n_play)


def export_example(meta, target_play, k, cfg, source_type, rate_hz, truth=None, credit=None, segment_start_s=0.0):
    """Fit all methods to one example (with the given excitation) and write its JSON and WAV files."""
    segment = target_play[:cfg["segment_len"]]
    target = fit.prepare_target(segment, cfg, source_type, rate_hz)
    target_cepstrum = np.asarray(mel_cepstrum(segment, cfg))
    freqs, target_envelope = log_envelope_db(target_cepstrum, cfg)

    results, audio = [], {"target": target_play}
    for name, method in fit.METHODS.items():
        method(target, k, cfg)  # untimed warm-up, so the reported time excludes JIT compilation
        result = method(target, k, cfg)
        results.append(result)
        long = render_long(target, result, cfg)
        # Match the target's RMS so all files share one loudness scale.
        audio[name] = long * np.sqrt(np.mean(target_play**2)) / np.sqrt(np.mean(long**2))

    # One common scale for every file of this example keeps relative levels.
    scale = 0.9 / max(np.max(np.abs(a)) for a in audio.values())
    write_wav(OUT_DIR / f"{meta['id']}_target.wav", audio["target"] * scale, cfg["fs"], peak=None)

    methods = []
    for result in results:
        slug = METHOD_SLUGS[result.method]
        write_wav(OUT_DIR / f"{meta['id']}_{slug}.wav", audio[result.method] * scale, cfg["fs"], peak=None)
        entry = {
            "name": result.method, "f_hz": result.f_hz, "q": result.q, "gain_db": result.gain_db,
            "distance": result.distance,
            "time_s": result.time_s, "evals": result.evals, "wav": f"examples/{meta['id']}_{slug}.wav",
            "envelope_db": matched_envelope(target, result, target_cepstrum[0], cfg),
        }
        if truth is not None:
            entry["cents"] = cents_error(result.f_hz, truth["f_hz"])
        methods.append(entry)
        print(f"  {result.method:14s} f={np.round(result.f_hz)} Q={np.round(result.q, 1)} "
              f"g={np.round(result.gain_db, 1)} "
              f"d={result.distance:.3f} t={result.time_s:.2f}s")

    write_json(OUT_DIR / f"{meta['id']}.json", {
        "id": meta["id"], "title": meta["title"], "k": k, "rate_hz": target.rate_hz,
        "source_type": target.source_type, "truth": truth, "credit": credit, "segment_start_s": segment_start_s,
        "target_wav": f"examples/{meta['id']}_target.wav", "freqs_hz": freqs,
        "target_spectrum_db": log_spectrum_db(segment, cfg, freqs), "target_envelope_db": target_envelope,
        "methods": methods,
    })
    return {"id": meta["id"], "title": meta["title"], "file": f"examples/{meta['id']}.json", "credit": credit}


def main():
    cfg = load_config()
    n_play = int(cfg["fs"] * cfg["play_seconds"])
    index = []
    shutil.rmtree(OUT_DIR, ignore_errors=True)  # generated folder: drop examples from earlier runs

    for meta in SYNTHETIC:
        print(meta["title"])
        source = make_source(cfg, meta["rate_hz"], phase_samples=5.0, n_samples=cfg["warmup_len"] + n_play)
        target_play = render_reference(source, meta["f_hz"], meta["q"], cfg, gain_db=meta["gain_db"], keep=n_play)
        truth = {"f_hz": meta["f_hz"], "q": meta["q"], "gain_db": meta["gain_db"], "rate_hz": meta["rate_hz"]}
        index.append(export_example(meta, target_play, meta["k"], cfg, "clicks", meta["rate_hz"], truth=truth))

    clips_file = RAW_DATA / "esc50" / "clips.json"
    if clips_file.exists():
        for clip in json.loads(clips_file.read_text()):
            if clip["filename"] not in CLIP_EXCITATION:
                print(f"Skipping {clip['filename']}: add its source and rate to CLIP_EXCITATION.")
                continue
            audio = load_audio(RAW_DATA / "esc50" / clip["filename"], cfg["fs"])
            start = pick_steady_segment(audio, cfg)
            target_play = audio[start:start + n_play]
            if len(target_play) < n_play:
                target_play = audio[len(audio) - n_play:]
                start = len(audio) - n_play
            meta = {"id": "esc50_" + clip["filename"].replace(".wav", "").replace("-", "_"),
                    "title": f"ESC-50 {clip['category']}: {clip['filename']}"}
            print(meta["title"], "segment at", round(start / cfg["fs"], 2), "s")
            credit = {"filename": clip["filename"], "freesound_id": clip["freesound_id"]}
            index.append(export_example(meta, target_play, REAL_K, cfg, *CLIP_EXCITATION[clip["filename"]], credit=credit,
                                        segment_start_s=start / cfg["fs"]))
    else:
        print("No ESC-50 clips found; run scripts/fetch_clips.py for the real examples.")

    write_json(OUT_DIR / "index.json", index)


if __name__ == "__main__":
    main()
