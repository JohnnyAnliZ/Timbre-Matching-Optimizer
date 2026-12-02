"""Fit your own sounds locally (never exported to docs/).

Every audio file directly in data_raw/ (wav, mp3, flac, ogg; the esc50/
subfolder is skipped) is loaded at fs, its steadiest segment is chosen, and
all four methods are fitted. Results are printed, and the target segment
plus one match per method are written to data_raw/local_out/ (gitignored)
as play_seconds-long WAVs.

Usage: python scripts/fit_local.py [K]     (K = number of resonators, default 3)
"""
import sys

import numpy as np

from _common import RAW_DATA
from timbre import fit
from timbre.config import load_config
from timbre.io import load_audio, pick_steady_segment, write_wav
from timbre.synth import make_source, render_reference

EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
SLUGS = {"LPC": "lpc", "LPC + refine": "refine", "CMA-ES": "cmaes", "Adam (random)": "adam"}


def main():
    cfg = load_config()
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    out_dir = RAW_DATA / "local_out"
    files = sorted(p for p in RAW_DATA.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not files:
        print("No audio files directly in data_raw/.")
        return
    n_play = int(cfg["fs"] * cfg["play_seconds"])

    for path in files:
        audio = load_audio(path, cfg["fs"])
        start = pick_steady_segment(audio, cfg)
        segment = audio[start:start + cfg["segment_len"]]
        target = fit.prepare_target(segment, cfg, k)
        print(f"\n{path.name}: {len(audio) / cfg['fs']:.2f} s, segment at {start / cfg['fs']:.2f} s, "
              f"source {target.source_type}" + (f" at {target.rate_hz:.1f} Hz" if target.source_type == "clicks" else ""))
        stem = path.stem.replace(" ", "_")
        write_wav(out_dir / f"{stem}_target.wav", audio[start:start + n_play], cfg["fs"])
        source = make_source(cfg, target.rate_hz, target.source_type, seed=cfg["random_seed"],
                             n_samples=cfg["warmup_len"] + n_play)
        for name, method in fit.METHODS.items():
            result = method(target, k, cfg)
            print(f"  {name:14s} f = {np.round(result.f_hz).astype(int)} Hz  Q = {np.round(result.q, 1)}  "
                  f"gain = {np.round(result.gain_db, 1)} dB  "
                  f"distance {result.distance:7.3f}  ({result.time_s:.2f} s)")
            match = render_reference(source, result.f_hz, result.q, cfg, gain_db=result.gain_db, keep=n_play)
            write_wav(out_dir / f"{stem}_{SLUGS[name]}.wav", match, cfg["fs"])
    print(f"\nWAVs written to {out_dir}")


if __name__ == "__main__":
    main()
