"""Fit one of your own sounds locally (never exported to docs/).

You choose the excitation: --source clicks with --rate in Hz, or --source
noise. Nothing about the source is estimated. The file is loaded at fs;
with --start (and optionally --length) the steadiest segment_len window
inside that selection is fitted, otherwise the steadiest window of the
whole file. All four methods are run. Results are printed, and the target
plus one match per method are written to data_raw/local_out/ (gitignored)
as play_seconds-long WAVs.

Usage:
    python scripts/fit_local.py FILE --source clicks --rate 125 [--k 3] [--start 1.58 --length 0.28]
    python scripts/fit_local.py FILE --source noise [--k 3] [--start 1.58 --length 0.28]
FILE may be a path or a name inside data_raw/.
"""
import argparse
from pathlib import Path

import numpy as np

from _common import RAW_DATA
from timbre import fit
from timbre.config import load_config
from timbre.io import load_audio, pick_steady_segment, write_wav
from timbre.synth import make_source, render_reference

SLUGS = {"LPC": "lpc", "LPC + refine": "refine", "CMA-ES": "cmaes", "Adam (random)": "adam"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", help="audio file (path, or a name inside data_raw/)")
    parser.add_argument("--source", required=True, choices=["clicks", "noise"], help="excitation type")
    parser.add_argument("--rate", type=float, help="click rate in Hz (required with --source clicks)")
    parser.add_argument("--k", type=int, default=3, help="number of resonators (default 3)")
    parser.add_argument("--start", type=float, help="selection start in seconds")
    parser.add_argument("--length", type=float, help="selection length in seconds (default: to the end)")
    args = parser.parse_args()
    if args.source == "clicks" and not (args.rate and args.rate > 0):
        parser.error("--source clicks needs --rate (Hz)")
    return args


def main():
    args = parse_args()
    cfg = load_config()
    path = Path(args.file)
    if not path.exists():
        path = RAW_DATA / args.file
    audio = load_audio(path, cfg["fs"])

    offset = int(round((args.start or 0.0) * cfg["fs"]))
    end = len(audio) if args.length is None else offset + int(round(args.length * cfg["fs"]))
    selection = audio[offset:end]
    if len(selection) < cfg["segment_len"]:
        raise SystemExit(f"Selection too short: it must be at least {cfg['segment_len'] / cfg['fs']} s.")
    start = offset + pick_steady_segment(selection, cfg)
    segment = audio[start:start + cfg["segment_len"]]
    target = fit.prepare_target(segment, cfg, args.source, args.rate)
    excitation = f"clicks at {target.rate_hz:.1f} Hz" if args.source == "clicks" else "noise"
    print(f"{path.name}: {len(audio) / cfg['fs']:.2f} s, segment at {start / cfg['fs']:.2f} s, {excitation}, K={args.k}")

    out_dir = RAW_DATA / "local_out"
    n_play = int(cfg["fs"] * cfg["play_seconds"])
    stem = path.stem.replace(" ", "_")
    write_wav(out_dir / f"{stem}_target.wav", audio[start:start + n_play], cfg["fs"])
    source = make_source(cfg, target.rate_hz, target.source_type, seed=cfg["random_seed"],
                         n_samples=cfg["warmup_len"] + n_play)
    for name, method in fit.METHODS.items():
        result = method(target, args.k, cfg)
        print(f"  {name:14s} f = {np.round(result.f_hz).astype(int)} Hz  Q = {np.round(result.q, 1)}  "
              f"gain = {np.round(result.gain_db, 1)} dB  distance {result.distance:7.3f}  ({result.time_s:.2f} s)")
        match = render_reference(source, result.f_hz, result.q, cfg, gain_db=result.gain_db, keep=n_play)
        write_wav(out_dir / f"{stem}_{SLUGS[name]}.wav", match, cfg["fs"])
    print(f"WAVs written to {out_dir}")


if __name__ == "__main__":
    main()
