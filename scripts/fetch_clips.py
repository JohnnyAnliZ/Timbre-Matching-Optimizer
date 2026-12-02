"""Download steady ESC-50 animal clips and their metadata.

Fetches the metadata CSV and every clip in CATEGORIES (not the whole
repository), scores each clip with timbre.io.clip_steadiness, and keeps the
steadiest ones per category (QUOTA), at most one per freesound recording.
ESC-50 is licensed CC BY-NC 3.0 (Karol J. Piczak); clips come from
freesound.org, and their freesound IDs are saved for credits.

Writes data_raw/esc50/clips.json (the chosen clips) and prints a ranking.
Usage: python scripts/fetch_clips.py
"""
import csv
import io
import json
import urllib.request

from _common import RAW_DATA
from timbre.config import load_config
from timbre.io import clip_steadiness, load_audio

BASE_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
QUOTA = {"crickets": 2, "insects": 1, "frog": 1}


def download(url):
    """Return the bytes at url."""
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def main():
    cfg = load_config()
    out_dir = RAW_DATA / "esc50"
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = download(f"{BASE_URL}/meta/esc50.csv").decode("utf-8")
    rows = [row for row in csv.DictReader(io.StringIO(metadata)) if row["category"] in QUOTA]

    scored = []
    for row in sorted(rows, key=lambda r: r["filename"]):
        path = out_dir / row["filename"]
        if not path.exists():
            path.write_bytes(download(f"{BASE_URL}/audio/{row['filename']}"))
        steadiness = clip_steadiness(load_audio(path, cfg["fs"]), cfg)
        scored.append({"filename": row["filename"], "category": row["category"],
                       "freesound_id": row["src_file"], **steadiness})
    scored.sort(key=lambda clip: clip["score"])

    chosen, used_recordings = [], set()
    for category, count in QUOTA.items():
        picks = [c for c in scored if c["category"] == category and c["freesound_id"] not in used_recordings]
        for clip in picks[:count]:
            chosen.append(clip)
            used_recordings.add(clip["freesound_id"])

    print(f"{'file':20s} {'category':9s} {'score':>6s} {'cover':>6s} {'flux':>6s} {'spread':>7s}")
    for clip in scored[:15]:
        mark = "  <- chosen" if clip in chosen else ""
        print(f"{clip['filename']:20s} {clip['category']:9s} {clip['score']:6.3f} {clip['coverage']:6.2f} "
              f"{clip['flux']:6.3f} {clip['rate_spread_cents']:6.0f}c{mark}")
    for clip in chosen:
        if clip not in scored[:15]:
            print(f"{clip['filename']:20s} {clip['category']:9s} {clip['score']:6.3f}  <- chosen (category quota)")

    with open(out_dir / "clips.json", "w", encoding="utf-8") as handle:
        json.dump(chosen, handle, indent=2)


if __name__ == "__main__":
    main()
