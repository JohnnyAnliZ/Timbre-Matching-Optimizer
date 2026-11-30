"""Download a few ESC-50 "insects" clips and their metadata.

Only the metadata CSV and the chosen WAV files are fetched, not the whole
repository. ESC-50 is licensed CC BY-NC 3.0 (Karol J. Piczak); the clips
come from freesound.org, and their freesound IDs are saved for credits.

Usage: python scripts/fetch_clips.py [number_of_clips]
"""
import csv
import io
import json
import sys
import urllib.request

from _common import RAW_DATA

BASE_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
CATEGORY = "insects"


def download(url):
    """Return the bytes at url."""
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    out_dir = RAW_DATA / "esc50"
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = download(f"{BASE_URL}/meta/esc50.csv").decode("utf-8")
    rows = [row for row in csv.DictReader(io.StringIO(metadata)) if row["category"] == CATEGORY]
    rows.sort(key=lambda row: row["filename"])

    # Spread the picks across the category instead of taking neighbours,
    # which often come from the same freesound recording.
    step = max(1, len(rows) // count)
    chosen = rows[::step][:count]

    credits = []
    for row in chosen:
        path = out_dir / row["filename"]
        if not path.exists():
            path.write_bytes(download(f"{BASE_URL}/audio/{row['filename']}"))
        credits.append({"filename": row["filename"], "freesound_id": row["src_file"],
                        "category": row["category"]})
        print("fetched", row["filename"], "freesound", row["src_file"])

    with open(out_dir / "clips.json", "w", encoding="utf-8") as handle:
        json.dump(credits, handle, indent=2)


if __name__ == "__main__":
    main()
