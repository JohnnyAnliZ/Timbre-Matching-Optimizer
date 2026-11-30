"""Load the constants shared by the Python code and the web page."""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config.json"


def load_config(path=CONFIG_PATH):
    """Return config.json as a dict (sample rate, analysis sizes, bounds, ...)."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
