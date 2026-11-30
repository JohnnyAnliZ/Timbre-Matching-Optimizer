"""Helpers shared by the experiment scripts (path setup, output folders)."""
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
warnings.filterwarnings("ignore", message="Could not import matplotlib")

DOCS_DATA = REPO_ROOT / "docs" / "data"
RAW_DATA = REPO_ROOT / "data_raw"
