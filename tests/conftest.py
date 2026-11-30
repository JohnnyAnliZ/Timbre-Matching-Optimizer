"""Shared pytest fixtures."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from timbre.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    """The shared configuration from config.json."""
    return load_config()
