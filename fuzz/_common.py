"""Shared setup for the atheris harnesses."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup_environment() -> None:
    """Make the repo root (factorio_bot, live) and tools/ importable."""
    for path in (ROOT, os.path.join(ROOT, "tools")):
        if path not in sys.path:
            sys.path.insert(0, path)
