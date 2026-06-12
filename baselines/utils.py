"""Shared utilities for the Amanda recommender baselines."""
from __future__ import annotations

import re
import sys


def _safe_print(text: str) -> None:
    """Print text, falling back to ASCII replacement on UnicodeEncodeError."""
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(text.encode(enc, errors="replace").decode(enc))


def _col_norm(name: str) -> str:
    """Normalise a column name: lowercase, spaces/hyphens → underscores."""
    return re.sub(r"[\s\-]+", "_", name.lower()).strip("_")
