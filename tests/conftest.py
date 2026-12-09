#!/usr/bin/env python3
"""
conftest.py – Shared cross-platform pytest helpers (Windows symlink & read-only cleanup compatibility).

Created: 2026-12-04
Last updated: 2026-12-09
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterator

import pytest


def symlink_or_skip(link_path: Path, target: Path, *, target_is_directory: bool = False) -> None:
    """Create a symlink or cleanly skip on Windows environments without symlink privileges (WinError 1314)."""
    try:
        link_path.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        if sys.platform == "win32":
            pytest.skip(f"Windows symlink privilege unavailable (enable Developer Mode or run elevated): {exc}")
        raise


@pytest.fixture(autouse=True)
def _win32_make_tmp_writable(request: pytest.FixtureRequest) -> Iterator[None]:
    """Ensure read-only (0o444) files created inside tmp_path are writable before pytest tears down on Windows."""
    # Resolve tmp_path during setup: asked for only after `yield`, it is already torn down on Windows.
    tmp_root = None
    if sys.platform == "win32" and "tmp_path" in request.fixturenames:
        tmp_root = request.getfixturevalue("tmp_path")
    yield
    if not isinstance(tmp_root, Path) or not tmp_root.exists():
        return
    for dirpath, _dirnames, filenames in os.walk(tmp_root, followlinks=False):
        root_p = Path(dirpath)
        for fname in filenames:
            fp = root_p / fname
            if not fp.is_symlink():
                try:
                    os.chmod(fp, 0o600)
                except OSError:
                    pass
