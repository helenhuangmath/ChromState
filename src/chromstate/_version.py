"""The package version, from one place: ``pyproject.toml``.

Running from a source tree (``src`` layout, e.g. with ``PYTHONPATH=src``) the version is
read from the project's ``pyproject.toml``; an installed package reports the version in
its own metadata, which the build takes from the same file.
"""

from __future__ import annotations

import re
from pathlib import Path


def read_version() -> str:
    try:
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        if pyproject.is_file():
            text = pyproject.read_text(encoding="utf-8")
            if re.search(r'^name\s*=\s*"chromstate"\s*$', text, flags=re.M):
                found = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.M)
                if found:
                    return found.group(1)
    except OSError:
        pass
    try:
        from importlib.metadata import version

        return version("chromstate")
    except Exception:  # not installed and no source tree to read
        return "0+unknown"
