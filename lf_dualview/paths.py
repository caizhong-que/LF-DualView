"""Portable locations for large, reproducible experiment work products."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def work_root() -> Path:
    """Return the external work root used by the resumable reproduction driver.

    Large processed graphs, embeddings and checkpoints are deliberately kept
    outside the source distribution.  Set ``LF_DUALVIEW_WORK_ROOT`` to place
    them on a roomy local or attached volume.  The default is portable and
    ignored by Git.
    """

    override = os.environ.get("LF_DUALVIEW_WORK_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return (REPO_ROOT / "work" / "reproduction").resolve()


def output_root() -> Path:
    """Return the generated-output directory inside the reproduction work root."""

    return work_root() / "outputs"
