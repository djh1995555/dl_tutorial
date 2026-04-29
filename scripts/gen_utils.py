#!/usr/bin/env python3
"""Shared utility module for notebook generation (D015).

Provides helpers to build nbformat v4 notebook dicts and resolve
project paths.  Import from any generator script under scripts/ via:

    from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT
"""

import json
import os

# ---------------------------------------------------------------------------
# Notebook construction helpers
# ---------------------------------------------------------------------------

def make_nb(cells):
    """Build an nbformat v4 notebook dict from a list of cell dicts."""
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbformat_minor": 4,
                "pygments_lexer": "ipython3",
                "version": "3.10.20",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def md(source):
    """Build a markdown cell.  *source* is a list of strings (one per line)."""
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def code(source):
    """Build a code cell.  *source* is a list of strings (one per line)."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }

# ---------------------------------------------------------------------------
# Path constants — resolved relative to the *calling* script's location.
#
# When a generator script under scripts/ does:
#     from gen_utils import FIG_DIR, PROJECT_ROOT
# __file__ here points to scripts/gen_utils.py, so:
#   PROJECT_ROOT = parent of scripts/
#   FIG_DIR      = PROJECT_ROOT / outputs / figures
# ---------------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_THIS_DIR)
FIG_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")


def save_notebook(nb_dict, path, cell_count_warn=55):
    """Write a notebook dict to *path* as JSON (ensure_ascii=False).

    Creates parent directories if needed.  Prints a D011 warning if the
    cell count exceeds *cell_count_warn*.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb_dict, f, ensure_ascii=False, indent=1)
    n = len(nb_dict["cells"])
    print(f"✓ {path} created ({n} cells)")
    if n > cell_count_warn:
        print(f"⚠️ D011 FLAG: cell count {n} > {cell_count_warn}")
    return path, n
