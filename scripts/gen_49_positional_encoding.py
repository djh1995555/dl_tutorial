#!/usr/bin/env python3
"""Generate NB49: Positional Encoding Variants (KP 8.6-8.10).

Usage:
    python scripts/gen_49_positional_encoding.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb49():
    """Build 49_positional_encoding.ipynb (KP 8.6-8.10)."""
    from nb49_content import build_nb49_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '49_positional_encoding.ipynb')
    cells = build_nb49_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB49...')
    build_nb49()
    print('NB49 generated successfully.')
