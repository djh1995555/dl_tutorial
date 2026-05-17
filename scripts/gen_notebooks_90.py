#!/usr/bin/env python3
"""Generate notebook 90 (Deep Learning Methods for ChnSentiCorp).

NB90: 90_deep_learning_methods.ipynb

Usage:
    python scripts/gen_notebooks_90.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb90():
    """Build 90_deep_learning_methods.ipynb."""
    from nb90_content import build_nb90_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '90_deep_learning_methods.ipynb')
    cells = build_nb90_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=60)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB90...')
    path90, count90 = build_nb90()
    print(f'NB90 generated: {path90} ({count90} cells)')
    print('Notebook generation complete.')
