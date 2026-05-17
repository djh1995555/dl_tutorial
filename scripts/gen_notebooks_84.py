#!/usr/bin/env python3
"""Generate notebook 84 (Evaluation Analysis & Interpretability).

NB84 covers: (1) Dual confusion matrices with per-class F1 (2) Grad-CAM heatmaps
(3) Top-20 error analysis (4) Training tip T12-3 (5) Common pitfalls

Usage:
    python scripts/gen_notebooks_84.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb84():
    """Build 84_evaluation.ipynb (Evaluation Analysis & Interpretability)."""
    from nb84_content import build_nb84_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '84_evaluation.ipynb')
    cells = build_nb84_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB84...')
    path84, count84 = build_nb84()
    print(f'NB84 generated: {path84} ({count84} cells)')
    print('\nNotebook generation complete.')
