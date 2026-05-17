#!/usr/bin/env python3
"""Generate notebook 89 (Traditional Baseline for ChnSentiCorp).

NB89: 89_traditional_baseline.ipynb — 综合项目二：传统基线方法

Usage:
    python scripts/gen_notebooks_89.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb89():
    """Build 89_traditional_baseline.ipynb."""
    from nb89_content import build_nb89_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '89_traditional_baseline.ipynb')
    cells = build_nb89_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB89...')
    path89, count89 = build_nb89()
    print(f'NB89 generated: {path89} ({count89} cells)')
    print('\nNotebook generation complete.')
