#!/usr/bin/env python3
"""Generate notebook 82 (Data Preparation & EDA for CIFAR-10).

NB82: 82_data_preparation.ipynb — 综合项目一：数据准备与探索性分析

Usage:
    python scripts/gen_notebooks_82.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb82():
    """Build 82_data_preparation.ipynb."""
    from nb82_content import build_nb82_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '82_data_preparation.ipynb')
    cells = build_nb82_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB82...')
    path82, count82 = build_nb82()
    print(f'NB82 generated: {path82} ({count82} cells)')
    print('\nNotebook generation complete.')
