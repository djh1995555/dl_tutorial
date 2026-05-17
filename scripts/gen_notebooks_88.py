#!/usr/bin/env python3
"""Generate notebook 88 (Data Preparation & EDA for ChnSentiCorp).

NB88: 88_data_preparation.ipynb — 综合项目二：数据准备与探索性分析

Usage:
    python scripts/gen_notebooks_88.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb88():
    """Build 88_data_preparation.ipynb."""
    from nb88_content import build_nb88_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '88_data_preparation.ipynb')
    cells = build_nb88_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB88...')
    path88, count88 = build_nb88()
    print(f'NB88 generated: {path88} ({count88} cells)')
    print('\nNotebook generation complete.')
