#!/usr/bin/env python3
"""Generate notebooks 57-59 (Initialization, Regularization, LR Strategies).

NB57: 57_initialization.ipynb — KP 9.1-9.4 (权重初始化对比实验)
NB58: 58_regularization.ipynb — KP 9.5-9.9 (正则化消融实验) [placeholder]
NB59: 59_lr_strategies.ipynb  — KP 9.10-9.13 (学习率策略)  [placeholder]

Usage:
    python scripts/gen_notebooks_57_58_59.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb57():
    """Build 57_initialization.ipynb (KP 9.1-9.4)."""
    from nb57_content import build_nb57_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '57_initialization.ipynb')
    cells = build_nb57_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


def build_nb58():
    """Build 58_regularization.ipynb (KP 9.5-9.9) — placeholder."""
    try:
        from nb58_content import build_nb58_cells
        NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '58_regularization.ipynb')
        cells = build_nb58_cells()
        nb = make_nb(cells)
        path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
        return path, cell_count
    except ImportError:
        print('NB58 content module (nb58_content.py) not yet created — skipping')
        return None, 0


def build_nb59():
    """Build 59_lr_strategies.ipynb (KP 9.10-9.13) — placeholder."""
    try:
        from nb59_content import build_nb59_cells
        NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '59_lr_strategies.ipynb')
        cells = build_nb59_cells()
        nb = make_nb(cells)
        path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
        return path, cell_count
    except ImportError:
        print('NB59 content module (nb59_content.py) not yet created — skipping')
        return None, 0


if __name__ == '__main__':
    print('Generating NB57...')
    path57, count57 = build_nb57()
    print(f'NB57 generated: {path57} ({count57} cells)')

    print('\nGenerating NB58...')
    path58, count58 = build_nb58()
    if path58:
        print(f'NB58 generated: {path58} ({count58} cells)')

    print('\nGenerating NB59...')
    path59, count59 = build_nb59()
    if path59:
        print(f'NB59 generated: {path59} ({count59} cells)')

    print('\nNotebook generation complete.')
