#!/usr/bin/env python3
"""Generate notebooks 60-62 (Gradient Techniques, Normalization, Advanced Techniques).

NB60: 60_gradient_techniques.ipynb — KP 9.14-9.15, 9.21, 9.34 (梯度技术)
NB61: 61_normalization_methods.ipynb — KP 9.16-9.20 (归一化方法)  [placeholder]
NB62: 62_advanced_techniques.ipynb  — KP 9.22-9.33 (高级技术)    [placeholder]

Usage:
    python scripts/gen_notebooks_60_61_62.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb60():
    """Build 60_gradient_techniques.ipynb (KP 9.14-9.15, 9.21, 9.34)."""
    from nb60_content import build_nb60_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '60_gradient_techniques.ipynb')
    cells = build_nb60_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


def build_nb61():
    """Build 61_normalization_methods.ipynb (KP 9.16-9.20)."""
    from nb61_content import build_nb61_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '61_normalization_methods.ipynb')
    cells = build_nb61_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


def build_nb62():
    """Build 62_advanced_techniques.ipynb (KP 9.22-9.29)."""
    from nb62_content import build_nb62_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '62_advanced_techniques.ipynb')
    cells = build_nb62_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB60...')
    path60, count60 = build_nb60()
    print(f'NB60 generated: {path60} ({count60} cells)')

    print('\nGenerating NB61...')
    path61, count61 = build_nb61()
    if path61:
        print(f'NB61 generated: {path61} ({count61} cells)')

    print('\nGenerating NB62...')
    path62, count62 = build_nb62()
    if path62:
        print(f'NB62 generated: {path62} ({count62} cells)')

    print('\nNotebook generation complete.')
