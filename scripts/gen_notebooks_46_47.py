#!/usr/bin/env python3
"""Generate notebooks 46-47 (Text Classification, Autoregressive Text Generation).

NB46: 46_text_classification.ipynb — KP 7.32 (文本分类实战)
NB47: 47_autoregressive_generation.ipynb — KP 7.33-7.37 (自回归文本生成, placeholder for T02)

Usage:
    python scripts/gen_notebooks_46_47.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb46():
    """Build 46_text_classification.ipynb (KP 7.32)."""
    from nb46_content import build_nb46_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '46_text_classification.ipynb')
    cells = build_nb46_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


def build_nb47():
    """Build 47_autoregressive_generation.ipynb (KP 7.33-7.37)."""
    from nb47_content import build_nb47_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '47_autoregressive_generation.ipynb')
    cells = build_nb47_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB46...')
    path46, count46 = build_nb46()
    print(f'NB46 generated: {path46} ({count46} cells)')

    print('\nGenerating NB47...')
    try:
        path47, count47 = build_nb47()
        print(f'NB47 generated: {path47} ({count47} cells)')
    except ImportError:
        print('NB47 content module (nb47_content.py) not yet created — skipping')

    print('\nNotebook generation complete.')
