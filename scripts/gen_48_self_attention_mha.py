#!/usr/bin/env python3
"""Generate NB48: Self-Attention and Multi-Head Attention (KP 8.1-8.5).

Usage:
    python scripts/gen_48_self_attention_mha.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb48():
    """Build 48_self_attention_mha.ipynb (KP 8.1-8.5)."""
    from nb48_content import build_nb48_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '48_self_attention_mha.ipynb')
    cells = build_nb48_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB48...')
    build_nb48()
    print('NB48 generated successfully.')
