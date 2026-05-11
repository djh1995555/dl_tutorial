#!/usr/bin/env python3
"""Generate NB50: Transformer Encoder and Decoder (KP 8.11-8.16).

Usage:
    python scripts/gen_50_transformer_block.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb50():
    """Build 50_transformer_block.ipynb (KP 8.11-8.16)."""
    from nb50_content import build_nb50_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '50_transformer_block.ipynb')
    cells = build_nb50_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB50...')
    build_nb50()
    print('NB50 generated successfully.')
