#!/usr/bin/env python3
"""Generate NB51: Efficient Attention (SDPA / KV Cache / MQA·GQA) (KP 8.17-8.19).

Usage:
    python scripts/gen_51_efficient_attention.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb51():
    """Build 51_efficient_attention.ipynb (KP 8.17-8.19)."""
    from nb51_content import build_nb51_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '51_efficient_attention.ipynb')
    cells = build_nb51_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB51...')
    build_nb51()
    print('NB51 generated successfully.')
