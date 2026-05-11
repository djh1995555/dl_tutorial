#!/usr/bin/env python3
"""Generate notebook 45 (Seq2Seq 与解码策略).

NB45: 45_seq2seq.ipynb — KP 7.25-7.31 (Seq2Seq 与解码策略)

Usage:
    python scripts/gen_notebook_45.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, save_notebook, PROJECT_ROOT


def build_nb45():
    """Build 45_seq2seq.ipynb (KP 7.25-7.31)."""
    from nb45_content import build_nb45_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '45_seq2seq.ipynb')
    cells = build_nb45_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB45...')
    path, count = build_nb45()
    print(f'NB45 generated: {path} ({count} cells)')
