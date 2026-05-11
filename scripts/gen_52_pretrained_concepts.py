#!/usr/bin/env python3
"""Generate NB52: Pretrained Model Concepts (BERT / GPT / T5 / Scaling Law) (KP 8.20-8.24).

Usage:
    python scripts/gen_52_pretrained_concepts.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb52():
    """Build 52_pretrained_concepts.ipynb (KP 8.20-8.24)."""
    from nb52_content import build_nb52_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '52_pretrained_concepts.ipynb')
    cells = build_nb52_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB52...')
    build_nb52()
    print('NB52 generated successfully.')
