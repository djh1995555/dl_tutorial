#!/usr/bin/env python3
"""Generate NB56: LLM Ecosystem + LSTM vs Transformer + Generation Quality (KP 8.35-8.36, 8.38-8.40).

Usage:
    python scripts/gen_56_llm_ecosystem.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb56():
    """Build 56_llm_ecosystem.ipynb (KP 8.35-8.36, 8.38-8.40)."""
    from nb56_content import build_nb56_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '56_llm_ecosystem.ipynb')
    cells = build_nb56_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB56...')
    build_nb56()
    print('NB56 generated successfully.')
