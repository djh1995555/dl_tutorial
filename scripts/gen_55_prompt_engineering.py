#!/usr/bin/env python3
"""Generate NB55: Prompt Engineering + In-Context Learning + Quantization Preview (KP 8.32-8.34).

Usage:
    python scripts/gen_55_prompt_engineering.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb55():
    """Build 55_prompt_engineering.ipynb (KP 8.32-8.34)."""
    from nb55_content import build_nb55_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '55_prompt_engineering.ipynb')
    cells = build_nb55_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB55...')
    build_nb55()
    print('NB55 generated successfully.')
