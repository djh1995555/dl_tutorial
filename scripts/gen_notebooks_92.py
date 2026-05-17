#!/usr/bin/env python3
"""Generate notebook 92 (LoRA + Method Comparison).

Usage:
    python scripts/gen_notebooks_92.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, save_notebook, PROJECT_ROOT


def build_nb92():
    from nb92_content import build_nb92_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '92_lora_comparison.ipynb')
    cells = build_nb92_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB92...')
    path92, count92 = build_nb92()
    print(f'NB92 generated: {path92} ({count92} cells)')
