#!/usr/bin/env python3
"""Generate NB54: LoRA/QLoRA + Instruction Tuning + RLHF/DPO (KP 8.27-8.31).

Usage:
    python scripts/gen_54_lora_peft.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb54():
    """Build 54_lora_peft.ipynb (KP 8.27-8.31)."""
    from nb54_content import build_nb54_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '54_lora_peft.ipynb')
    cells = build_nb54_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB54...')
    build_nb54()
    print('NB54 generated successfully.')
