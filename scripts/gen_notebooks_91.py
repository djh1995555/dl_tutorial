#!/usr/bin/env python3
"""Generate notebook 91 (BERT Finetuning for ChnSentiCorp).

NB91: 91_bert_finetuning.ipynb — 预训练模型微调 (BERT Finetuning)

Usage:
    python scripts/gen_notebooks_91.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb91():
    """Build 91_bert_finetuning.ipynb."""
    from nb91_content import build_nb91_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '91_bert_finetuning.ipynb')
    cells = build_nb91_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB91...')
    path91, count91 = build_nb91()
    print(f'NB91 generated: {path91} ({count91} cells)')
    print('\nNotebook generation complete.')
