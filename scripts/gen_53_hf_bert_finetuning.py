#!/usr/bin/env python3
"""Generate NB53: HuggingFace Ecosystem + Tokenizer + BERT Fine-tuning (KP 8.25-8.26, 8.37).

Usage:
    python scripts/gen_53_hf_bert_finetuning.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb53():
    """Build 53_hf_bert_finetuning.ipynb (KP 8.25-8.26, 8.37)."""
    from nb53_content import build_nb53_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '53_hf_bert_finetuning.ipynb')
    cells = build_nb53_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB53...')
    build_nb53()
    print('NB53 generated successfully.')
