#!/usr/bin/env python3
"""Generate notebooks 43-44 (Text Preprocessing, Attention Mechanism).

NB43: 43_text_preprocessing.ipynb — KP 7.13-7.18 (Text Preprocessing)
NB44: 44_attention.ipynb — KP 7.22-7.24 (Attention Intro)

Usage:
    python scripts/gen_notebooks_43_44.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


# ══════════════════════════════════════════════════════════════════════
# NB43: Text Preprocessing (KP 7.13-7.18)
# ══════════════════════════════════════════════════════════════════════

def build_nb43():
    """Build 43_text_preprocessing.ipynb (KP 7.13-7.18)."""
    from nb43_content import build_nb43_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '43_text_preprocessing.ipynb')
    cells = build_nb43_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


# ══════════════════════════════════════════════════════════════════════
# NB44: Attention Intro (KP 7.22-7.24) — placeholder for T02
# ══════════════════════════════════════════════════════════════════════

def build_nb44():
    """Build 44_attention_intro.ipynb (KP 7.22-7.24)."""
    from nb44_content import build_nb44_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '44_attention.ipynb')
    cells = build_nb44_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB43...')
    build_nb43()
    print('\nGenerating NB44...')
    build_nb44()
    print('\nBoth notebooks generated successfully.')
