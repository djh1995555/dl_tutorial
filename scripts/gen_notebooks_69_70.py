#!/usr/bin/env python3
"""Generate notebooks 69-70 (GAN, Flow-based models).

NB69: 69_gan.ipynb             — KP 10.8-10.14 (GAN Basics → DCGAN → WGAN-GP)
NB70: 70_flow_models.ipynb     — KP 10.15 (Flow-based models)

Usage:
    python scripts/gen_notebooks_69_70.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb69():
    """Build 69_gan.ipynb (KP 10.8-10.14)."""
    from nb69_content import build_nb69_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '69_gan.ipynb')
    cells = build_nb69_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=70)
    return path, cell_count


def build_nb70():
    """Build 70_flow_models.ipynb (KP 10.15)."""
    from nb70_content import build_nb70_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '70_flow_models.ipynb')
    cells = build_nb70_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB69...')
    path69, count69 = build_nb69()
    print(f'NB69 generated: {path69} ({count69} cells)')

    print('\nGenerating NB70...')
    path70, count70 = build_nb70()
    print(f'NB70 generated: {path70} ({count70} cells)')

    print('\nNotebook generation complete.')
