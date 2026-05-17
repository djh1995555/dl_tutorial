#!/usr/bin/env python3
"""Generate notebooks 78-79 (Knowledge Distillation + Production Practices).

NB78: 78_distillation.ipynb — KP 11.17-11.23 (Knowledge distillation, temperature, parallelism, inference optimization)
NB79: 79_production.ipynb   — KP 11.24-11.28 (A/B testing, canary release, monitoring, drift detection, feature store)

Usage:
    python scripts/gen_notebooks_78_79.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb78():
    """Build 78_distillation.ipynb (KP 11.17-11.23)."""
    from nb78_content import build_nb78_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '78_distillation.ipynb')
    cells = build_nb78_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


def build_nb79():
    """Build 79_production.ipynb (KP 11.24-11.28)."""
    from nb79_content import build_nb79_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '79_production.ipynb')
    cells = build_nb79_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB78...')
    path78, count78 = build_nb78()
    print(f'NB78 generated: {path78} ({count78} cells)')

    print('\nGenerating NB79...')
    path79, count79 = build_nb79()
    print(f'NB79 generated: {path79} ({count79} cells)')

    print('\nNotebook generation complete.')
