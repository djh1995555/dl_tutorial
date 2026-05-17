#!/usr/bin/env python3
"""Generate notebooks 80-81 (MLOps + Engineering Practices).

NB80: 80_mlops.ipynb        — KP 11.29-11.33 (MLflow tracking, version management, CI/CD, ML pipeline, load testing)
NB81: 81_engineering.ipynb  — KP 11.34-11.39 (batch vs online, cold start, env consistency, frontend-backend, API docs, validation)

Usage:
    python scripts/gen_notebooks_80_81.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb80():
    """Build 80_mlops.ipynb (KP 11.29-11.33)."""
    from nb80_content import build_nb80_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '80_mlops.ipynb')
    cells = build_nb80_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


def build_nb81():
    """Build 81_engineering.ipynb (KP 11.34-11.39)."""
    from nb81_content import build_nb81_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '81_engineering.ipynb')
    cells = build_nb81_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB80...')
    path80, count80 = build_nb80()
    print(f'NB80 generated: {path80} ({count80} cells)')

    print('\nGenerating NB81...')
    path81, count81 = build_nb81()
    print(f'NB81 generated: {path81} ({count81} cells)')

    print('\nNotebook generation complete.')
