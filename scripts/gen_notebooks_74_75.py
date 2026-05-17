#!/usr/bin/env python3
"""Generate notebooks 74-75 (Model Export + API Deployment).

NB74: 74_export.ipynb           — KP 11.1-11.4 (Export formats, TorchScript, ONNX export, ONNX verification)
NB75: 75_api_deployment.ipynb       — KP 11.5-11.7 (FastAPI, prediction endpoint, deployment) [placeholder]

Usage:
    python scripts/gen_notebooks_74_75.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb74():
    """Build 74_export.ipynb (KP 11.1-11.4)."""
    from nb74_content import build_nb74_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '74_export.ipynb')
    cells = build_nb74_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


def build_nb75():
    """Build 75_api_deploy.ipynb (KP 11.5-11.7) — placeholder for T02."""
    try:
        from nb75_content import build_nb75_cells
        NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '75_api_deployment.ipynb')
        cells = build_nb75_cells()
        nb = make_nb(cells)
        path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
        return path, cell_count
    except ImportError:
        print('⚠ nb75_content not available yet — skipping NB75 (will be generated in T02)')
        return None, 0


if __name__ == '__main__':
    print('Generating NB74...')
    path74, count74 = build_nb74()
    print(f'NB74 generated: {path74} ({count74} cells)')

    print('\nGenerating NB75...')
    path75, count75 = build_nb75()
    if path75:
        print(f'NB75 generated: {path75} ({count75} cells)')

    print('\nNotebook generation complete.')
