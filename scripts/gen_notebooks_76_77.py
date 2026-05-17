#!/usr/bin/env python3
"""Generate notebooks 76-77 (Docker + Inference Optimization/Quantization).

NB76: 76_docker.ipynb             — KP 11.8-11.9 (Docker concepts, Docker Compose)
NB77: 77_inference_optimization.ipynb — KP 11.10-11.16 (ONNX Runtime, quantization, pruning) [placeholder]

Usage:
    python scripts/gen_notebooks_76_77.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb76():
    """Build 76_docker.ipynb (KP 11.8-11.9)."""
    from nb76_content import build_nb76_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '76_docker.ipynb')
    cells = build_nb76_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


def build_nb77():
    """Build 77_inference_optimization.ipynb (KP 11.10-11.16) — placeholder for T02."""
    try:
        from nb77_content import build_nb77_cells
        NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '77_inference_optimization.ipynb')
        cells = build_nb77_cells()
        nb = make_nb(cells)
        path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
        return path, cell_count
    except ImportError:
        print('⚠ nb77_content not available yet — skipping NB77 (will be generated in T02)')
        return None, 0


if __name__ == '__main__':
    print('Generating NB76...')
    path76, count76 = build_nb76()
    print(f'NB76 generated: {path76} ({count76} cells)')

    print('\nGenerating NB77...')
    path77, count77 = build_nb77()
    if path77:
        print(f'NB77 generated: {path77} ({count77} cells)')

    print('\nNotebook generation complete.')
