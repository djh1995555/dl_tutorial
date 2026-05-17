#!/usr/bin/env python3
"""Generate notebook 87 (文档展示与 Demo).

NB87 covers: (1) project overview + pipeline recap of S01-S05,
(2) programmatic README.md generation with model performance table,
(3) API documentation with endpoint contract, curl examples, request/response schemas,
(4) ONNX demo: load model → classify CIFAR-10 test images → display results,
(5) pipeline visualization figure (87_project_pipeline.png),
(6) demo results figure (87_demo_results.png),
(7) common pitfalls (4+ markers), training tips T12-1 through T12-4 recap,
(8) 'your turn 🎯' exercises (3+).

Usage:
    python scripts/gen_notebooks_87.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb87():
    """Build 87_documentation.ipynb (Documentation & Demo)."""
    from nb87_content import build_nb87_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '87_documentation.ipynb')
    cells = build_nb87_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB87...')
    path87, count87 = build_nb87()
    print(f'NB87 generated: {path87} ({count87} cells)')
    print('\nNotebook generation complete.')
