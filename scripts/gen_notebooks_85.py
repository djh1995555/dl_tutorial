#!/usr/bin/env python3
"""Generate notebook 85 (模型优化——量化与蒸馏).

NB85 covers: (1) Load SimpleCNN + ResNet18 from NB83 checkpoints
(2) Dynamic quantization on SimpleCNN with size/speed/accuracy measurement
(3) StudentCNN architecture (~137K params) trained from scratch as baseline
(4) Knowledge distillation ResNet18→StudentCNN with separate data loaders
(5) 3D comparison table (speed/size/accuracy)
(6) 3 figures + StudentCNN checkpoint saved

Usage:
    python scripts/gen_notebooks_85.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb85():
    """Build 85_optimization.ipynb (Quantization & Distillation)."""
    from nb85_content import build_nb85_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '85_optimization.ipynb')
    cells = build_nb85_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB85...')
    path85, count85 = build_nb85()
    print(f'NB85 generated: {path85} ({count85} cells)')
    print('\nNotebook generation complete.')
