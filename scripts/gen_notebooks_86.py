#!/usr/bin/env python3
"""Generate notebook 86 (模型导出与部署).

NB86 covers: (1) Load StudentCNN checkpoint from NB85
(2) ONNX export with dynamic_axes (input [batch,3,32,32])
(3) onnx.checker + ORT np.allclose(atol=1e-5) verification
(4) FastAPI /predict endpoint: base64 image → top-5 CIFAR-10 classifications
(5) Daemon thread server on port 8996 + test with CIFAR-10 samples
(6) 422 validation on bad input
(7) Dockerfile concept-only output
(8) 3 figures + 6 pitfall markers + T12-4 training tip

Usage:
    python scripts/gen_notebooks_86.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb86():
    """Build 86_deployment.ipynb (Model Export & Deployment)."""
    from nb86_content import build_nb86_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '86_deployment.ipynb')
    cells = build_nb86_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB86...')
    path86, count86 = build_nb86()
    print(f'NB86 generated: {path86} ({count86} cells)')
    print('\nNotebook generation complete.')
