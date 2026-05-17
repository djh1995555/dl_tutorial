#!/usr/bin/env python3
"""Generate NB93 — 部署展示与文档 (Deployment & Documentation)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, save_notebook
from nb93_content import build_nb93_cells

if __name__ == '__main__':
    cells = build_nb93_cells()
    nb = make_nb(cells)
    nb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'notebooks', '93_deployment.ipynb')
    save_notebook(nb, nb_path)
