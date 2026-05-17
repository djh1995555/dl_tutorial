#!/usr/bin/env python3
"""Generate notebook 83 (Baseline Model & Transfer Learning Training).

NB83 covers: (1) 项目背景 (2) 数据准备 with dual transform (32×32/224×224)
(3) SimpleCNN architecture + training (4) ResNet18 transfer learning + finetuning
(5) 训练曲线对比可视化 (6) Checkpoint 保存与验证 (7) 常见误区 (8) 训练技巧 T12-2

Usage:
    python scripts/gen_notebooks_83.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb83():
    """Build 83_baseline.ipynb (Baseline Model & Transfer Learning)."""
    from nb83_content import build_nb83_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '83_baseline.ipynb')
    cells = build_nb83_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB83...')
    path83, count83 = build_nb83()
    print(f'NB83 generated: {path83} ({count83} cells)')
    print('\nNotebook generation complete.')
