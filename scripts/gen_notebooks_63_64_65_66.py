#!/usr/bin/env python3
"""Generate notebooks 63-66 (AMP, Diagnostics, Hyperparameter Search, Practical Concerns).

NB63: 63_mixed_precision.ipynb     — KP 9.30 (混合精度训练)
NB64: 64_training_diagnostics.ipynb — KP 9.31-9.34, 9.43 (训练诊断)  [placeholder]
NB65: 65_hyperparameter_search.ipynb — KP 9.35-9.39 (超参数搜索)   [placeholder]
NB66: 66_practical_concerns.ipynb   — KP 9.40-9.42 (实践考量)      [placeholder]

Usage:
    python scripts/gen_notebooks_63_64_65_66.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb63():
    """Build 63_mixed_precision.ipynb (KP 9.30)."""
    from nb63_content import build_nb63_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '63_mixed_precision.ipynb')
    cells = build_nb63_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


def build_nb64():
    """Build 64_training_diagnostics.ipynb (KP 9.31-9.34, 9.43)."""
    # Placeholder — will be implemented by T02
    try:
        from nb64_content import build_nb64_cells
        NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '64_training_diagnostics.ipynb')
        cells = build_nb64_cells()
        nb = make_nb(cells)
        path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
        return path, cell_count
    except ImportError:
        print('⚠️ nb64_content not yet implemented — skipping NB64')
        return None, 0


def build_nb65():
    """Build 65_hyperparameter_search.ipynb (KP 9.35-9.39)."""
    # Placeholder — will be implemented by T03
    try:
        from nb65_content import build_nb65_cells
        NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '65_hyperparameter_search.ipynb')
        cells = build_nb65_cells()
        nb = make_nb(cells)
        path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
        return path, cell_count
    except ImportError:
        print('⚠️ nb65_content not yet implemented — skipping NB65')
        return None, 0


def build_nb66():
    """Build 66_practical_concerns.ipynb (KP 9.40-9.42)."""
    # Placeholder — will be implemented by T04
    try:
        from nb66_content import build_nb66_cells
        NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '66_practical_concerns.ipynb')
        cells = build_nb66_cells()
        nb = make_nb(cells)
        path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
        return path, cell_count
    except ImportError:
        print('⚠️ nb66_content not yet implemented — skipping NB66')
        return None, 0


if __name__ == '__main__':
    print('Generating NB63...')
    path63, count63 = build_nb63()
    print(f'NB63 generated: {path63} ({count63} cells)')

    print('\nGenerating NB64...')
    path64, count64 = build_nb64()
    if path64:
        print(f'NB64 generated: {path64} ({count64} cells)')

    print('\nGenerating NB65...')
    path65, count65 = build_nb65()
    if path65:
        print(f'NB65 generated: {path65} ({count65} cells)')

    print('\nGenerating NB66...')
    path66, count66 = build_nb66()
    if path66:
        print(f'NB66 generated: {path66} ({count66} cells)')

    print('\nNotebook generation complete.')
