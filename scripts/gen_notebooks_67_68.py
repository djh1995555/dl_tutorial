#!/usr/bin/env python3
"""Generate notebooks 67-68 (Autoencoder, VAE/VQ-VAE).

NB67: 67_autoencoder.ipynb       — KP 10.1-10.2 (自编码器 + 隐空间问题)
NB68: 68_vae_vqvae.ipynb         — KP 10.3-10.7 (VAE/VQ-VAE)  [placeholder]

Usage:
    python scripts/gen_notebooks_67_68.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb67():
    """Build 67_autoencoder.ipynb (KP 10.1-10.2)."""
    from nb67_content import build_nb67_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '67_autoencoder.ipynb')
    cells = build_nb67_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
    return path, cell_count


def build_nb68():
    """Build 68_vae_vqvae.ipynb (KP 10.3-10.7)."""
    # Placeholder — will be implemented by T02
    try:
        from nb68_content import build_nb68_cells
        NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '68_vae_vqvae.ipynb')
        cells = build_nb68_cells()
        nb = make_nb(cells)
        path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=55)
        return path, cell_count
    except ImportError:
        print('⚠️ nb68_content not yet implemented — skipping NB68')
        return None, 0


if __name__ == '__main__':
    print('Generating NB67...')
    path67, count67 = build_nb67()
    print(f'NB67 generated: {path67} ({count67} cells)')

    print('\nGenerating NB68...')
    path68, count68 = build_nb68()
    if path68:
        print(f'NB68 generated: {path68} ({count68} cells)')

    print('\nNotebook generation complete.')
