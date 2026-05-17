#!/usr/bin/env python3
"""Generate notebooks 71-73 (Diffusion, Latent Diffusion/SD, Diffusers practical).

NB71: 71_diffusion.ipynb          — KP 10.16-10.20 (DDPM, DDIM, Noise Schedules)
NB72: 72_latent_diffusion.ipynb   — KP 10.21-10.27 (LDM, SD, CFG, ControlNet, LoRA, CLIP, VLM)
NB73: 73_diffusers.ipynb          — KP 10.28-10.30 (Diffusers practical, Evaluation, Ethics)

Usage:
    python scripts/gen_notebooks_71_73.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import make_nb, md, code, FIG_DIR, PROJECT_ROOT, save_notebook


def build_nb71():
    """Build 71_diffusion.ipynb (KP 10.16-10.20)."""
    from nb71_content import build_nb71_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '71_diffusion.ipynb')
    cells = build_nb71_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=60)
    return path, cell_count


def build_nb72():
    """Build 72_latent_diffusion.ipynb (KP 10.21-10.27)."""
    from nb72_content import build_nb72_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '72_latent_diffusion.ipynb')
    cells = build_nb72_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=60)
    return path, cell_count


def build_nb73():
    """Build 73_diffusers.ipynb (KP 10.28-10.30)."""
    from nb73_content import build_nb73_cells
    NB_PATH = os.path.join(PROJECT_ROOT, 'notebooks', '73_diffusers.ipynb')
    cells = build_nb73_cells()
    nb = make_nb(cells)
    path, cell_count = save_notebook(nb, NB_PATH, cell_count_warn=60)
    return path, cell_count


if __name__ == '__main__':
    print('Generating NB71...')
    path71, count71 = build_nb71()
    print(f'NB71 generated: {path71} ({count71} cells)')

    print('\nGenerating NB72...')
    path72, count72 = build_nb72()
    print(f'NB72 generated: {path72} ({count72} cells)')

    print('\nGenerating NB73...')
    path73, count73 = build_nb73()
    print(f'NB73 generated: {path73} ({count73} cells)')

    print('\nNotebook generation complete.')
