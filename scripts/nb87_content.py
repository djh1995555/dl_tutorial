"""NB87 cell definitions — imported by gen_notebooks_87.py

Covers 文档展示与 Demo (NB87): project README, API docs with curl examples,
ONNX demo, pipeline visualization, demo results, pitfalls, training tips, exercises.

Training tips recap: T12-1 through T12-4
Pitfalls: 4+
Exercises: 3+ 'your turn 🎯' markers
Figures: 87_project_pipeline.png, 87_demo_results.png
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import md, code, FIG_DIR, PROJECT_ROOT


def build_nb87_cells():
    """Build all notebook cells for NB87 — documentation & demo."""
    cells = []

    # Load CIFAR-10 config for normalization params
    _this_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(os.path.dirname(_this_dir), "outputs", "cifar10_config.json")
    with open(config_path, "r") as f:
        cfg = json.load(f)
    cifar_mean = cfg["normalization"]["mean"]
    cifar_std = cfg["normalization"]["std"]

    # Load cell definitions from embedded JSON
    _cells_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks", "87_documentation.ipynb")
    with open(_cells_json, "r", encoding="utf-8") as f:
        nb_data = json.load(f)

    for cell in nb_data["cells"]:
        builder = md if cell["cell_type"] == "markdown" else code
        cells.append(builder(cell["source"]))

    return cells
