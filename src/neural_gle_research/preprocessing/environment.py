# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [14]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 14 ----------------
# CELL 2 — ENVIRONMENT

# NOTEBOOK MAGIC DISABLED: %pip install -q numpy scipy matplotlib pandas
# NOTEBOOK MAGIC DISABLED: %pip install -q tifffile imagecodecs scikit-image

import os
import sys
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import tifffile

from skimage import filters, measure, morphology
from scipy.ndimage import gaussian_filter

import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 20261201

np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(1)

OUTPUT_DIR = Path("neural_gle_nsc_results")
OUTPUT_DIR.mkdir(exist_ok=True)

DATA_DIR = Path("neural_gle_nsc_data")
DATA_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.2,
})

print("Python:", sys.version)
print("Platform:", platform.platform())
print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("PyTorch:", torch.__version__)
print("Tifffile:", tifffile.__version__)

print("Random seed:", SEED)
print("Output:", OUTPUT_DIR.resolve())
