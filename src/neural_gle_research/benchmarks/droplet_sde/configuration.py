# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [4]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 4 ----------------
# CELL 2: Imports and reproducibility configuration

import sys
import platform
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import gaussian_kde
from scipy.integrate import trapezoid

# Reproducibility
RANDOM_SEED = 20261130
rng = np.random.default_rng(RANDOM_SEED)

# Numerical precision and display
np.set_printoptions(
    precision=10,
    suppress=True,
    linewidth=120
)

# Plot configuration
plt.rcParams.update({
    "figure.figsize": (8, 5),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

# Output directory
OUTPUT_DIR = Path("experiment_1_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Record software versions
print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("NumPy:", np.__version__)
print("Matplotlib:", plt.matplotlib.__version__)

import scipy
print("SciPy:", scipy.__version__)

print("\nRandom seed:", RANDOM_SEED)
print("Output directory:", OUTPUT_DIR.resolve())
