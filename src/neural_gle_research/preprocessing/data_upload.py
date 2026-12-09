# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [15]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 15 ----------------
from google.colab import files
import shutil, os
from pathlib import Path

DATA_DIR = Path("nsc_microscopy_data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Browser ka direct fast file-picker khulega
uploaded = files.upload()

for fname in uploaded.keys():
    dest = DATA_DIR / fname
    shutil.move(fname, dest)
    print(f"Uploaded & verified: {dest} ({dest.stat().st_size / (1024**2):.2f} MB)")
