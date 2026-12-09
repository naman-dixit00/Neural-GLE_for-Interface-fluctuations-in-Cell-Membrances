# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [30]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 30 ----------------
import numpy as np

INPUT_FILE = "neural_gle_nsc_results/cell11_modal_training_data.npz"

data = np.load(INPUT_FILE, allow_pickle=False)

print("=" * 70)
print("CELL 11 ARCHIVE — KEY AUDIT")
print("=" * 70)

print("\nAvailable keys:")
print(data.files)

print("\nArray details:")
for key in data.files:
    arr = data[key]
    print(f"{key:30s} | shape={arr.shape} | dtype={arr.dtype}")

data.close()
