import os
from pathlib import Path

try:
    _ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    _ROOT_DIR = Path("/content")

os.chdir(_ROOT_DIR)

# ============================================================================
# CELL 12B — MARKOVIAN SLR + EULER–MARUYAMA BASELINE
#
# Compared against:
#   Cell 12: Direct Neural GLE + Diagonal Milstein
#
# Same:
#   Dataset: cell11_modal_training_data.npz
#   Modes: [4, 1, 2]
#   Train transitions: 30
#   Validation transitions: 7
#   Test transitions: 7
#   Sampling interval: 20 seconds
#
# Baseline:
#   Independent mode-wise cubic drift:
#       dq_i = (a0_i + a1_i*q_i + a3_i*q_i^3)dt
#              + sigma_i*dW_i
#
#   Constant diagonal diffusion
#   Zero memory
#   Zero cross-mode coupling
#   Euler–Maruyama integration
# ============================================================================

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import lsq_linear


# ============================================================================
# 0. CONFIGURATION
# ============================================================================

OUT_DIR = "neural_gle_nsc_results"

INPUT_FILE = os.path.join(
    OUT_DIR, "cell11_modal_training_data.npz"
)

NGLE_REPORT_FILE = os.path.join(
    OUT_DIR, "cell12_report.json"
)

NGLE_PREDICTIONS_FILE = os.path.join(
    OUT_DIR, "cell12_predictions.csv"
)

NGLE_ROLLOUT_FILE = os.path.join(
    OUT_DIR, "cell12_milstein_rollouts.npz"
)

DT = 20.0

ACTIVE_MODES = [4, 1, 2]
DIM = len(ACTIVE_MODES)

N_ROLLOUTS = 30
SEED = 20261330

MAX_ACF_LAG = 8

os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================================
# 1. VERIFY REQUIRED CELL 12 ARTIFACTS
# ============================================================================

required_files = [
    INPUT_FILE,
    NGLE_REPORT_FILE,
    NGLE_PREDICTIONS_FILE,
    NGLE_ROLLOUT_FILE
]

for path in required_files:

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Required Cell 12 artifact not found: {path}\n"
            "Run Cell 11 and Cell 12 successfully before Cell 12B."
        )


# ============================================================================
# 2. LOAD EXACT SAME DATASET
# ============================================================================

with np.load(INPUT_FILE, allow_pickle=False) as data:

    q_all = np.asarray(
        data["q_standardized"], dtype=np.float64
    )

    q_train_saved = np.asarray(
        data["q_train"], dtype=np.float64
    )

    q_validation_saved = np.asarray(
        data["q_validation"], dtype=np.float64
    )

    q_test_saved = np.asarray(
        data["q_test"], dtype=np.float64
    )

    time_all = np.asarray(
        data["time_seconds"], dtype=np.float64
    )

    training_indices = np.asarray(
        data["training_indices"], dtype=int
    )

    validation_indices = np.asarray(
        data["validation_indices"], dtype=int
    )

    test_indices = np.asarray(
        data["test_indices"], dtype=int
    )


with open(NGLE_REPORT_FILE, "r") as f:
    ngle_report = json.load(f)


ngle_predictions_df = pd.read_csv(
    NGLE_PREDICTIONS_FILE
)


with np.load(
    NGLE_ROLLOUT_FILE,
    allow_pickle=False
) as data:

    ngle_rollout_mean_all = np.asarray(
        data["rollout_mean"], dtype=np.float64
    )

    ngle_rollout_std_all = np.asarray(
        data["rollout_std"], dtype=np.float64
    )

    ngle_rollout_observed = np.asarray(
        data["observed_test"], dtype=np.float64
    )


# ============================================================================
# 3. DATA INTEGRITY CHECKS
# ============================================================================

assert q_all.shape == (46, 8), (
    f"Unexpected full modal state shape: {q_all.shape}"
)

assert q_train_saved.shape == (32, 8)
assert q_validation_saved.shape == (7, 8)
assert q_test_saved.shape == (7, 8)

assert len(time_all) == 46

assert np.all(np.isfinite(q_all))
assert np.all(np.isfinite(time_all))

assert np.allclose(
    np.diff(time_all), DT
), "Time interval differs from 20 seconds."

assert np.allclose(q_train_saved, q_all[:32])
assert np.allclose(q_validation_saved, q_all[32:39])
assert np.allclose(q_test_saved, q_all[39:46])

assert np.array_equal(
    training_indices, np.arange(32)
)

assert np.array_equal(
    validation_indices, np.arange(32, 39)
)

assert np.array_equal(
    test_indices, np.arange(39, 46)
)

assert ngle_report.get(
    "active_modes"
) == ACTIVE_MODES, (
    "Cell 12 report does not use the expected active modes."
)

assert ngle_report.get(
    "train_transitions"
) == 30

assert ngle_report.get(
    "validation_transitions"
) == 7

assert ngle_report.get(
    "test_transitions"
) == 7


# Select the same three modes as Cell 12.
q = q_all[:, ACTIVE_MODES]

assert q.shape == (46, DIM)

print("=" * 78)
print("CELL 12B — MARKOVIAN SLR + EULER–MARUYAMA")
print("=" * 78)

print("Dataset loaded and verified.")
print("Modes:", ACTIVE_MODES)
print("Sampling interval:", DT, "seconds")
print("Full state:", q.shape)


# ============================================================================
# 4. EXACT SAME TRANSITION INDICES AS CELL 12
# ============================================================================

# Two-lag history in Cell 12 requires its first training
# transition to start at observation index 1.

X_train = q[1:31]
Y_train = q[2:32]

X_validation = q[31:38]
Y_validation = q[32:39]

X_test = q[38:45]
Y_test = q[39:46]

assert X_train.shape == (30, DIM)
assert Y_train.shape == (30, DIM)

assert X_validation.shape == (7, DIM)
assert Y_validation.shape == (7, DIM)

assert X_test.shape == (7, DIM)
assert Y_test.shape == (7, DIM)

print("\nExact transition split verified:")
print("Train:", X_train.shape[0], "transitions")
print("Validation:", X_validation.shape[0], "transitions")
print("Test:", X_test.shape[0], "transitions")


# ============================================================================
# 5. FIT UNCOUPLED MARKOVIAN CUBIC SLR
# ============================================================================

# Drift model:
#
#       f_i(q_i) = a0_i + a1_i*q_i + a3_i*q_i^3
#
# Constraints:
#       a1_i <= 0
#       a3_i <= 0
#
# Intercept a0_i remains unconstrained.
#
# Each mode is independently fitted:
#       No cross-mode coupling.
#       No memory terms.

slr_coefficients = []
slr_sigmas = []
slr_solver_info = []

for m in range(DIM):

    x = X_train[:, m]

    observed_rate = (
        Y_train[:, m] - X_train[:, m]
    ) / DT

    # Cubic polynomial design matrix.
    A = np.column_stack([
        np.ones_like(x),
        x,
        x ** 3
    ])

    # Column scaling improves numerical conditioning.
    column_scales = np.linalg.norm(A, axis=0)

    column_scales = np.maximum(
        column_scales, 1e-12
    )

    A_scaled = A / column_scales

    # Since the scales are positive, the coefficient
    # sign constraints remain unchanged.
    lower_bounds = np.array([
        -np.inf, -np.inf, -np.inf
    ])

    upper_bounds = np.array([
        np.inf, 0.0, 0.0
    ])

    result = lsq_linear(
        A_scaled,
        observed_rate,
        bounds=(lower_bounds, upper_bounds),
        method="trf",
        tol=1e-12,
        max_iter=1000
    )

    if not result.success:
        raise RuntimeError(
            f"SLR fit failed for mode {ACTIVE_MODES[m]}: "
            f"{result.message}"
        )

    # Convert coefficients back to original design scaling.
    coefficients = result.x / column_scales

    a0, a1, a3 = coefficients

    # Residuals in state-increment units.
    predicted_rate = A @ coefficients

    residuals = (
        Y_train[:, m] - X_train[:, m]
        - predicted_rate * DT
    )

    # Constant diffusion estimate:
    #
    # std(residual increment) = sigma * sqrt(DT)
    #
    sigma = float(
        np.std(residuals, ddof=1) / np.sqrt(DT)
    )

    if not np.isfinite(sigma):
        raise RuntimeError(
            f"Invalid diffusion estimate for mode {ACTIVE_MODES[m]}"
        )

    if sigma < 0:
        raise RuntimeError("Negative diffusion estimate.")

    slr_coefficients.append(coefficients)
    slr_sigmas.append(sigma)

    slr_solver_info.append({
        "mode": int(ACTIVE_MODES[m]),
        "success": bool(result.success),
        "status": int(result.status),
        "cost": float(result.cost),
        "optimality": float(result.optimality),
        "iterations": int(result.nit)
    })


slr_coefficients = np.asarray(
    slr_coefficients, dtype=np.float64
)

slr_sigmas = np.asarray(
    slr_sigmas, dtype=np.float64
)

print("\nFitted SLR coefficients")
print("-" * 78)

for i, mode in enumerate(ACTIVE_MODES):

    a0, a1, a3 = slr_coefficients[i]

    print(
        f"Mode {mode}: "
        f"a0={a0:.8f}, "
        f"a1={a1:.8f}, "
        f"a3={a3:.8f}, "
        f"sigma={slr_sigmas[i]:.8f}"
    )


# ============================================================================
# 6. VERIFY COEFFICIENT CONSTRAINTS
# ============================================================================

assert np.all(
    slr_coefficients[:, 1] <= 1e-10
), "Linear restoring coefficient constraint violated."

assert np.all(
    slr_coefficients[:, 2] <= 1e-10
), "Cubic restoring coefficient constraint violated."

assert np.all(np.isfinite(slr_coefficients))
assert np.all(np.isfinite(slr_sigmas))

print("\nCoefficient constraints verified.")




# ============================================================================
# ADDED SETUP: SAVE TRAINING STATE FOR SEPARATE TEST PROCESS
# ============================================================================

try:
    import cloudpickle
except ImportError as exc:
    raise ImportError(
        "Checkpoint transfer requires cloudpickle. "
        "Install it using: %pip install cloudpickle"
    ) from exc


_REQUIRED_TRANSFER_NAMES = ('ACTIVE_MODES', 'DIM', 'DT', 'MAX_ACF_LAG', 'N_ROLLOUTS', 'OUT_DIR', 'SEED', 'X_test', 'X_train', 'X_validation', 'Y_test', 'Y_train', 'Y_validation', 'ngle_predictions_df', 'ngle_report', 'ngle_rollout_mean_all', 'ngle_rollout_observed', 'ngle_rollout_std_all', 'q', 'slr_coefficients', 'slr_sigmas', 'slr_solver_info', 'time_all')


_MISSING_TRANSFER_NAMES = sorted(
    set(_REQUIRED_TRANSFER_NAMES) - set(globals())
)

if _MISSING_TRANSFER_NAMES:

    raise RuntimeError(
        "Cannot create test checkpoint. "
        f"Missing training variables: {_MISSING_TRANSFER_NAMES}"
    )


_TRANSFER_STATE = {
    name: globals()[name]
    for name in _REQUIRED_TRANSFER_NAMES
}


_TRANSFER_FILE = os.path.join(
    OUT_DIR,
    "slr_transfer_state.pkl"
)


with open(_TRANSFER_FILE, "wb") as _stream:

    cloudpickle.dump(
        _TRANSFER_STATE,
        _stream
    )


# Verify that the checkpoint can be loaded again.

with open(_TRANSFER_FILE, "rb") as _stream:

    _TRANSFER_VERIFY = cloudpickle.load(_stream)


if set(_TRANSFER_VERIFY) != set(_REQUIRED_TRANSFER_NAMES):

    raise RuntimeError(
        "Checkpoint round-trip verification failed."
    )


print(
    "\nTraining checkpoint saved and verified:",
    _TRANSFER_FILE
)


del (
    _TRANSFER_STATE,
    _TRANSFER_VERIFY,
    _REQUIRED_TRANSFER_NAMES,
    _MISSING_TRANSFER_NAMES,
    _TRANSFER_FILE,
    _stream
)

# ============================================================================
# END CHECKPOINT SAVE
# ============================================================================
