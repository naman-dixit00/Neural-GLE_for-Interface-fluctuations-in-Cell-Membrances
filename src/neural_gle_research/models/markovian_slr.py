# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [34]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 34 ----------------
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
# 7. DETERMINISTIC CONDITIONAL-MEAN PREDICTIONS
# ============================================================================

def slr_drift(X):

    X = np.asarray(X, dtype=np.float64)

    drift = np.zeros_like(X)

    for m in range(DIM):

        a0, a1, a3 = slr_coefficients[m]

        x = X[:, m]

        drift[:, m] = (
            a0
            + a1 * x
            + a3 * x**3
        )

    return drift


def slr_one_step_prediction(X):

    return X + DT * slr_drift(X)


slr_pred_train = slr_one_step_prediction(X_train)
slr_pred_validation = slr_one_step_prediction(X_validation)
slr_pred_test = slr_one_step_prediction(X_test)


# ============================================================================
# 8. LOAD AND RECOMPUTE NEURAL GLE ONE-STEP METRICS
# ============================================================================

def get_split_predictions(df, split_name):

    split_df = df[
        df["split"] == split_name
    ].copy()

    expected_rows = {
        "train": 30,
        "validation": 7,
        "test": 7
    }

    assert len(split_df) == expected_rows[split_name], (
        f"Unexpected number of {split_name} Neural GLE predictions."
    )

    targets = np.column_stack([
        split_df[f"mode_{mode}_target"].to_numpy(
            dtype=np.float64
        )
        for mode in ACTIVE_MODES
    ])

    predictions = np.column_stack([
        split_df[f"mode_{mode}_prediction"].to_numpy(
            dtype=np.float64
        )
        for mode in ACTIVE_MODES
    ])

    assert np.all(np.isfinite(targets))
    assert np.all(np.isfinite(predictions))

    return targets, predictions


ngle_split_results = {}

for split_name, expected_target in [
    ("train", Y_train),
    ("validation", Y_validation),
    ("test", Y_test)
]:

    targets, predictions = get_split_predictions(
        ngle_predictions_df, split_name
    )

    assert np.allclose(
        targets, expected_target, atol=1e-7
    ), f"Neural GLE {split_name} targets do not match this split."

    ngle_split_results[split_name] = {
        "target": targets,
        "prediction": predictions
    }


# ============================================================================
# 9. METRIC FUNCTIONS
# ============================================================================

def calculate_rmse(actual, predicted):

    return float(
        np.sqrt(np.mean((actual - predicted) ** 2))
    )


def calculate_mae(actual, predicted):

    return float(
        np.mean(np.abs(actual - predicted))
    )


slr_split_results = {
    "train": {
        "target": Y_train,
        "prediction": slr_pred_train
    },

    "validation": {
        "target": Y_validation,
        "prediction": slr_pred_validation
    },

    "test": {
        "target": Y_test,
        "prediction": slr_pred_test
    }
}


# Recompute all one-step metrics from saved predictions.
comparison_rows = []

split_labels = {
    "train": "Train (one-step)",
    "validation": "Validation (one-step)",
    "test": "Test (one-step)"
}

for split_name in ["train", "validation", "test"]:

    slr_result = slr_split_results[split_name]
    ngle_result = ngle_split_results[split_name]

    for metric_name, metric_function in [
        ("RMSE", calculate_rmse),
        ("MAE", calculate_mae)
    ]:

        slr_value = metric_function(
            slr_result["target"],
            slr_result["prediction"]
        )

        ngle_value = metric_function(
            ngle_result["target"],
            ngle_result["prediction"]
        )

        comparison_rows.append({
            "Window": split_labels[split_name],
            "Metric": metric_name,
            "SLR + EM": slr_value,
            "Neural GLE + Milstein": ngle_value,
            "SLR_minus_NGLE": slr_value - ngle_value
        })


# Verify Neural GLE recomputed RMSE against Cell 12 report.
for split_name in ["train", "validation", "test"]:

    recomputed_rmse = calculate_rmse(
        ngle_split_results[split_name]["target"],
        ngle_split_results[split_name]["prediction"]
    )

    report_rmse = float(
        ngle_report[f"{split_name}_rmse"]
    )

    assert np.isclose(
        recomputed_rmse,
        report_rmse,
        rtol=1e-5,
        atol=1e-6
    ), (
        f"Neural GLE {split_name} RMSE does not match Cell 12 report."
    )


# ============================================================================
# 10. EULER–MARUYAMA STOCHASTIC ROLLOUT
# ============================================================================

# Same test initialization as Cell 12:
# q[38] is the last observed state before the test targets.
#
# Euler–Maruyama:
#
# q[n+1] = q[n] + f(q[n])*DT + sigma*dW
#
# dW ~ Normal(0, DT)
#
# The baseline has independent noise for each mode.

rng_slr = np.random.default_rng(SEED)

slr_rollouts = np.full(
    (N_ROLLOUTS, len(Y_test) + 1, DIM),
    np.nan,
    dtype=np.float64
)

failed_rollout_paths = []

for r in range(N_ROLLOUTS):

    current = q[38].copy()

    slr_rollouts[r, 0, :] = current

    path_failed = False

    for step in range(len(Y_test)):

        dW = (
            rng_slr.standard_normal(DIM)
            * np.sqrt(DT)
        )

        drift = np.zeros(DIM)

        for m in range(DIM):

            a0, a1, a3 = slr_coefficients[m]

            x = current[m]

            drift[m] = (
                a0
                + a1 * x
                + a3 * x**3
            )

        # Exact, untamed Euler–Maruyama update.
        # No clipping or artificial stabilization is applied.
        with np.errstate(
            over="ignore",
            invalid="ignore",
            divide="ignore"
        ):

            next_state = (
                current
                + drift * DT
                + slr_sigmas * dW
            )

        if not np.all(np.isfinite(next_state)):

            path_failed = True
            failed_rollout_paths.append(r)
            break

        slr_rollouts[r, step + 1, :] = next_state

        current = next_state


n_failed = len(failed_rollout_paths)

print("\nEuler–Maruyama rollout audit")
print("-" * 78)
print("Requested trajectories:", N_ROLLOUTS)
print("Failed trajectories:", n_failed)
print("Completed trajectories:", N_ROLLOUTS - n_failed)


# Only calculate a full ensemble score when every trajectory completed.
if n_failed == 0:

    slr_rollout_mean = slr_rollouts[:, 1:, :].mean(axis=0)
    slr_rollout_std = slr_rollouts[:, 1:, :].std(axis=0)

    slr_rollout_rmse = calculate_rmse(
        Y_test, slr_rollout_mean
    )

    slr_rollout_mae = calculate_mae(
        Y_test, slr_rollout_mean
    )

else:

    # Keep the surviving trajectories for diagnostic plotting,
    # but do not report a survivor-only score as a fair rollout metric.
    with np.errstate(invalid="ignore"):

        slr_rollout_mean = np.nanmean(
            slr_rollouts[:, 1:, :], axis=0
        )

        slr_rollout_std = np.nanstd(
            slr_rollouts[:, 1:, :], axis=0
        )

    slr_rollout_rmse = np.nan
    slr_rollout_mae = np.nan


# ============================================================================
# 11. VERIFY SAVED NEURAL GLE MILSTEIN ROLLOUT
# ============================================================================

assert ngle_rollout_mean_all.shape == (8, DIM), (
    f"Unexpected Neural GLE rollout mean shape: "
    f"{ngle_rollout_mean_all.shape}"
)

assert ngle_rollout_std_all.shape == (8, DIM)

assert ngle_rollout_observed.shape == (7, DIM)

assert np.allclose(
    ngle_rollout_observed, Y_test
), "Neural GLE rollout and test observations do not align."

# First row is the initial condition at t=760 seconds.
ngle_rollout_mean = ngle_rollout_mean_all[1:, :]
ngle_rollout_std = ngle_rollout_std_all[1:, :]

ngle_rollout_rmse = calculate_rmse(
    Y_test, ngle_rollout_mean
)

ngle_rollout_mae = calculate_mae(
    Y_test, ngle_rollout_mean
)

assert np.isclose(
    ngle_rollout_rmse,
    float(ngle_report["milstein_rollout_rmse"]),
    rtol=1e-5,
    atol=1e-6
), "Saved Neural GLE rollout does not match Cell 12 report."


# ============================================================================
# 12. ADD ROLLOUT METRICS TO COMPARISON TABLE
# ============================================================================

comparison_rows.extend([
    {
        "Window": "Test (stochastic rollout)",
        "Metric": "RMSE",
        "SLR + EM": slr_rollout_rmse,
        "Neural GLE + Milstein": ngle_rollout_rmse,
        "SLR_minus_NGLE": slr_rollout_rmse - ngle_rollout_rmse
    },
    {
        "Window": "Test (stochastic rollout)",
        "Metric": "MAE",
        "SLR + EM": slr_rollout_mae,
        "Neural GLE + Milstein": ngle_rollout_mae,
        "SLR_minus_NGLE": slr_rollout_mae - ngle_rollout_mae
    }
])

comparison_df = pd.DataFrame(comparison_rows)


# ============================================================================
# 13. TRAINING RESIDUAL AUTOCORRELATION
# ============================================================================

# Important:
# This is the autocorrelation of one-step training residuals:
#
#   r(t) = observed next state - predicted next state
#
# It is not the stationary state autocorrelation of a simulated process.
# With only 7 held-out test observations, estimating a stationary
# state ACF would be unreliable.
#
# The training residual ACF is a useful diagnostic for remaining
# temporal dependence after each model's one-step prediction.

slr_train_residuals = (
    Y_train - slr_pred_train
)

ngle_train_residuals = (
    ngle_split_results["train"]["target"]
    - ngle_split_results["train"]["prediction"]
)


def calculate_acf(values, max_lag):

    values = np.asarray(
        values, dtype=np.float64
    )

    values = values - np.mean(values)

    denominator = np.dot(values, values)

    if denominator <= 1e-14:

        return np.full(
            max_lag + 1, np.nan
        )

    acf_values = np.empty(
        max_lag + 1, dtype=np.float64
    )

    for lag in range(max_lag + 1):

        numerator = np.dot(
            values[:len(values)-lag or None],
            values[lag:]
        )

        acf_values[lag] = numerator / denominator

    return acf_values


acf_max_lag = min(
    MAX_ACF_LAG,
    len(slr_train_residuals) - 2
)

acf_lags = np.arange(
    acf_max_lag + 1
)

acf_times = acf_lags * DT

slr_acf = np.zeros(
    (DIM, acf_max_lag + 1)
)

ngle_acf = np.zeros(
    (DIM, acf_max_lag + 1)
)

for m in range(DIM):

    slr_acf[m] = calculate_acf(
        slr_train_residuals[:, m],
        acf_max_lag
    )

    ngle_acf[m] = calculate_acf(
        ngle_train_residuals[:, m],
        acf_max_lag
    )


# ============================================================================
# 14. COMPARISON TABLE
# ============================================================================

print("\n" + "=" * 100)
print("MARKOVIAN SLR + EM  vs.  DIRECT NEURAL GLE + MILSTEIN")
print("=" * 100)

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nConstant diffusion estimates for SLR:")
for i, mode in enumerate(ACTIVE_MODES):

    print(
        f"Mode {mode}: sigma = {slr_sigmas[i]:.8f}"
    )

print("\nRollout stability:")
print("Failed SLR EM trajectories:", n_failed)


# ============================================================================
# 15. PLOT — RMSE AND MAE COMPARISON
# ============================================================================

plot_windows = [
    "Train (one-step)",
    "Validation (one-step)",
    "Test (one-step)",
    "Test (stochastic rollout)"
]

metric_lookup = {
    (row["Window"], row["Metric"]): row
    for _, row in comparison_df.iterrows()
}

fig, axes = plt.subplots(
    1, 2, figsize=(14, 5)
)

x = np.arange(len(plot_windows))
width = 0.36

for ax, metric_name in zip(
    axes, ["RMSE", "MAE"]
):

    slr_values = [
        metric_lookup[(window, metric_name)]["SLR + EM"]
        for window in plot_windows
    ]

    ngle_values = [
        metric_lookup[(window, metric_name)][
            "Neural GLE + Milstein"
        ]
        for window in plot_windows
    ]

    ax.bar(
        x - width/2,
        slr_values,
        width,
        color="#d9534f",
        label="Markovian SLR + EM"
    )

    ax.bar(
        x + width/2,
        ngle_values,
        width,
        color="#2b6cb0",
        label="Direct Neural GLE + Milstein"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Train", "Validation", "Test", "Test rollout"],
        rotation=15
    )

    ax.set_ylabel(metric_name)
    ax.set_title(f"{metric_name} comparison")
    ax.grid(axis="y", alpha=0.25)

    ax.legend(fontsize=8)

fig.suptitle(
    "Neural Stem-Cell Membrane Modes [4, 1, 2]: "
    "SLR + EM vs Neural GLE + Milstein"
)

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUT_DIR,
        "cell12B_slr_vs_neural_gle_metrics.png"
    ),
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================================
# 16. PLOT — TEST ROLLOUT COMPARISON
# ============================================================================

test_times = time_all[39:46]

fig, axes = plt.subplots(
    DIM, 1,
    figsize=(11, 9),
    sharex=True
)

for m, mode in enumerate(ACTIVE_MODES):

    ax = axes[m]

    ax.plot(
        test_times,
        Y_test[:, m],
        color="black",
        marker="o",
        linewidth=2,
        label="Observed test"
    )

    if n_failed == 0:

        ax.plot(
            test_times,
            slr_rollout_mean[:, m],
            color="#d9534f",
            linestyle="--",
            marker="s",
            label="SLR + EM mean"
        )

        ax.fill_between(
            test_times,
            slr_rollout_mean[:, m] - slr_rollout_std[:, m],
            slr_rollout_mean[:, m] + slr_rollout_std[:, m],
            color="#d9534f",
            alpha=0.15,
            label="SLR ±1 SD"
        )

    elif np.any(np.isfinite(slr_rollout_mean[:, m])):

        ax.plot(
            test_times,
            slr_rollout_mean[:, m],
            color="#d9534f",
            linestyle="--",
            marker="s",
            label="SLR + EM surviving-path mean"
        )

    ax.plot(
        test_times,
        ngle_rollout_mean[:, m],
        color="#2b6cb0",
        linestyle="--",
        marker="^",
        label="Neural GLE + Milstein mean"
    )

    ax.fill_between(
        test_times,
        ngle_rollout_mean[:, m] - ngle_rollout_std[:, m],
        ngle_rollout_mean[:, m] + ngle_rollout_std[:, m],
        color="#2b6cb0",
        alpha=0.15,
        label="Neural GLE ±1 SD"
    )

    ax.set_ylabel(f"Mode {mode}")
    ax.grid(alpha=0.25)

    if m == 0:
        ax.legend(fontsize=8, ncol=2)

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "Test-Window Stochastic Rollout: SLR + EM vs Neural GLE + Milstein"
)

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUT_DIR,
        "cell12B_slr_vs_neural_gle_rollout.png"
    ),
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================================
# 17. PLOT — TRAINING RESIDUAL AUTOCORRELATION C_r(tau)
# ============================================================================

fig, axes = plt.subplots(
    DIM, 1,
    figsize=(10, 9),
    sharex=True
)

confidence_bound = (
    1.96 / np.sqrt(len(slr_train_residuals))
)

for m, mode in enumerate(ACTIVE_MODES):

    ax = axes[m]

    ax.axhline(
        0.0,
        color="black",
        linewidth=0.8
    )

    ax.axhspan(
        -confidence_bound,
        confidence_bound,
        color="gray",
        alpha=0.15,
        label="Approx. 95% white-noise bounds"
    )

    ax.plot(
        acf_times,
        slr_acf[m],
        marker="o",
        color="#d9534f",
        label="SLR residual ACF"
    )

    ax.plot(
        acf_times,
        ngle_acf[m],
        marker="s",
        color="#2b6cb0",
        label="Neural GLE residual ACF"
    )

    ax.set_ylabel(f"Mode {mode}")
    ax.grid(alpha=0.25)

    if m == 0:
        ax.legend(fontsize=8)

axes[-1].set_xlabel("Lag (seconds)")

fig.suptitle(
    "Training Innovation Autocorrelation "
    r"$C_r(\tau)$ — SLR vs Direct Neural GLE"
)

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUT_DIR,
        "cell12B_residual_autocorrelation.png"
    ),
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================================
# 18. SAVE COEFFICIENT TABLE
# ============================================================================

coefficient_df = pd.DataFrame({

    "mode": ACTIVE_MODES,

    "a0": slr_coefficients[:, 0],

    "a1": slr_coefficients[:, 1],

    "a3": slr_coefficients[:, 2],

    "sigma": slr_sigmas,

    "independent_mode": [True] * DIM,

    "memory_terms": [0] * DIM,

    "cross_mode_coupling": [False] * DIM

})

coefficient_df.to_csv(
    os.path.join(
        OUT_DIR,
        "cell12B_slr_coefficients.csv"
    ),
    index=False
)


# ============================================================================
# 19. SAVE PREDICTIONS
# ============================================================================

prediction_records = []

for split_name in [
    "train", "validation", "test"
]:

    slr_result = slr_split_results[split_name]
    ngle_result = ngle_split_results[split_name]

    for row_index in range(
        len(slr_result["target"])
    ):

        record = {
            "split": split_name,
            "transition_index": row_index
        }

        for m, mode in enumerate(ACTIVE_MODES):

            record[f"mode_{mode}_target"] = (
                slr_result["target"][row_index, m]
            )

            record[f"mode_{mode}_slr_prediction"] = (
                slr_result["prediction"][row_index, m]
            )

            record[f"mode_{mode}_ngle_prediction"] = (
                ngle_result["prediction"][row_index, m]
            )

        prediction_records.append(record)


pd.DataFrame(
    prediction_records
).to_csv(
    os.path.join(
        OUT_DIR,
        "cell12B_one_step_predictions.csv"
    ),
    index=False
)


# ============================================================================
# 20. SAVE ROLLOUTS AND METRICS
# ============================================================================

np.savez_compressed(
    os.path.join(
        OUT_DIR,
        "cell12B_slr_em_rollouts.npz"
    ),

    rollouts=slr_rollouts,

    rollout_mean=slr_rollout_mean,

    rollout_std=slr_rollout_std,

    observed_test=Y_test,

    failed_paths=np.asarray(
        failed_rollout_paths, dtype=int
    ),

    active_modes=np.asarray(
        ACTIVE_MODES, dtype=int
    )
)


comparison_df.to_csv(
    os.path.join(
        OUT_DIR,
        "cell12B_comparison_table.csv"
    ),
    index=False
)


summary = {

    "experiment": "Experiment 1 — Markovian SLR baseline",

    "baseline_model": (
        "Uncoupled mode-wise cubic stochastic differential equation"
    ),

    "baseline_integrator": "Euler-Maruyama",

    "drift_equation": "a0 + a1*q + a3*q^3",

    "diffusion": "Constant diagonal diffusion",

    "memory": "Zero",

    "cross_mode_coupling": False,

    "active_modes": ACTIVE_MODES,

    "dt_seconds": DT,

    "train_transitions": 30,

    "validation_transitions": 7,

    "test_transitions": 7,

    "slr_coefficients": slr_coefficients.tolist(),

    "slr_sigma": slr_sigmas.tolist(),

    "slr_rollout_requested": N_ROLLOUTS,

    "slr_rollout_failures": int(n_failed),

    "slr_rollout_rmse": (
        None if not np.isfinite(slr_rollout_rmse)
        else float(slr_rollout_rmse)
    ),

    "slr_rollout_mae": (
        None if not np.isfinite(slr_rollout_mae)
        else float(slr_rollout_mae)
    ),

    "neural_gle_rollout_rmse": float(
        ngle_rollout_rmse
    ),

    "neural_gle_rollout_mae": float(
        ngle_rollout_mae
    ),

    "acf_type": "Training one-step residual autocorrelation",

    "acf_max_lag": int(acf_max_lag),

    "solver_info": slr_solver_info,

    "scientific_caveat": (
        "Residual ACF is not a stationary state autocorrelation. "
        "The short single-trajectory record limits robust inference."
    )
}


with open(
    os.path.join(
        OUT_DIR,
        "cell12B_report.json"
    ),
    "w"
) as f:

    json.dump(summary, f, indent=2)


# ============================================================================
# 21. FINAL AUDIT
# ============================================================================

print("\n" + "=" * 78)
print("CELL 12B COMPLETED")
print("=" * 78)

print("Baseline: Uncoupled Markovian SLR")
print("Integrator: Euler–Maruyama")
print("Modes:", ACTIVE_MODES)

print("\nDrift:")
print("f_i(q_i) = a0_i + a1_i*q_i + a3_i*q_i^3")

print("\nMemory: zero")
print("Cross-mode coupling: zero")
print("Diffusion: constant and diagonal")

print("\nTrain / Validation / Test:")
print("30 / 7 / 7 transitions")

print("\nSLR one-step metrics:")
for split_name in [
    "train", "validation", "test"
]:

    target = slr_split_results[split_name]["target"]
    prediction = slr_split_results[split_name]["prediction"]

    print(
        f"{split_name:12s} | "
        f"RMSE={calculate_rmse(target, prediction):.6f} | "
        f"MAE={calculate_mae(target, prediction):.6f}"
    )

print("\nNeural GLE + Milstein one-step metrics:")
for split_name in [
    "train", "validation", "test"
]:

    target = ngle_split_results[split_name]["target"]
    prediction = ngle_split_results[split_name]["prediction"]

    print(
        f"{split_name:12s} | "
        f"RMSE={calculate_rmse(target, prediction):.6f} | "
        f"MAE={calculate_mae(target, prediction):.6f}"
    )

print("\nSLR + EM rollout:")
print("RMSE:", slr_rollout_rmse)
print("MAE:", slr_rollout_mae)
print("Failed paths:", n_failed)

print("\nNeural GLE + Milstein rollout:")
print("RMSE:", ngle_rollout_rmse)
print("MAE:", ngle_rollout_mae)

print("\nSaved outputs:")
print("1. cell12B_comparison_table.csv")
print("2. cell12B_slr_coefficients.csv")
print("3. cell12B_one_step_predictions.csv")
print("4. cell12B_slr_em_rollouts.npz")
print("5. cell12B_report.json")
print("6. cell12B_slr_vs_neural_gle_metrics.png")
print("7. cell12B_slr_vs_neural_gle_rollout.png")
print("8. cell12B_residual_autocorrelation.png")

print("\nEXPERIMENT 1 — MARKOVIAN BASELINE AUDIT FINISHED.")
print("=" * 78)

# ============================================================================
# END CELL 12B
# ============================================================================
