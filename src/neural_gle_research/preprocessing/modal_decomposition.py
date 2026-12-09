# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [29]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 29 ----------------
# ============================================================
# CELL 11
# SPATIAL MODAL DECOMPOSITION
# AND STOCHASTIC MEMORY DIAGNOSTICS
#
# Dataset:
# Drosophila neural stem-cell membrane fluctuations
#
# Selected configuration:
# MODERATE
#
# Observable:
# H(s,t)
#
# Spatial representation:
# DCT-II for an open interface
#
# Diagnostics:
# 1. Modal energy and reconstruction
# 2. Autocorrelation
# 3. Cross-modal correlations
# 4. Zero-increment / quantization audit
# 5. Conditional-history prediction
# 6. Strict temporal train/validation/test split
#
# NO Neural GLE training in this cell.
# ============================================================


# ============================================================
# 0. IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import json
import warnings
import math

from pathlib import Path
from scipy.fft import dct, idct
from scipy.stats import t as student_t


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT_DIR = Path(OUTPUT_DIR)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

INPUT_NPZ = (
    OUTPUT_DIR / "cell10C_subpixel_interface_data.npz"
)

PRIMARY_CONFIG = "moderate"

FRAME_INTERVAL_S = 20.0

TRAIN_END = 32

VALIDATION_END = 39

TOTAL_FRAMES = 46

MAX_COSINE_MODES = 8

TARGET_ENERGY_CAPTURE = 0.95

MAX_ACF_LAG = 10

RIDGE_REGULARIZATION = 1.0

ENDPOINT_EXCLUSION = 3

RANDOM_SEED = 20261201

np.random.seed(RANDOM_SEED)


# ============================================================
# 2. INPUT FILE VERIFICATION
# ============================================================

assert INPUT_NPZ.exists(), (
    f"Missing Cell 10C output: {INPUT_NPZ}"
)

print("=" * 72)
print("CELL 11 — MODAL DECOMPOSITION AND MEMORY AUDIT")
print("=" * 72)

print("Input:", INPUT_NPZ)

print("Selected configuration:", PRIMARY_CONFIG)


# ============================================================
# 3. LOAD CELL 10C DATA
# ============================================================

with np.load(
    INPUT_NPZ,
    allow_pickle=False
) as data:

    required_keys = [
        "configuration_names",
        "H",
        "H_continuous",
        "contours",
        "reference_contour",
        "arc_length",
        "time_minutes",
        "integer_offsets",
        "subpixel_offsets",
        "interpolation_valid"
    ]

    for key in required_keys:

        assert key in data.files, (
            f"Missing NPZ field: {key}"
        )


    configuration_names = [
        str(v)
        for v in data["configuration_names"].tolist()
    ]

    H_all_configurations = data["H"].copy()

    H_continuous_configurations = (
        data["H_continuous"].copy()
    )

    contours_all_configurations = (
        data["contours"].copy()
    )

    reference_contour = (
        data["reference_contour"].copy()
    )

    arc_length_all = (
        data["arc_length"].copy()
    )

    time_minutes_all = (
        data["time_minutes"].copy()
    )

    integer_offsets_all = (
        data["integer_offsets"].copy()
    )

    subpixel_offsets_all = (
        data["subpixel_offsets"].copy()
    )

    interpolation_valid_all = (
        data["interpolation_valid"].copy()
    )


assert PRIMARY_CONFIG in configuration_names

assert H_all_configurations.shape == (
    3, 46, 100
)

assert len(time_minutes_all) == 46

assert len(arc_length_all) == 100


# ------------------------------------------------------------
# Find selected configuration
# ------------------------------------------------------------

CONFIG_INDEX = configuration_names.index(
    PRIMARY_CONFIG
)

H_original = H_all_configurations[
    CONFIG_INDEX
].copy()

H_continuous = H_continuous_configurations[
    CONFIG_INDEX
].copy()

selected_contours = contours_all_configurations[
    CONFIG_INDEX
].copy()

integer_offsets = integer_offsets_all[
    CONFIG_INDEX
].copy()

subpixel_offsets = subpixel_offsets_all[
    CONFIG_INDEX
].copy()

interpolation_valid = interpolation_valid_all[
    CONFIG_INDEX
].copy()


print("\nConfiguration selection verified.")

print("Available:", configuration_names)

print("Selected:", PRIMARY_CONFIG)

print("Original H shape:", H_original.shape)


# ============================================================
# 4. INPUT QUALITY VALIDATION
# ============================================================

assert H_original.shape == (
    TOTAL_FRAMES, 100
)

assert H_continuous.shape == (
    57, 100
)

assert selected_contours.shape == (
    57, 100, 2
)

# The first and last three points were intentionally excluded.
valid_spatial_indices = np.arange(
    ENDPOINT_EXCLUSION,
    H_original.shape[1] - ENDPOINT_EXCLUSION
)

H = H_original[
    :,
    valid_spatial_indices
].copy()

s = arc_length_all[
    valid_spatial_indices
].copy()

assert H.shape == (
    TOTAL_FRAMES, 94
)

assert np.all(
    np.isfinite(H)
), (
    "Unexpected missing values within the retained spatial domain."
)

assert np.all(
    np.diff(s) > 0
)

assert len(s) == H.shape[1]

print("\nEndpoint exclusion completed.")

print("Retained spatial samples:", H.shape[1])

print("H(s,t) shape:", H.shape)

print("Spatial units: pixels")

print("Temporal interval:", FRAME_INTERVAL_S, "seconds")


# ============================================================
# 5. QUANTIZATION AND STICKING AUDIT
# ============================================================

# This is important because Cell 10C produced a
# substantial integer-valued fraction.

integer_fraction = float(
    np.mean(
        np.abs(
            subpixel_offsets[
                :TOTAL_FRAMES,
                valid_spatial_indices
            ]
            -
            np.rint(
                subpixel_offsets[
                    :TOTAL_FRAMES,
                    valid_spatial_indices
                ]
            )
        ) < 1e-8
    )
)

# Fraction of near-zero temporal changes in H.
delta_H = np.diff(
    H,
    axis=0
)

zero_increment_fraction = float(
    np.mean(
        np.abs(delta_H) < 1e-8
    )
)

# Fraction of valid parabolic estimates.
valid_subpixel_fraction = float(
    np.mean(
        interpolation_valid[
            1:TOTAL_FRAMES,
            valid_spatial_indices
        ]
    )
)

print("\nQUANTIZATION AUDIT")
print("-" * 55)

print(
    "Integer-valued offset fraction:",
    integer_fraction
)

print(
    "Zero-increment fraction:",
    zero_increment_fraction
)

print(
    "Valid subpixel interpolation fraction:",
    valid_subpixel_fraction
)


# ============================================================
# 6. STRICT TEMPORAL SPLIT
# ============================================================

assert 0 < TRAIN_END < VALIDATION_END < TOTAL_FRAMES

train_indices = np.arange(
    0, TRAIN_END
)

validation_indices = np.arange(
    TRAIN_END, VALIDATION_END
)

test_indices = np.arange(
    VALIDATION_END, TOTAL_FRAMES
)

print("\nTEMPORAL DATA SPLIT")
print("-" * 55)

print(
    "Training:",
    train_indices[0],
    "to",
    train_indices[-1],
    "| N =",
    len(train_indices)
)

print(
    "Validation:",
    validation_indices[0],
    "to",
    validation_indices[-1],
    "| N =",
    len(validation_indices)
)

print(
    "Test:",
    test_indices[0],
    "to",
    test_indices[-1],
    "| N =",
    len(test_indices)
)


# ============================================================
# 7. OPEN-CURVE COSINE MODE DECOMPOSITION
# ============================================================

# DCT-II does not impose periodic endpoint wrapping.
#
# The selected spatial samples form an open interface.
#
# Orthogonal DCT coefficients:
# q_k(t) = DCT-II[H(s,t)]_k

modal_coefficients_all = dct(
    H,
    type=2,
    axis=1,
    norm="ortho"
)

assert modal_coefficients_all.shape == H.shape


# ------------------------------------------------------------
# Select mode count using TRAINING DATA ONLY
# ------------------------------------------------------------

training_coefficients = (
    modal_coefficients_all[
        :TRAIN_END
    ]
)

modal_energy_train = np.mean(
    training_coefficients**2,
    axis=0
)

total_training_energy = float(
    np.sum(modal_energy_train)
)

if total_training_energy <= 0:

    raise ValueError(
        "No measurable modal energy exists in the training data."
    )


max_available_modes = min(
    MAX_COSINE_MODES,
    modal_coefficients_all.shape[1]
)

candidate_energy = modal_energy_train[
    :max_available_modes
]

cumulative_energy_ratio = (
    np.cumsum(candidate_energy)
    /
    total_training_energy
)


reaching_target = np.flatnonzero(
    cumulative_energy_ratio >= TARGET_ENERGY_CAPTURE
)

if len(reaching_target):

    N_SELECTED_MODES = int(
        reaching_target[0] + 1
    )

else:

    N_SELECTED_MODES = max_available_modes


print("\nSPATIAL MODE SELECTION")
print("-" * 55)

print(
    "Selected cosine modes:",
    N_SELECTED_MODES
)

print(
    "Training energy represented:",
    cumulative_energy_ratio[
        N_SELECTED_MODES-1
    ]
)


# ------------------------------------------------------------
# Modal state q(t)
# ------------------------------------------------------------

q_raw = modal_coefficients_all[
    :,
    :N_SELECTED_MODES
].copy()

assert q_raw.shape == (
    TOTAL_FRAMES,
    N_SELECTED_MODES
)


# ============================================================
# 8. TRAINING-ONLY MODAL STANDARDIZATION
# ============================================================

modal_mean = np.mean(
    q_raw[:TRAIN_END],
    axis=0
)

modal_std = np.std(
    q_raw[:TRAIN_END],
    axis=0,
    ddof=1
)

# Identify modes with measurable variation.
active_mode_mask = (
    modal_std > 1e-8
)

active_mode_indices = np.flatnonzero(
    active_mode_mask
)

if len(active_mode_indices) < 2:

    warnings.warn(
        "Fewer than two active modes are identifiable."
    )


# Standardization parameters are estimated only
# from training frames.

q_active_raw = q_raw[
    :,
    active_mode_mask
]

mean_active = modal_mean[
    active_mode_mask
]

std_active = modal_std[
    active_mode_mask
]

q_standardized = (
    q_active_raw - mean_active
) / std_active


N_ACTIVE_MODES = q_standardized.shape[1]

print("\nACTIVE MODAL STATE")
print("-" * 55)

print("Selected modes:", N_SELECTED_MODES)

print("Active modes:", N_ACTIVE_MODES)

print(
    "Active DCT indices:",
    active_mode_indices.tolist()
)

print(
    "Standardized q shape:",
    q_standardized.shape
)


# ============================================================
# 9. TEMPORAL RECONSTRUCTION AUDIT
# ============================================================

# Reconstruct using selected DCT modes only.

reconstruction_coefficients = np.zeros_like(
    modal_coefficients_all
)

reconstruction_coefficients[
    :,
    :N_SELECTED_MODES
] = modal_coefficients_all[
    :,
    :N_SELECTED_MODES
]

H_reconstructed = idct(
    reconstruction_coefficients,
    type=2,
    axis=1,
    norm="ortho"
)


reconstruction_error = (
    H - H_reconstructed
)

reconstruction_rmse_by_frame = np.sqrt(
    np.mean(
        reconstruction_error**2,
        axis=1
    )
)

reconstruction_rmse_all = float(
    np.sqrt(
        np.mean(
            reconstruction_error**2
        )
    )
)

reconstruction_variance_retained = float(
    1.0
    -
    np.sum(reconstruction_error**2)
    /
    max(
        np.sum(H**2),
        1e-12
    )
)

print("\nMODAL RECONSTRUCTION")
print("-" * 55)

print(
    "Number of modes:",
    N_SELECTED_MODES
)

print(
    "Reconstruction RMSE:",
    reconstruction_rmse_all
)

print(
    "Variance retained:",
    reconstruction_variance_retained
)


# ============================================================
# 10. AUTOCORRELATION FUNCTION
# ============================================================

def calculate_acf(
    x,
    max_lag=10
):

    x = np.asarray(
        x,
        dtype=float
    )

    x = x - np.mean(x)

    variance = np.sum(x**2)

    if variance <= 1e-12:

        return np.full(
            max_lag + 1,
            np.nan
        )

    acf_values = np.empty(
        max_lag + 1,
        dtype=float
    )

    acf_values[0] = 1.0

    for lag in range(1, max_lag + 1):

        acf_values[lag] = (
            np.sum(
                x[:-lag] * x[lag:]
            )
            /
            variance
        )

    return acf_values


def integrated_acf_time(acf):

    """
    Initial-positive-sequence estimate.

    Very short recordings imply substantial uncertainty.
    """

    acf = np.asarray(
        acf,
        dtype=float
    )

    if len(acf) < 2 or not np.isfinite(acf[1]):

        return np.nan

    positive_values = []

    for value in acf[1:]:

        if not np.isfinite(value) or value <= 0:

            break

        positive_values.append(value)

    return float(
        0.5 + np.sum(positive_values)
    )


train_q = q_standardized[
    :TRAIN_END
]

acf_matrix = np.empty(
    (
        N_ACTIVE_MODES,
        MAX_ACF_LAG + 1
    )
)

acf_records = []

for mode_index in range(N_ACTIVE_MODES):

    acf = calculate_acf(
        train_q[:, mode_index],
        max_lag=MAX_ACF_LAG
    )

    acf_matrix[mode_index] = acf

    tau_int = integrated_acf_time(
        acf
    )

    acf_records.append({

        "dct_mode": int(
            active_mode_indices[mode_index]
        ),

        "integrated_acf_samples": (
            float(tau_int)
            if np.isfinite(tau_int)
            else None
        ),

        "integrated_acf_seconds": (
            float(tau_int * FRAME_INTERVAL_S)
            if np.isfinite(tau_int)
            else None
        ),

        "acf_lag_1": float(acf[1]),

        "acf_lag_2": float(acf[2])

    })


acf_df = pd.DataFrame(
    acf_records
)


# ============================================================
# 11. CROSS-MODAL CORRELATION
# ============================================================

if N_ACTIVE_MODES >= 2:

    cross_mode_correlation = np.corrcoef(
        train_q,
        rowvar=False
    )

    np.fill_diagonal(
        cross_mode_correlation,
        0.0
    )

    max_absolute_cross_correlation = float(
        np.max(
            np.abs(
                cross_mode_correlation
            )
        )
    )

else:

    cross_mode_correlation = np.zeros(
        (N_ACTIVE_MODES, N_ACTIVE_MODES)
    )

    max_absolute_cross_correlation = 0.0


print("\nAUTOCORRELATION RESULTS")
print("-" * 55)

display(acf_df.round(4))


print("\nCROSS-MODAL CORRELATION")
print("-" * 55)

print(
    "Maximum |off-diagonal correlation|:",
    max_absolute_cross_correlation
)

print(
    "Note: empirical correlation is not proof of "
    "causal or mechanical coupling."
)


# ============================================================
# 12. CONDITIONAL-HISTORY PREDICTION AUDIT
# ============================================================

# Compare:
#
# AR(1):
# q(t) = F1 q(t-1) + noise
#
# AR(2):
# q(t) = F1 q(t-1) + F2 q(t-2) + noise
#
# AR(2) provides one additional lag of history.
#
# This is a linear predictive diagnostic.
# It is NOT the paper's full SLR model.


def make_ridge_design(
    predictors,
    targets,
    alpha=1.0
):

    predictors = np.asarray(
        predictors,
        dtype=float
    )

    targets = np.asarray(
        targets,
        dtype=float
    )

    n, p = predictors.shape

    output_dim = targets.shape[1]

    design = np.column_stack([
        np.ones(n),
        predictors
    ])

    penalty = np.eye(
        p + 1
    ) * alpha

    # Do not penalize intercept.
    penalty[0, 0] = 0.0

    lhs = (
        design.T @ design
        +
        penalty
    )

    rhs = (
        design.T @ targets
    )

    parameters = np.linalg.solve(
        lhs,
        rhs
    )

    return parameters


def ridge_predict(
    parameters,
    predictors
):

    design = np.column_stack([
        np.ones(len(predictors)),
        predictors
    ])

    return design @ parameters


def mean_squared_error(
    target,
    prediction
):

    return float(
        np.mean(
            (target - prediction)**2
        )
    )


# Target frame indices.
#
# Train: target frames 2...31
# Validation: 32...38
# Test: 39...45

train_targets = np.arange(
    2,
    TRAIN_END
)

validation_targets = np.arange(
    TRAIN_END,
    VALIDATION_END
)

test_targets = np.arange(
    VALIDATION_END,
    TOTAL_FRAMES
)


def features_ar1(target_indices):

    return q_standardized[
        target_indices - 1
    ]


def features_ar2(target_indices):

    return np.concatenate([

        q_standardized[
            target_indices - 1
        ],

        q_standardized[
            target_indices - 2
        ]

    ], axis=1)


train_target_values = q_standardized[
    train_targets
]

validation_target_values = q_standardized[
    validation_targets
]

test_target_values = q_standardized[
    test_targets
]


# Fit AR(1)
ar1_parameters = fit_ridge_model = make_ridge_design(
    features_ar1(train_targets),
    train_target_values,
    alpha=RIDGE_REGULARIZATION
)

# Fit AR(2)
ar2_parameters = make_ridge_design(
    features_ar2(train_targets),
    train_target_values,
    alpha=RIDGE_REGULARIZATION
)


# Validation predictions
ar1_validation_prediction = ridge_predict(
    ar1_parameters,
    features_ar1(validation_targets)
)

ar2_validation_prediction = ridge_predict(
    ar2_parameters,
    features_ar2(validation_targets)
)


# Held-out test predictions
ar1_test_prediction = ridge_predict(
    ar1_parameters,
    features_ar1(test_targets)
)

ar2_test_prediction = ridge_predict(
    ar2_parameters,
    features_ar2(test_targets)
)


ar_comparison = {

    "AR1_train_mse": mean_squared_error(
        train_target_values,
        ridge_predict(
            ar1_parameters,
            features_ar1(train_targets)
        )
    ),

    "AR2_train_mse": mean_squared_error(
        train_target_values,
        ridge_predict(
            ar2_parameters,
            features_ar2(train_targets)
        )
    ),

    "AR1_validation_mse": mean_squared_error(
        validation_target_values,
        ar1_validation_prediction
    ),

    "AR2_validation_mse": mean_squared_error(
        validation_target_values,
        ar2_validation_prediction
    ),

    "AR1_test_mse": mean_squared_error(
        test_target_values,
        ar1_test_prediction
    ),

    "AR2_test_mse": mean_squared_error(
        test_target_values,
        ar2_test_prediction
    )

}


print("\nCONDITIONAL-HISTORY PREDICTION AUDIT")
print("-" * 55)

for key, value in ar_comparison.items():

    print(
        f"{key:25s}: {value:.6f}"
    )


# Difference in validation and test errors.
validation_history_gain = (
    ar_comparison["AR1_validation_mse"]
    -
    ar_comparison["AR2_validation_mse"]
)

test_history_gain = (
    ar_comparison["AR1_test_mse"]
    -
    ar_comparison["AR2_test_mse"]
)

print(
    "\nValidation improvement from an additional lag:",
    validation_history_gain
)

print(
    "Test improvement from an additional lag:",
    test_history_gain
)

print(
    "\nInterpretation: positive values favour AR(2), "
    "but the short test set does not establish "
    "non-Markovianity."
)


# ============================================================
# 13. MODE ENERGY TABLE
# ============================================================

energy_ratio = (
    modal_energy_train
    /
    total_training_energy
)

cumulative_energy = np.cumsum(
    energy_ratio
)

mode_table = pd.DataFrame({

    "mode_index": np.arange(
        len(modal_energy_train)
    ),

    "training_energy": modal_energy_train,

    "training_energy_fraction": energy_ratio,

    "cumulative_energy_fraction": cumulative_energy

})

print("\nSPATIAL COSINE MODE ENERGY")
print("-" * 55)

display(
    mode_table.head(
        N_SELECTED_MODES
    ).round(6)
)


# ============================================================
# 14. VISUALIZATION — MODAL ENERGY
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

mode_indices = np.arange(
    N_SELECTED_MODES
)

ax.bar(
    mode_indices,
    energy_ratio[:N_SELECTED_MODES],
    alpha=0.7,
    label="Training energy fraction"
)

ax.set_xlabel(
    "DCT mode index"
)

ax.set_ylabel(
    "Fraction of spatial energy"
)

ax.set_title(
    "Open-interface cosine-mode energy spectrum"
)

ax.legend()

fig.tight_layout()

energy_path = (
    OUTPUT_DIR / "cell11_cosine_mode_energy.png"
)

fig.savefig(
    energy_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 15. VISUALIZATION — MODAL TIME SERIES
# ============================================================

fig, axes_modes = plt.subplots(
    N_ACTIVE_MODES,
    1,
    figsize=(11, max(5, 2.1*N_ACTIVE_MODES)),
    squeeze=False
)

time_seconds = np.arange(
    TOTAL_FRAMES
) * FRAME_INTERVAL_S

for i in range(N_ACTIVE_MODES):

    ax = axes_modes[i, 0]

    ax.plot(
        time_seconds,
        q_standardized[:, i],
        marker=".",
        markersize=4
    )

    ax.axvline(
        TRAIN_END * FRAME_INTERVAL_S,
        linestyle="--",
        color="black"
    )

    ax.axvline(
        VALIDATION_END * FRAME_INTERVAL_S,
        linestyle=":",
        color="black"
    )

    ax.set_ylabel(
        f"Mode {active_mode_indices[i]}"
    )

    if i == 0:

        ax.set_title(
            "Standardized spatial cosine-mode trajectories"
        )

    if i == N_ACTIVE_MODES - 1:

        ax.set_xlabel(
            "Time (seconds)"
        )

fig.tight_layout()

modal_path = (
    OUTPUT_DIR / "cell11_modal_time_series.png"
)

fig.savefig(
    modal_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 16. VISUALIZATION — AUTOCORRELATION
# ============================================================

lags = np.arange(
    MAX_ACF_LAG + 1
)

fig, ax = plt.subplots(
    figsize=(10, 5)
)

for i in range(N_ACTIVE_MODES):

    ax.plot(
        lags,
        acf_matrix[i],
        marker="o",
        label=f"Mode {active_mode_indices[i]}"
    )

ax.axhline(
    0.0,
    color="black",
    linewidth=1
)

ax.set_xlabel(
    "Lag (frames)"
)

ax.set_ylabel(
    "Autocorrelation"
)

ax.set_title(
    "Training-only modal autocorrelation"
)

ax.legend()

fig.tight_layout()

acf_path = (
    OUTPUT_DIR / "cell11_modal_acf.png"
)

fig.savefig(
    acf_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 17. VISUALIZATION — CROSS-MODE CORRELATION
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 6)
)

image = ax.imshow(
    cross_mode_correlation,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1
)

ax.set_xlabel(
    "Mode index within active set"
)

ax.set_ylabel(
    "Mode index within active set"
)

ax.set_title(
    "Training cross-modal correlation matrix"
)

fig.colorbar(
    image,
    ax=ax,
    label="Pearson correlation"
)

fig.tight_layout()

correlation_path = (
    OUTPUT_DIR / "cell11_cross_modal_correlation.png"
)

fig.savefig(
    correlation_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 18. VISUALIZATION — MODAL RECONSTRUCTION
# ============================================================

DISPLAY_FRAMES = [
    0, 7, 14, 21, 28, 35, 42, 45
]

fig, axes_reconstruction = plt.subplots(
    len(DISPLAY_FRAMES),
    2,
    figsize=(12, 17)
)

for row, t in enumerate(DISPLAY_FRAMES):

    axes_reconstruction[row, 0].plot(
        s,
        H[t],
        label="Original H"
    )

    axes_reconstruction[row, 0].set_ylabel(
        f"T={t}"
    )

    axes_reconstruction[row, 0].legend(
        fontsize=7
    )

    axes_reconstruction[row, 1].plot(
        s,
        H_reconstructed[t],
        label="DCT reconstruction"
    )

    axes_reconstruction[row, 1].legend(
        fontsize=7
    )


axes_reconstruction[0, 0].set_title(
    "Original interface displacement"
)

axes_reconstruction[0, 1].set_title(
    "Selected cosine-mode reconstruction"
)

for ax in axes_reconstruction[-1]:

    ax.set_xlabel(
        "Arc length (pixels)"
    )

fig.suptitle(
    "Spatial modal reconstruction audit"
)

fig.tight_layout()

reconstruction_path = (
    OUTPUT_DIR / "cell11_modal_reconstruction.png"
)

fig.savefig(
    reconstruction_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 19. TRAIN / VALIDATION / TEST PREPARATION
# ============================================================

q_train = q_standardized[
    train_indices
].copy()

q_validation = q_standardized[
    validation_indices
].copy()

q_test = q_standardized[
    test_indices
].copy()


assert q_train.shape[0] == 32
assert q_validation.shape[0] == 7
assert q_test.shape[0] == 7

assert np.all(
    np.isfinite(q_standardized)
)


print("\nMODEL INPUT PREPARATION")
print("-" * 55)

print("Train state shape:", q_train.shape)

print("Validation state shape:", q_validation.shape)

print("Test state shape:", q_test.shape)

print(
    "Training one-step transitions:",
    len(q_train) - 1
)

print(
    "Sampling interval:",
    FRAME_INTERVAL_S,
    "seconds"
)


# ============================================================
# 20. PARAMETER IDENTIFIABILITY WARNING
# ============================================================

training_transitions = len(q_train) - 1

active_state_dimension = N_ACTIVE_MODES

transitions_per_mode = (
    training_transitions
    /
    max(active_state_dimension, 1)
)

print("\nIDENTIFIABILITY AUDIT")
print("-" * 55)

print(
    "Training transitions:",
    training_transitions
)

print(
    "Active modal dimensions:",
    active_state_dimension
)

print(
    "Transitions per modal dimension:",
    transitions_per_mode
)


if (
    training_transitions < 100
    or transitions_per_mode < 20
):

    print(
        "\nWARNING: Current trajectory is too short "
        "for a robust high-capacity neural drift, "
        "direct memory kernel, latent colored OU state "
        "and multiplicative diffusion to be reliably "
        "identified simultaneously."
    )


# ============================================================
# 21. SAVE MODAL COEFFICIENT CSV
# ============================================================

modal_records = []

for t in range(TOTAL_FRAMES):

    row = {

        "frame": int(t),

        "time_seconds": float(
            t * FRAME_INTERVAL_S
        ),

        "time_minutes": float(
            t * FRAME_INTERVAL_S / 60
        ),

        "split": (

            "train" if t < TRAIN_END

            else "validation" if t < VALIDATION_END

            else "test"

        )

    }

    for j in range(N_SELECTED_MODES):

        row[
            f"cosine_mode_{j}"
        ] = float(
            q_raw[t, j]
        )


    modal_records.append(row)


modal_df = pd.DataFrame(
    modal_records
)

modal_csv = (
    OUTPUT_DIR / "cell11_modal_coefficients.csv"
)

modal_df.to_csv(
    modal_csv,
    index=False
)


# ============================================================
# 22. SAVE AUTOCORRELATION AND CROSS-MODE RESULTS
# ============================================================

acf_csv = (
    OUTPUT_DIR / "cell11_acf_summary.csv"
)

acf_df.to_csv(
    acf_csv,
    index=False
)

cross_correlation_df = pd.DataFrame(
    cross_mode_correlation
)

cross_csv = (
    OUTPUT_DIR / "cell11_cross_modal_correlation.csv"
)

cross_correlation_df.to_csv(
    cross_csv,
    index=False
)


# ============================================================
# 23. SAVE MODEL-READY MODAL DATA
# ============================================================

modal_npz = (
    OUTPUT_DIR / "cell11_modal_training_data.npz"
)

np.savez_compressed(

    modal_npz,

    q_raw=q_raw,

    q_standardized=q_standardized,

    q_train=q_train,

    q_validation=q_validation,

    q_test=q_test,

    dct_coefficients=modal_coefficients_all,

    reconstruction=H_reconstructed,

    original_H=H,

    arc_length=s,

    time_seconds=time_seconds,

    active_mode_indices=active_mode_indices,

    normalization_mean=mean_active,

    normalization_std=std_active,

    training_indices=train_indices,

    validation_indices=validation_indices,

    test_indices=test_indices

)


# ============================================================
# 24. STRICT JSON REPORT
# ============================================================

def clean_json_value(obj):

    if isinstance(obj, np.ndarray):

        return [
            clean_json_value(v)
            for v in obj.tolist()
        ]

    if isinstance(obj, np.generic):

        return clean_json_value(
            obj.item()
        )

    if isinstance(obj, dict):

        return {
            str(k): clean_json_value(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):

        return [
            clean_json_value(v)
            for v in obj
        ]

    if isinstance(obj, float):

        if not math.isfinite(obj):
            return None

        return obj

    if isinstance(obj, int):
        return int(obj)

    return obj


cell11_report = {

    "experiment": "Open interface modal decomposition",

    "dataset": DATA_FILENAME,

    "selected_configuration": PRIMARY_CONFIG,

    "configuration_index": CONFIG_INDEX,

    "observable": "H(s,t)",

    "geometry": "Open interface",

    "spatial_transform": "DCT-II",

    "endpoint_exclusion": ENDPOINT_EXCLUSION,

    "retained_spatial_samples": int(
        len(valid_spatial_indices)
    ),

    "primary_frames": TOTAL_FRAMES,

    "frame_interval_seconds": FRAME_INTERVAL_S,

    "temporal_split": {

        "training": [0, 31],

        "validation": [32, 38],

        "test": [39, 45]

    },

    "maximum_cosine_modes": MAX_COSINE_MODES,

    "selected_cosine_modes": N_SELECTED_MODES,

    "active_modes": active_mode_indices.tolist(),

    "training_energy_capture": float(
        cumulative_energy_ratio[
            N_SELECTED_MODES - 1
        ]
    ),

    "modal_reconstruction_rmse": (
        reconstruction_rmse_all
    ),

    "modal_variance_retained": (
        reconstruction_variance_retained
    ),

    "integer_offset_fraction": integer_fraction,

    "zero_increment_fraction": zero_increment_fraction,

    "valid_subpixel_fraction": valid_subpixel_fraction,

    "acf_results": acf_records,

    "maximum_absolute_cross_mode_correlation": (
        max_absolute_cross_correlation
    ),

    "conditional_history_prediction": (
        ar_comparison
    ),

    "training_transitions": int(
        training_transitions
    ),

    "active_modal_dimensions": int(
        active_state_dimension
    ),

    "identifiability_warning": (
        "Only 31 training increments are available. "
        "Joint identification of neural drift, unrestricted "
        "direct memory kernel, latent colored OU state and "
        "multiplicative diffusion is not supported by this "
        "single short trajectory."
    ),

    "neural_gle_training": False,

    "prony_expansion": False,

    "milstein_integration": False

}


cell11_report = clean_json_value(
    cell11_report
)

report_path = (
    OUTPUT_DIR / "cell11_modal_audit_report.json"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        cell11_report,
        f,
        indent=4,
        allow_nan=False
    )


# Reopen JSON to verify.
with open(
    report_path,
    "r",
    encoding="utf-8"
) as f:

    verified_report = json.load(f)


assert verified_report[
    "selected_configuration"
] == PRIMARY_CONFIG

assert verified_report[
    "spatial_transform"
] == "DCT-II"

assert verified_report[
    "temporal_split"
]["training"] == [0, 31]


# ============================================================
# 25. FINAL OUTPUT VERIFICATION
# ============================================================

output_files = [

    energy_path,

    modal_path,

    acf_path,

    correlation_path,

    reconstruction_path,

    modal_csv,

    acf_csv,

    cross_csv,

    modal_npz,

    report_path

]

for path in output_files:

    assert path.exists()

    assert path.stat().st_size > 0

    print("VERIFIED:", path)


# ============================================================
# 26. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("CELL 11 COMPLETED")
print("=" * 72)

print("Primary configuration:", PRIMARY_CONFIG)

print("Spatial transformation: DCT-II")

print("Open-interface boundary treatment: YES")

print("Selected cosine modes:", N_SELECTED_MODES)

print("Active modal dimensions:", N_ACTIVE_MODES)

print("Modal state shape:", q_standardized.shape)

print("Training observations:", len(q_train))

print("Validation observations:", len(q_validation))

print("Test observations:", len(q_test))

print(
    "Training increments:",
    training_transitions
)

print(
    "Maximum cross-mode correlation:",
    max_absolute_cross_correlation
)

print(
    "Modal reconstruction RMSE:",
    reconstruction_rmse_all
)

print(
    "Variance retained:",
    reconstruction_variance_retained
)

print(
    "\nNeural GLE fitting: NOT PERFORMED"
)

print(
    "Prony expansion: NOT PERFORMED"
)

print(
    "Milstein integration: NOT PERFORMED"
)

print(
    "\nCell 11 provides the modal state and "
    "pre-training identifiability audit."
)
