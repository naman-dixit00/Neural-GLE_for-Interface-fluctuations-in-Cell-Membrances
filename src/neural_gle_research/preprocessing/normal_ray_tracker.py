# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [27]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 27 ----------------
# ============================================================
# CELL 10B — BOUNDED NORMAL-RAY DYNAMIC PROGRAMMING
#              MEMBRANE INTERFACE TRACKER
#
# Dataset: Drosophila neural stem-cell plasma membrane
#
# C0: PLCd-PH-mCherry ONLY
# Z: 6, 7, 8 (three-slice local average)
#
# Primary frames: T=0...45
# Additional QC:  T=46...56
#
# Geometry: Open ICB-adjacent interface
#
# No C1 segmentation.
# No free-boundary active contour.
# No artificial contour closure.
# Strict JSON-compliant output.
# ============================================================


# ============================================================
# 0. IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tifffile
import json
import warnings
import math

from pathlib import Path

from scipy.ndimage import (
    gaussian_filter,
    map_coordinates
)

from skimage.filters import sato


# ============================================================
# 1. EXPERIMENTAL CONFIGURATION
# ============================================================

PROVISIONAL_Z = 7

Z_AVERAGE_PLANES = [6, 7, 8]

MEMBRANE_CHANNEL = 0

PRIMARY_LAST_FRAME = 45

AUDIT_LAST_FRAME = 56

N_TRACK_FRAMES = AUDIT_LAST_FRAME + 1

FRAME_INTERVAL_S = 20.0

# Original TIFF coordinate system

ROI_X_MIN = 105
ROI_X_MAX = 245

ROI_Y_MIN = 175
ROI_Y_MAX = 290

ROI_WIDTH = ROI_X_MAX - ROI_X_MIN
ROI_HEIGHT = ROI_Y_MAX - ROI_Y_MIN

N_CONTOUR_POINTS = 100

# Normal-ray displacement search

MAX_NORMAL_DISPLACEMENT = 15

NORMAL_STEP = 1

NORMAL_OFFSETS = np.arange(
    -MAX_NORMAL_DISPLACEMENT,
    MAX_NORMAL_DISPLACEMENT + 1,
    NORMAL_STEP
).astype(np.float64)

# Temporal constraint

MAX_FRAME_DISPLACEMENT = 5.0

MAX_SPATIAL_OFFSET_CHANGE = 3.0

# Dynamic programming weights

LAMBDA_IMAGE = 2.0
LAMBDA_SPATIAL = 0.12
LAMBDA_TEMPORAL = 0.08
LAMBDA_ANCHOR = 0.002

# Image preprocessing

BACKGROUND_SIGMA = 12.0

RIDGE_SIGMAS = (1, 2, 3)

RIDGE_SPATIAL_SMOOTHING = 0.5

RIDGE_TEMPORAL_SMOOTHING = 0.5

# Endpoint treatment

ENDPOINT_EXCLUSION = 3

# QC thresholds

MIN_RIDGE_RESPONSE_FLAG = 0.05

OUTPUT_DIR = Path(OUTPUT_DIR)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. STRICT JSON SERIALIZATION HELPER
# ============================================================

def make_json_serializable(obj):
    """
    Recursively converts NumPy objects to native Python types.

    NaN, +Inf and -Inf are converted to None.

    This prevents:
        ValueError: Out of range float values are not
        JSON compliant.
    """

    if isinstance(obj, np.ndarray):

        return make_json_serializable(
            obj.tolist()
        )

    if isinstance(obj, np.generic):

        return make_json_serializable(
            obj.item()
        )

    if isinstance(obj, Path):

        return str(obj)

    if isinstance(obj, dict):

        return {
            str(k): make_json_serializable(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):

        return [
            make_json_serializable(v)
            for v in obj
        ]

    if isinstance(obj, float):

        if not math.isfinite(obj):

            return None

        return obj

    if isinstance(obj, int):

        return int(obj)

    return obj


# ============================================================
# 3. INPUT VALIDATION
# ============================================================

assert DATA_PATH.exists()

assert tiff_axes == "TZCYX"

assert tuple(shape) == (
    114, 15, 2, 317, 317
)

assert MEMBRANE_CHANNEL == 0

assert set(Z_AVERAGE_PLANES) == {6, 7, 8}

assert N_TRACK_FRAMES == 57

assert ROI_WIDTH == 140

assert ROI_HEIGHT == 115

assert MAX_NORMAL_DISPLACEMENT == 15

assert MAX_FRAME_DISPLACEMENT == 5.0

assert 0 <= ENDPOINT_EXCLUSION < N_CONTOUR_POINTS // 2

print("=" * 72)
print("CELL 10B — BOUNDED MEMBRANE RIDGE TRACKING")
print("=" * 72)

print("Input channel: C0")
print("Z planes:", Z_AVERAGE_PLANES)

print("Primary frames:", PRIMARY_LAST_FRAME + 1)

print(
    "Additional audit frames:",
    AUDIT_LAST_FRAME - PRIMARY_LAST_FRAME
)

print(
    "Normal displacement bound:",
    MAX_NORMAL_DISPLACEMENT
)

print(
    "Maximum inter-frame movement:",
    MAX_FRAME_DISPLACEMENT
)


# ============================================================
# 4. MANUAL INITIAL GEOMETRIC SEED
# ============================================================

# Coordinates are in the original 317x317 TIFF.
# These are provisional manually supplied coordinates.

INITIAL_ANCHORS_XY = np.array([

    [115, 260],

    [125, 248],

    [140, 235],

    [155, 224],

    [168, 216],

    [178, 216],

    [190, 226],

    [205, 240],

    [220, 254],

    [235, 265]

], dtype=np.float64)


assert np.all(
    INITIAL_ANCHORS_XY[:, 0] >= ROI_X_MIN
)

assert np.all(
    INITIAL_ANCHORS_XY[:, 0] <= ROI_X_MAX - 1
)

assert np.all(
    INITIAL_ANCHORS_XY[:, 1] >= ROI_Y_MIN
)

assert np.all(
    INITIAL_ANCHORS_XY[:, 1] <= ROI_Y_MAX - 1
)

assert np.all(
    np.diff(INITIAL_ANCHORS_XY[:, 0]) > 0
)


# ============================================================
# 5. OPEN-CURVE ARC-LENGTH RESAMPLING
# ============================================================

def resample_curve(xy, n_points):

    xy = np.asarray(
        xy,
        dtype=np.float64
    )

    segment_lengths = np.linalg.norm(
        np.diff(xy, axis=0),
        axis=1
    )

    keep = np.concatenate([
        [True],
        segment_lengths > 1e-9
    ])

    xy = xy[keep]

    if len(xy) < 4:

        raise ValueError(
            "Insufficient unique points in the curve."
        )

    segment_lengths = np.linalg.norm(
        np.diff(xy, axis=0),
        axis=1
    )

    cumulative = np.concatenate([
        [0.0],
        np.cumsum(segment_lengths)
    ])

    positions = np.linspace(
        0.0,
        cumulative[-1],
        n_points
    )

    x = np.interp(
        positions,
        cumulative,
        xy[:, 0]
    )

    y = np.interp(
        positions,
        cumulative,
        xy[:, 1]
    )

    return np.column_stack([
        x, y
    ])


seed_curve = resample_curve(
    INITIAL_ANCHORS_XY,
    N_CONTOUR_POINTS
)


# ============================================================
# 6. REFERENCE TANGENTS AND NORMALS
# ============================================================

def calculate_tangent_normal(curve):

    tangent = np.gradient(
        curve,
        axis=0,
        edge_order=2
    )

    tangent_norm = np.linalg.norm(
        tangent,
        axis=1
    )

    if np.any(tangent_norm < 1e-8):

        raise ValueError(
            "Degenerate tangent encountered."
        )

    tangent = (
        tangent / tangent_norm[:, None]
    )

    normal = np.column_stack([
        -tangent[:, 1],
        tangent[:, 0]
    ])

    return tangent, normal


seed_tangent, seed_normal = (
    calculate_tangent_normal(seed_curve)
)


# ============================================================
# 7. LOAD THREE-SLICE C0 STACK
# ============================================================

# C0 only. No C1 images enter the segmentation process.

raw_3d = np.empty(
    (
        N_TRACK_FRAMES,
        len(Z_AVERAGE_PLANES),
        ROI_HEIGHT,
        ROI_WIDTH
    ),
    dtype=np.float32
)

print("\nLoading C0 planes from Z=6,7,8...")


with tifffile.TiffFile(DATA_PATH) as tif:

    assert tif.series[0].axes == "TZCYX"

    for t in range(N_TRACK_FRAMES):

        for zi, z in enumerate(Z_AVERAGE_PLANES):

            page_index = (
                (t * Z + z) * C
                + MEMBRANE_CHANNEL
            )

            image = tif.pages[
                page_index
            ].asarray()

            assert image.shape == (Y, X)

            raw_3d[t, zi] = image[
                ROI_Y_MIN:ROI_Y_MAX,
                ROI_X_MIN:ROI_X_MAX
            ].astype(np.float32)


assert raw_3d.shape == (
    57, 3, 115, 140
)

print(
    "Three-plane stack shape:",
    raw_3d.shape
)


# ============================================================
# 8. BACKGROUND CORRECTION
# ============================================================

corrected_3d = np.empty_like(
    raw_3d
)

for t in range(N_TRACK_FRAMES):

    for zi in range(len(Z_AVERAGE_PLANES)):

        frame = raw_3d[t, zi]

        background = gaussian_filter(
            frame,
            sigma=BACKGROUND_SIGMA,
            mode="reflect"
        )

        corrected = frame - background

        corrected_3d[t, zi] = np.maximum(
            corrected,
            0.0
        )


corrected_mean_stack = np.mean(
    corrected_3d,
    axis=1
)

raw_mean_stack = np.mean(
    raw_3d,
    axis=1
)

assert np.all(
    np.isfinite(corrected_mean_stack)
)

print("Background correction completed.")

print("C0 three-slice average generated.")


# ============================================================
# 9. SATO RIDGE DETECTION
# ============================================================

ridge_stack = np.empty_like(
    corrected_mean_stack
)

print("\nComputing C0 membrane ridge response...")


for t in range(N_TRACK_FRAMES):

    response = sato(
        corrected_mean_stack[t],
        sigmas=RIDGE_SIGMAS,
        black_ridges=False
    )

    response = np.maximum(
        response,
        0.0
    )

    ridge_stack[t] = gaussian_filter(
        response.astype(np.float32),
        sigma=RIDGE_SPATIAL_SMOOTHING
    )


early_ridge = ridge_stack[
    :PRIMARY_LAST_FRAME + 1
]

RIDGE_SCALE = float(
    np.percentile(
        early_ridge,
        99.5
    )
)

if (
    not np.isfinite(RIDGE_SCALE)
    or RIDGE_SCALE <= 0
):

    raise FloatingPointError(
        "Ridge scale is invalid."
    )


ridge_normalized = np.clip(
    ridge_stack / RIDGE_SCALE,
    0.0,
    1.0
)


ridge_detection_stack = gaussian_filter(
    ridge_normalized,
    sigma=(
        RIDGE_TEMPORAL_SMOOTHING,
        0.6,
        0.6
    ),
    mode="nearest"
)

assert np.all(
    np.isfinite(ridge_detection_stack)
)

print("Fixed ridge scale:", RIDGE_SCALE)


# ============================================================
# 10. DYNAMIC-PROGRAMMING TRACKER
# ============================================================

def dynamic_programming_normal_tracker(

    ridge_image,

    base_curve,

    base_normal,

    previous_curve=None,

    max_frame_displacement=5.0

):

    n_points = len(base_curve)

    offsets = NORMAL_OFFSETS

    n_states = len(offsets)

    zero_index = int(
        np.where(offsets == 0)[0][0]
    )

    candidates = (

        base_curve[:, None, :]

        +

        offsets[None, :, None]

        * base_normal[:, None, :]

    )

    candidate_x = candidates[:, :, 0]

    candidate_y = candidates[:, :, 1]

    local_x = candidate_x - ROI_X_MIN

    local_y = candidate_y - ROI_Y_MIN


    # --------------------------------------------------------
    # Spatial validity
    # --------------------------------------------------------

    valid = (

        (local_x >= 0.0)

        & (local_x <= ROI_WIDTH - 1.0)

        & (local_y >= 0.0)

        & (local_y <= ROI_HEIGHT - 1.0)

    )


    # --------------------------------------------------------
    # Subpixel ridge sampling
    # --------------------------------------------------------

    sampled_score = map_coordinates(

        ridge_image,

        [
            local_y.ravel(),
            local_x.ravel()
        ],

        order=1,

        mode="constant",

        cval=0.0

    ).reshape(
        n_points,
        n_states
    )


    local_cost = (

        -LAMBDA_IMAGE * sampled_score

        +

        LAMBDA_ANCHOR
        * offsets[None, :]**2

    )


    # --------------------------------------------------------
    # Frame-to-frame displacement constraint
    # --------------------------------------------------------

    if previous_curve is not None:

        displacement = np.linalg.norm(

            candidates - previous_curve[:, None, :],

            axis=2

        )

        valid &= (
            displacement
            <= max_frame_displacement + 1e-9
        )

        local_cost += (
            LAMBDA_TEMPORAL
            * displacement**2
        )


    # --------------------------------------------------------
    # Fixed endpoints
    # --------------------------------------------------------

    valid[0, :] = False

    valid[-1, :] = False

    valid[0, zero_index] = True

    valid[-1, zero_index] = True


    local_cost = np.where(
        valid,
        local_cost,
        np.inf
    )


    # --------------------------------------------------------
    # Dynamic-programming arrays
    # --------------------------------------------------------

    dp = np.full(
        (n_points, n_states),
        np.inf,
        dtype=np.float64
    )

    backpointer = np.full(
        (n_points, n_states),
        -1,
        dtype=np.int32
    )

    dp[0, zero_index] = local_cost[
        0, zero_index
    ]


    delta_matrix = (

        offsets[None, :]

        -

        offsets[:, None]

    )

    spatial_transition_cost = (
        LAMBDA_SPATIAL
        * delta_matrix**2
    )

    transition_allowed = (
        np.abs(delta_matrix)
        <= MAX_SPATIAL_OFFSET_CHANGE
    )


    # --------------------------------------------------------
    # Forward DP
    # --------------------------------------------------------

    for j in range(1, n_points):

        dx = (

            candidates[j, None, :, 0]

            -

            candidates[j-1, :, None, 0]

        )

        allowed = (
            transition_allowed
            &
            (dx > 0.05)
        )

        transition = (

            dp[j-1, :, None]

            +

            spatial_transition_cost

        )

        transition[~allowed] = np.inf

        best_previous = np.argmin(
            transition,
            axis=0
        )

        best_cost = transition[
            best_previous,
            np.arange(n_states)
        ]

        dp[j] = (
            best_cost
            + local_cost[j]
        )

        backpointer[j] = best_previous


    # --------------------------------------------------------
    # Final endpoint
    # --------------------------------------------------------

    final_cost = dp[
        -1,
        zero_index
    ]

    if not np.isfinite(final_cost):

        raise RuntimeError(
            "No feasible bounded path was found. "
            "The reference geometry or ridge response "
            "must be inspected."
        )


    # --------------------------------------------------------
    # Backtracking
    # --------------------------------------------------------

    selected_states = np.empty(
        n_points,
        dtype=np.int32
    )

    selected_states[-1] = zero_index

    for j in range(n_points - 1, 0, -1):

        selected_states[j-1] = (
            backpointer[
                j,
                selected_states[j]
            ]
        )

        if selected_states[j-1] < 0:

            raise RuntimeError(
                "Invalid DP backpointer."
            )


    selected_offsets = offsets[
        selected_states
    ]

    selected_curve = (

        base_curve

        +

        selected_offsets[:, None]
        * base_normal

    )


    # --------------------------------------------------------
    # Geometry validation
    # --------------------------------------------------------

    if not np.all(
        np.diff(selected_curve[:, 0]) > 0
    ):

        raise RuntimeError(
            "Non-monotonic contour detected."
        )


    if not np.all(
        (
            selected_curve[:, 0] >= ROI_X_MIN
        )

        &

        (
            selected_curve[:, 0] <= ROI_X_MAX - 1
        )

        &

        (
            selected_curve[:, 1] >= ROI_Y_MIN
        )

        &

        (
            selected_curve[:, 1] <= ROI_Y_MAX - 1
        )
    ):

        raise RuntimeError(
            "Contour escaped the ROI."
        )


    ridge_score_mean = float(
        np.mean(
            sampled_score[
                np.arange(n_points),
                selected_states
            ]
        )
    )


    return (
        selected_offsets,
        selected_curve,
        ridge_score_mean
    )


# ============================================================
# 11. FIRST-FRAME RE-ANCHORING
# ============================================================

print("\nRefining reference interface at T=0...")


(
    seed_offsets,
    reference_curve,
    seed_ridge_score
) = dynamic_programming_normal_tracker(

    ridge_detection_stack[0],

    seed_curve,

    seed_normal,

    previous_curve=None

)


reference_xy = reference_curve.copy()

reference_tangent, reference_normal = (
    calculate_tangent_normal(
        reference_xy
    )
)


initial_adjustment = np.linalg.norm(
    reference_xy - seed_curve,
    axis=1
)

assert np.all(
    np.isfinite(reference_xy)
)

print(
    "Initial adjustment maximum:",
    np.max(initial_adjustment),
    "pixels"
)

print(
    "Initial ridge score:",
    seed_ridge_score
)


# ============================================================
# 12. REFERENCE CONTOUR FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 7)
)

low, high = contrast_limits[
    MEMBRANE_CHANNEL
]

ax.imshow(
    raw_mean_stack[0],
    cmap="gray",
    origin="upper",
    vmin=low,
    vmax=high
)

ax.plot(
    seed_curve[:, 0] - ROI_X_MIN,
    seed_curve[:, 1] - ROI_Y_MIN,
    linestyle="--",
    color="yellow",
    linewidth=1.5,
    label="Manual seed"
)

ax.plot(
    reference_xy[:, 0] - ROI_X_MIN,
    reference_xy[:, 1] - ROI_Y_MIN,
    color="cyan",
    linewidth=2,
    label="DP-refined reference"
)

ax.scatter(
    reference_xy[[0, -1], 0] - ROI_X_MIN,
    reference_xy[[0, -1], 1] - ROI_Y_MIN,
    color="red",
    s=30,
    label="Fixed endpoints"
)

ax.set_title(
    "Cell 10B — Reference interface, T=0"
)

ax.set_xlabel("ROI X (pixels)")
ax.set_ylabel("ROI Y (pixels)")

ax.legend()

fig.tight_layout()

seed_overlay_path = (
    OUTPUT_DIR / "cell10B_reference_contour.png"
)

fig.savefig(
    seed_overlay_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 13. TRACK ALL FRAMES
# ============================================================

all_contours = np.empty(
    (
        N_TRACK_FRAMES,
        N_CONTOUR_POINTS,
        2
    ),
    dtype=np.float64
)

all_offsets = np.empty(
    (
        N_TRACK_FRAMES,
        N_CONTOUR_POINTS
    ),
    dtype=np.float64
)

ridge_scores = np.empty(
    N_TRACK_FRAMES,
    dtype=np.float64
)

all_contours[0] = reference_xy

all_offsets[0] = 0.0

ridge_scores[0] = seed_ridge_score

previous_curve = reference_xy.copy()

print("\nTracking bounded interface...")


for t in range(1, N_TRACK_FRAMES):

    (
        offsets_t,
        curve_t,
        ridge_score_t
    ) = dynamic_programming_normal_tracker(

        ridge_detection_stack[t],

        reference_xy,

        reference_normal,

        previous_curve=previous_curve,

        max_frame_displacement=MAX_FRAME_DISPLACEMENT

    )


    movement = np.linalg.norm(
        curve_t - previous_curve,
        axis=1
    )

    max_step = float(
        np.max(movement)
    )

    rms_step = float(
        np.sqrt(
            np.mean(movement**2)
        )
    )


    if max_step > MAX_FRAME_DISPLACEMENT + 1e-8:

        raise RuntimeError(
            f"Frame {t}: maximum movement exceeded."
        )


    if np.max(np.abs(offsets_t)) > MAX_NORMAL_DISPLACEMENT:

        raise RuntimeError(
            f"Frame {t}: normal displacement exceeded."
        )


    all_contours[t] = curve_t

    all_offsets[t] = offsets_t

    ridge_scores[t] = ridge_score_t

    previous_curve = curve_t.copy()


    if (t + 1) % 10 == 0:

        print(
            f"Frame {t+1}/{N_TRACK_FRAMES} | "
            f"ridge={ridge_score_t:.4f} | "
            f"maximum movement={max_step:.3f}px | "
            f"RMS movement={rms_step:.3f}px | "
            f"max |H|={np.max(np.abs(offsets_t)):.1f}px"
        )


assert np.all(
    np.isfinite(all_contours)
)

assert np.all(
    np.isfinite(all_offsets)
)

assert np.all(
    np.isfinite(ridge_scores)
)


# ============================================================
# 14. COMPUTE H(s,t)
# ============================================================

H_all = all_offsets.copy()

H = H_all[
    :PRIMARY_LAST_FRAME + 1
].copy()

H_audit = H_all[
    PRIMARY_LAST_FRAME + 1:
].copy()


# Reference arc length

reference_segment_lengths = np.linalg.norm(
    np.diff(reference_xy, axis=0),
    axis=1
)

s_reference = np.concatenate([
    [0.0],
    np.cumsum(reference_segment_lengths)
])


assert np.all(
    np.diff(s_reference) > 0
)


# Endpoint exclusion:
# NaN values are intentional and retained in numerical output.
# They are NOT used for JSON scalar summaries.

if ENDPOINT_EXCLUSION > 0:

    H[:, :ENDPOINT_EXCLUSION] = np.nan

    H[:, -ENDPOINT_EXCLUSION:] = np.nan


time_minutes = (
    np.arange(PRIMARY_LAST_FRAME + 1)
    * FRAME_INTERVAL_S / 60.0
)


# Correct validation:
interior_slice = slice(
    ENDPOINT_EXCLUSION,
    N_CONTOUR_POINTS - ENDPOINT_EXCLUSION
)

assert np.isfinite(
    H[:, interior_slice]
).all()

assert np.isnan(
    H[:, :ENDPOINT_EXCLUSION]
).all()

assert np.isnan(
    H[:, -ENDPOINT_EXCLUSION:]
).all()


print("\nH(s,t) generated.")

print("H shape:", H.shape)

print(
    "Maximum finite |H|:",
    np.nanmax(np.abs(H)),
    "pixels"
)


# ============================================================
# 15. FRAME-LEVEL QUALITY CONTROL
# ============================================================

records = []

for t in range(N_TRACK_FRAMES):

    if t == 0:

        step = np.zeros(
            N_CONTOUR_POINTS
        )

    else:

        step = np.linalg.norm(
            all_contours[t]
            - all_contours[t-1],
            axis=1
        )


    max_step = float(
        np.max(step)
    )

    rms_step = float(
        np.sqrt(
            np.mean(step**2)
        )
    )

    max_H = float(
        np.max(np.abs(H_all[t]))
    )


    inside = (

        (
            all_contours[t, :, 0] >= ROI_X_MIN
        )

        &

        (
            all_contours[t, :, 0] <= ROI_X_MAX - 1
        )

        &

        (
            all_contours[t, :, 1] >= ROI_Y_MIN
        )

        &

        (
            all_contours[t, :, 1] <= ROI_Y_MAX - 1
        )

    )


    flags = []

    if not np.all(inside):

        flags.append("outside_roi")

    if max_step > MAX_FRAME_DISPLACEMENT + 1e-8:

        flags.append("step_constraint_violation")

    if max_H > MAX_NORMAL_DISPLACEMENT + 1e-8:

        flags.append("normal_bound_violation")

    if ridge_scores[t] < MIN_RIDGE_RESPONSE_FLAG:

        flags.append("weak_ridge_response")


    records.append({

        "frame": int(t),

        "time_seconds": float(
            t * FRAME_INTERVAL_S
        ),

        "time_minutes": float(
            t * FRAME_INTERVAL_S / 60
        ),

        "mean_ridge_score": float(
            ridge_scores[t]
        ),

        "rms_step_displacement_px": rms_step,

        "max_step_displacement_px": max_step,

        "maximum_absolute_H_px": max_H,

        "inside_roi_fraction": float(
            np.mean(inside)
        ),

        "primary_window": bool(
            t <= PRIMARY_LAST_FRAME
        ),

        "audit_only": bool(
            t > PRIMARY_LAST_FRAME
        ),

        "quality_flags": ";".join(flags)

    })


qc_df = pd.DataFrame(
    records
)

primary_qc = qc_df[
    qc_df["frame"] <= PRIMARY_LAST_FRAME
].copy()


# ============================================================
# 16. HARD GEOMETRY CHECKS
# ============================================================

assert all_contours.shape == (
    57, 100, 2
)

assert H_all.shape == (
    57, 100
)

assert H.shape == (
    46, 100
)

assert np.isfinite(
    all_contours
).all()

assert np.isfinite(
    H_all
).all()

assert np.max(
    np.abs(H_all)
) <= 15.0 + 1e-9


step_array = np.linalg.norm(
    np.diff(all_contours, axis=0),
    axis=2
)

assert np.max(
    step_array
) <= 5.0 + 1e-8


assert np.all(
    np.diff(
        all_contours[:, :, 0],
        axis=1
    ) > 0
)


assert np.all(
    all_contours[:, :, 0] >= ROI_X_MIN
)

assert np.all(
    all_contours[:, :, 0] <= ROI_X_MAX - 1
)

assert np.all(
    all_contours[:, :, 1] >= ROI_Y_MIN
)

assert np.all(
    all_contours[:, :, 1] <= ROI_Y_MAX - 1
)


# ============================================================
# 17. TRACKING VISUALIZATION
# ============================================================

DISPLAY_FRAMES = [
    0, 7, 14, 21, 28,
    35, 42, 45, 56
]

fig, contour_axes = plt.subplots(
    3,
    3,
    figsize=(15, 12),
    squeeze=False
)

for index, t in enumerate(DISPLAY_FRAMES):

    ax = contour_axes.flat[index]

    ax.imshow(
        raw_mean_stack[t],
        cmap="gray",
        origin="upper",
        vmin=low,
        vmax=high
    )

    curve = all_contours[t]

    ax.plot(
        curve[:, 0] - ROI_X_MIN,
        curve[:, 1] - ROI_Y_MIN,
        color="cyan",
        linewidth=1.8
    )

    ax.scatter(
        curve[[0, -1], 0] - ROI_X_MIN,
        curve[[0, -1], 1] - ROI_Y_MIN,
        color="red",
        s=18
    )

    ax.set_title(
        f"T={t} | {t*FRAME_INTERVAL_S/60:.1f} min"
    )

    ax.set_xlabel("ROI X")
    ax.set_ylabel("ROI Y")


fig.suptitle(
    "Boundary-constrained C0 membrane tracking — Z=6,7,8"
)

fig.tight_layout()

tracking_path = (
    OUTPUT_DIR / "cell10B_bounded_tracking.png"
)

fig.savefig(
    tracking_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 18. H(s,t) HEATMAP
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 5.5)
)

mesh = ax.pcolormesh(
    s_reference,
    time_minutes,
    H,
    cmap="RdBu_r",
    shading="auto"
)

fig.colorbar(
    mesh,
    ax=ax,
    label="Normal displacement H (pixels)"
)

ax.set_xlabel(
    "Reference arc length s (pixels)"
)

ax.set_ylabel(
    "Time (minutes)"
)

ax.set_title(
    "Bounded membrane-interface normal displacement H(s,t)"
)

fig.tight_layout()

H_path = (
    OUTPUT_DIR / "cell10B_H_st_heatmap.png"
)

fig.savefig(
    H_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 19. TRACKING QUALITY VISUALIZATION
# ============================================================

fig, axes_qc = plt.subplots(
    3,
    1,
    figsize=(11, 9),
    sharex=True
)

time_all = qc_df[
    "time_minutes"
].to_numpy()


axes_qc[0].plot(
    time_all,
    qc_df["mean_ridge_score"],
    marker="."
)

axes_qc[0].set_ylabel(
    "Mean ridge response"
)


axes_qc[1].plot(
    time_all,
    qc_df["rms_step_displacement_px"],
    marker="."
)

axes_qc[1].axhline(
    5.0,
    linestyle="--",
    color="red"
)

axes_qc[1].set_ylabel(
    "RMS movement (pixels)"
)


axes_qc[2].plot(
    time_all,
    qc_df["maximum_absolute_H_px"],
    marker="."
)

axes_qc[2].axhline(
    15.0,
    linestyle="--",
    color="red"
)

axes_qc[2].set_ylabel(
    "Maximum |H| (pixels)"
)

axes_qc[2].set_xlabel(
    "Time (minutes)"
)


for ax in axes_qc:

    ax.axvline(
        PRIMARY_LAST_FRAME * FRAME_INTERVAL_S / 60,
        linestyle=":",
        color="black"
    )


fig.suptitle(
    "Cell 10B — Constrained tracking quality"
)

fig.tight_layout()

qc_path = (
    OUTPUT_DIR / "cell10B_tracking_quality.png"
)

fig.savefig(
    qc_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 20. SAVE NUMERICAL DATA
# ============================================================

npz_path = (
    OUTPUT_DIR / "cell10B_H_st_data.npz"
)

np.savez_compressed(

    npz_path,

    H=H,

    H_all=H_all,

    contours=all_contours,

    reference_contour=reference_xy,

    reference_normal=reference_normal,

    arc_length=s_reference,

    time_minutes=time_minutes,

    raw_mean_stack=raw_mean_stack[:46],

    primary_frame_indices=np.arange(46),

    audit_frame_indices=np.arange(46, 57),

    z_planes=np.asarray(Z_AVERAGE_PLANES),

    membrane_channel=MEMBRANE_CHANNEL

)


# ============================================================
# 21. POINTWISE CSV
# ============================================================

point_records = []

for t in range(PRIMARY_LAST_FRAME + 1):

    for j in range(N_CONTOUR_POINTS):

        h_value = H[t, j]

        if np.isfinite(h_value):

            h_output = float(h_value)

        else:

            # Endpoint-excluded values are represented as blanks.
            h_output = None


        point_records.append({

            "frame": int(t),

            "time_seconds": float(
                t * FRAME_INTERVAL_S
            ),

            "arc_point": int(j),

            "arc_length_px": float(
                s_reference[j]
            ),

            "x_px": float(
                all_contours[t, j, 0]
            ),

            "y_px": float(
                all_contours[t, j, 1]
            ),

            "normal_displacement_px": h_output

        })


point_df = pd.DataFrame(
    point_records
)

H_csv_path = (
    OUTPUT_DIR / "cell10B_H_st_pointwise.csv"
)

point_df.to_csv(
    H_csv_path,
    index=False
)


qc_csv_path = (
    OUTPUT_DIR / "cell10B_tracking_quality.csv"
)

qc_df.to_csv(
    qc_csv_path,
    index=False
)


# ============================================================
# 22. SAFE SUMMARY STATISTICS
# ============================================================

# IMPORTANT FIX:
#
# H contains intentional NaNs at excluded endpoints.
# Use H_all for the actual finite displacement maximum.
#
# np.max(abs(H)) would return NaN.
# np.nanmax(abs(H)) is also safe for endpoint-excluded H.

maximum_abs_H_all = float(
    np.max(np.abs(H_all))
)

maximum_abs_H_primary = float(
    np.max(
        np.abs(
            H_all[:PRIMARY_LAST_FRAME + 1]
        )
    )
)

maximum_abs_H_valid = float(
    np.nanmax(np.abs(H))
)

maximum_interframe_displacement = float(
    np.max(step_array)
)

minimum_inside_fraction = float(
    qc_df["inside_roi_fraction"].min()
)

mean_primary_ridge_score = float(
    primary_qc["mean_ridge_score"].mean()
)

low_ridge_response_frames = int(
    np.sum(
        primary_qc["quality_flags"].str.contains(
            "weak_ridge_response",
            regex=False
        )
    )
)

assert np.isfinite(maximum_abs_H_all)

assert np.isfinite(maximum_abs_H_primary)

assert np.isfinite(maximum_abs_H_valid)

assert np.isfinite(maximum_interframe_displacement)

assert np.isfinite(minimum_inside_fraction)

assert np.isfinite(mean_primary_ridge_score)


# ============================================================
# 23. REPRODUCIBILITY REPORT
# ============================================================

report = {

    "dataset": DATA_FILENAME,

    "axes": tiff_axes,

    "shape": list(shape),

    "membrane_channel": 0,

    "z_planes_averaged": Z_AVERAGE_PLANES,

    "primary_window": [0, 45],

    "audit_window": [46, 56],

    "frame_interval_seconds": FRAME_INTERVAL_S,

    "roi_xyxy": [
        ROI_X_MIN,
        ROI_X_MAX,
        ROI_Y_MIN,
        ROI_Y_MAX
    ],

    "geometry": "open left-to-right interface",

    "reference_curve": (
        "T=0 DP-refined open interface."
    ),

    "tracking_method": (
        "Bounded normal-ray dynamic programming "
        "using C0-derived Sato ridge evidence."
    ),

    "normal_displacement_bound_px": 15.0,

    "maximum_interframe_displacement_px": 5.0,

    "endpoint_condition": "fixed endpoints",

    "maximum_adjacent_normal_offset_change_px": 3.0,

    "photobleaching_correction": False,

    "channel_1_segmentation": False,

    "artificial_contour_closure": False,

    "xy_calibration": (
        "Not verified; all measurements remain in pixels."
    ),

    "number_of_points": int(
        N_CONTOUR_POINTS
    ),

    "primary_H_shape": list(H.shape),

    "endpoint_exclusion_points": int(
        ENDPOINT_EXCLUSION
    ),

    "endpoint_nan_handling": (
        "First and last 3 contour samples are intentionally "
        "excluded from H statistics. Stored as NaN in NPZ "
        "and blank values in the pointwise CSV."
    ),

    "maximum_observed_abs_H_all_px": (
        maximum_abs_H_all
    ),

    "maximum_observed_abs_H_primary_px": (
        maximum_abs_H_primary
    ),

    "maximum_valid_abs_H_px": (
        maximum_abs_H_valid
    ),

    "maximum_observed_interframe_displacement_px": (
        maximum_interframe_displacement
    ),

    "minimum_inside_roi_fraction": (
        minimum_inside_fraction
    ),

    "initial_seed_adjustment_max_px": float(
        np.max(initial_adjustment)
    ),

    "mean_primary_ridge_score": (
        mean_primary_ridge_score
    ),

    "low_ridge_response_frames": (
        low_ridge_response_frames
    ),

    "interpretation": (
        "H(s,t) is a normal displacement of an open optical "
        "interface relative to the DP-refined first-frame "
        "reference curve. It is not a direct measurement "
        "of mechanical stress or material viscosity."
    )

}


# ============================================================
# 24. JSON SANITIZATION AND SAVING — FIXED
# ============================================================

# Recursively remove every non-finite numerical value
# before strict JSON serialization.

report = make_json_serializable(
    report
)

report_path = (
    OUTPUT_DIR / "cell10B_extraction_report.json"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4,
        allow_nan=False
    )


# ============================================================
# 25. REOPEN AND VERIFY JSON
# ============================================================

with open(
    report_path,
    "r",
    encoding="utf-8"
) as f:

    verified_report = json.load(f)


assert verified_report["axes"] == "TZCYX"

assert verified_report["primary_H_shape"] == [
    46, 100
]

assert verified_report[
    "maximum_observed_abs_H_all_px"
] is not None

assert verified_report[
    "maximum_valid_abs_H_px"
] is not None

assert (
    verified_report["endpoint_exclusion_points"]
    == 3
)

print("\nJSON serialization: PASSED")

print("JSON reopening: PASSED")

print("JSON strict compliance: PASSED")


# ============================================================
# 26. FINAL INTEGRITY CHECKS
# ============================================================

assert H.shape == (
    46, 100
)

assert np.isfinite(
    H[:, interior_slice]
).all()

assert np.isnan(
    H[:, :ENDPOINT_EXCLUSION]
).all()

assert np.isnan(
    H[:, -ENDPOINT_EXCLUSION:]
).all()

assert np.isfinite(H_all).all()

assert maximum_abs_H_all <= (
    MAX_NORMAL_DISPLACEMENT + 1e-9
)

assert maximum_interframe_displacement <= (
    MAX_FRAME_DISPLACEMENT + 1e-8
)

assert minimum_inside_fraction == 1.0

assert np.all(
    np.diff(
        all_contours[:, :, 0],
        axis=1
    ) > 0
)


# ============================================================
# 27. FINAL OUTPUT VERIFICATION
# ============================================================

output_files = [

    seed_overlay_path,

    tracking_path,

    H_path,

    qc_path,

    npz_path,

    H_csv_path,

    qc_csv_path,

    report_path

]

for path in output_files:

    assert path.exists(), (
        f"Missing output: {path}"
    )

    assert path.stat().st_size > 0, (
        f"Empty output: {path}"
    )

    print("VERIFIED:", path)


# ============================================================
# 28. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("CELL 10B — COMPLETED")

print("=" * 72)

print("\nTRACKING CONFIGURATION")

print("Method: Bounded dynamic programming")

print("Channel: C0 only")

print("Z planes:", Z_AVERAGE_PLANES)

print("Primary frames:", PRIMARY_LAST_FRAME + 1)

print("Audit frames:", AUDIT_LAST_FRAME - PRIMARY_LAST_FRAME)


print("\nINTERFACE GEOMETRY")

print("Contour representation: OPEN")

print("Artificial closure: NO")

print("Endpoints fixed: YES")

print("All contours inside ROI: YES")


print("\nDISPLACEMENT VALIDATION")

print(
    "Maximum absolute H:",
    maximum_abs_H_all,
    "pixels"
)

print(
    "Maximum interframe movement:",
    maximum_interframe_displacement,
    "pixels"
)

print(
    "H(s,t) shape:",
    H.shape
)

print(
    "Endpoint exclusion:",
    ENDPOINT_EXCLUSION,
    "points per side"
)


print("\nJSON VALIDATION")

print("NaN sanitization: PASSED")

print("Serialization: PASSED")

print("Reopening: PASSED")

print("Strict JSON compliance: PASSED")


print("\nIMPORTANT SCIENTIFIC LIMITATION")

print(
    "A geometrically bounded contour is not automatically "
    "a biologically validated membrane contour. "
    "Visual ridge alignment and tracking quality must "
    "still be independently reviewed."
)


print("\nNeural GLE fitting: NOT YET PERFORMED")

print("\nAll Cell 10B execution checks passed.")
