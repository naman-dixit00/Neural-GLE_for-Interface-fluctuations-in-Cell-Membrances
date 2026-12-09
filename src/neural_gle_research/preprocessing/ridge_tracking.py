# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [23]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 23 ----------------
# ============================================================
# CELL 10
# BACKGROUND-CORRECTED MEMBRANE RIDGE TRACKING
# AND LOCAL NORMAL DISPLACEMENT H(s,t)
#
# Dataset:
# 6D_Arp66b_NSC2_time_20_sec_per_frame.tif
#
# C0 = PLCδ-PH-mCherry
# Z = 7 (provisional)
#
# Primary window: T = 0...45
# Additional QC: T = 46...56
#
# Method:
#   1. Background correction
#   2. Sato ridge enhancement
#   3. Open active-contour tracking
#   4. Arc-length resampling
#   5. Local normal-displacement calculation
#
# No Arp66b pixels are used in segmentation.
# No artificial contour closure is applied.
# No photobleaching correction is applied.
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

from pathlib import Path

from scipy.ndimage import (
    gaussian_filter,
    map_coordinates
)

from skimage.filters import sato
from skimage.segmentation import active_contour
from skimage.draw import line
from skimage.morphology import binary_dilation, disk


# ============================================================
# 1. EXPERIMENTAL CONFIGURATION
# ============================================================

PROVISIONAL_Z = 7

MEMBRANE_CHANNEL = 0

PRIMARY_LAST_FRAME = 45

AUDIT_LAST_FRAME = 56

PRIMARY_FRAMES = np.arange(
    PRIMARY_LAST_FRAME + 1
)

AUDIT_FRAMES = np.arange(
    PRIMARY_LAST_FRAME + 1,
    AUDIT_LAST_FRAME + 1
)

FRAME_INTERVAL_S = 20.0

# Context ROI with an extra margin around the actual target.
# Coordinates are in the original 317x317 TIFF.

ROI_X_MIN = 105
ROI_X_MAX = 245

ROI_Y_MIN = 175
ROI_Y_MAX = 290

# User-provided approximate ICB interface geometry.
#
# The curve begins at the left lower endpoint,
# passes through the constricted upper-central region,
# and ends at the right lower endpoint.
#
# These coordinates must be visually checked against C0.

INITIAL_CONTOUR_XY = np.array([
    [115, 263],
    [124, 248],
    [135, 233],
    [146, 219],
    [156, 209],
    [165, 203],
    [173, 200],
    [182, 205],
    [193, 215],
    [205, 230],
    [220, 247],
    [235, 263]
], dtype=np.float64)

# Numerical parameters
N_CONTOUR_POINTS = 100

BACKGROUND_SIGMA = 12.0

RIDGE_SIGMAS = (1, 2, 3)

RIDGE_SMOOTHING = 0.5

ACTIVE_ALPHA = 0.015

ACTIVE_BETA = 2.0

ACTIVE_GAMMA = 0.01

ACTIVE_MAX_ITER = 250

ACTIVE_MAX_MOVE = 1.0

# Normal sampling distance for ridge-quality diagnostics.
NORMAL_OFFSET_PX = 3.0

# Exclude endpoints from H analysis because open-curve
# endpoints are more sensitive to tracking and boundary effects.
ENDPOINT_EXCLUSION = 3

# QC thresholds are diagnostic flags, not automatic
# rejection criteria.
LARGE_STEP_THRESHOLD_PX = 8.0

MIN_RIDGE_SNR_FLAG = 1.0

OUTPUT_DIR = Path(OUTPUT_DIR)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. INPUT AND GEOMETRY VALIDATION
# ============================================================

assert DATA_PATH.exists()

assert tiff_axes == "TZCYX"

assert shape == (
    114, 15, 2, 317, 317
)

assert PROVISIONAL_Z == 7

assert MEMBRANE_CHANNEL == 0

assert AUDIT_LAST_FRAME < T

assert PRIMARY_LAST_FRAME < AUDIT_LAST_FRAME

assert (
    0 <= ROI_X_MIN < ROI_X_MAX <= X
)

assert (
    0 <= ROI_Y_MIN < ROI_Y_MAX <= Y
)

assert INITIAL_CONTOUR_XY.ndim == 2

assert INITIAL_CONTOUR_XY.shape[1] == 2

assert np.all(
    INITIAL_CONTOUR_XY[:, 0] >= ROI_X_MIN
)

assert np.all(
    INITIAL_CONTOUR_XY[:, 0] <= ROI_X_MAX
)

assert np.all(
    INITIAL_CONTOUR_XY[:, 1] >= ROI_Y_MIN
)

assert np.all(
    INITIAL_CONTOUR_XY[:, 1] <= ROI_Y_MAX
)

assert np.all(
    np.linalg.norm(
        np.diff(INITIAL_CONTOUR_XY, axis=0),
        axis=1
    ) > 0
)

print("=" * 72)
print("CELL 10 — C0 MEMBRANE INTERFACE EXTRACTION")
print("=" * 72)

print("Working Z:", PROVISIONAL_Z)
print("Channel:", MEMBRANE_CHANNEL)

print("Primary frames:", len(PRIMARY_FRAMES))
print("Audit frames:", len(AUDIT_FRAMES))

print(
    "Primary observation duration:",
    PRIMARY_LAST_FRAME * FRAME_INTERVAL_S,
    "seconds"
)

print("ROI:", (
    ROI_X_MIN,
    ROI_X_MAX,
    ROI_Y_MIN,
    ROI_Y_MAX
))

print("Initial contour points:", len(INITIAL_CONTOUR_XY))


# ============================================================
# 3. EXTRACT C0 ONLY FROM ORIGINAL TIFF
# ============================================================

ROI_WIDTH = ROI_X_MAX - ROI_X_MIN

ROI_HEIGHT = ROI_Y_MAX - ROI_Y_MIN

N_TRACK_FRAMES = AUDIT_LAST_FRAME + 1

raw_stack = np.empty(
    (
        N_TRACK_FRAMES,
        ROI_HEIGHT,
        ROI_WIDTH
    ),
    dtype=np.float32
)

with tifffile.TiffFile(DATA_PATH) as tif:

    assert tif.series[0].axes == "TZCYX"

    for t in range(N_TRACK_FRAMES):

        page_idx = (
            (t * Z + PROVISIONAL_Z) * C
            + MEMBRANE_CHANNEL
        )

        image = tif.pages[
            page_idx
        ].asarray()

        assert image.shape == (Y, X)

        # Read C0 only.
        # C1 is deliberately excluded from this pipeline.

        raw_stack[t] = image[
            ROI_Y_MIN:ROI_Y_MAX,
            ROI_X_MIN:ROI_X_MAX
        ].astype(np.float32)

print("\nRaw C0 stack loaded:", raw_stack.shape)

assert raw_stack.shape == (
    57,
    ROI_HEIGHT,
    ROI_WIDTH
)


# ============================================================
# 4. BACKGROUND CORRECTION
# ============================================================

# Subtract broad spatial background from each image.
# This is not temporal photobleaching correction.

background_stack = np.empty_like(raw_stack)

corrected_stack = np.empty_like(raw_stack)

for t in range(N_TRACK_FRAMES):

    background = gaussian_filter(
        raw_stack[t],
        sigma=BACKGROUND_SIGMA,
        mode="reflect"
    )

    corrected = (
        raw_stack[t] - background
    )

    corrected = np.maximum(
        corrected,
        0.0
    )

    corrected_stack[t] = gaussian_filter(
        corrected,
        sigma=0.8
    )

    background_stack[t] = background


print("Background correction completed.")

print(
    "Negative residual values clipped:",
    "YES — for ridge-detection preprocessing only."
)

print(
    "Original raw images preserved:",
    "YES"
)


# ============================================================
# 5. BRIGHT MEMBRANE RIDGE ENHANCEMENT
# ============================================================

ridge_stack = np.empty_like(
    corrected_stack
)

print("\nComputing Sato ridge responses...")

for t in range(N_TRACK_FRAMES):

    ridge = sato(
        corrected_stack[t],
        sigmas=RIDGE_SIGMAS,
        black_ridges=False
    )

    ridge = np.maximum(
        ridge,
        0.0
    )

    ridge_stack[t] = gaussian_filter(
        ridge.astype(np.float32),
        sigma=RIDGE_SMOOTHING
    )


# ------------------------------------------------------------
# Fixed global scale based on early high-SNR reference frames.
# No individual frame contrast normalization.
# ------------------------------------------------------------

EARLY_SCALE_FRAMES = [
    0, 14, 28, 42
]

early_ridge_values = np.concatenate([
    ridge_stack[t].ravel()
    for t in EARLY_SCALE_FRAMES
])

RIDGE_SCALE = float(
    np.percentile(
        early_ridge_values,
        99.5
    )
)

if not np.isfinite(RIDGE_SCALE) or RIDGE_SCALE <= 0:

    raise ValueError(
        "Invalid global ridge scaling factor. "
        "Check the membrane-channel signal."
    )

ridge_tracking_stack = np.clip(
    ridge_stack / RIDGE_SCALE,
    0.0,
    1.0
)

print("Fixed ridge scaling factor:", RIDGE_SCALE)

print(
    "Frame-specific normalization:",
    "NOT USED"
)

print(
    "Photobleaching correction:",
    "NOT USED"
)


# ============================================================
# 6. ARC-LENGTH RESAMPLING
# ============================================================

def resample_open_curve(xy, n_points):

    """
    Resample an open 2D curve at uniform arc-length positions.

    Input:
        xy: N x 2 array of [x, y] coordinates.

    Output:
        n_points x 2 array.

    The curve is NOT closed.
    """

    xy = np.asarray(
        xy,
        dtype=np.float64
    )

    if xy.ndim != 2 or xy.shape[1] != 2:

        raise ValueError(
            "Curve must be N x 2."
        )

    segment_lengths = np.linalg.norm(
        np.diff(xy, axis=0),
        axis=1
    )

    keep = np.concatenate([
        [True],
        segment_lengths > 1e-8
    ])

    xy = xy[keep]

    if len(xy) < 4:

        raise ValueError(
            "Insufficient distinct contour points."
        )

    segment_lengths = np.linalg.norm(
        np.diff(xy, axis=0),
        axis=1
    )

    cumulative_length = np.concatenate([
        [0.0],
        np.cumsum(segment_lengths)
    ])

    total_length = float(
        cumulative_length[-1]
    )

    if total_length <= 0:

        raise ValueError(
            "Contour has zero length."
        )

    target_length = np.linspace(
        0.0,
        total_length,
        n_points
    )

    x = np.interp(
        target_length,
        cumulative_length,
        xy[:, 0]
    )

    y = np.interp(
        target_length,
        cumulative_length,
        xy[:, 1]
    )

    return np.column_stack([
        x, y
    ])


# ============================================================
# 7. INITIAL SEED CONTOUR
# ============================================================

initial_xy = resample_open_curve(
    INITIAL_CONTOUR_XY,
    N_CONTOUR_POINTS
)

# Convert global [x,y] to local [row,column].
initial_snake_rc = np.column_stack([
    initial_xy[:, 1] - ROI_Y_MIN,
    initial_xy[:, 0] - ROI_X_MIN
])

# Validate first-frame initial placement visually.

fig, ax = plt.subplots(
    figsize=(8, 7)
)

ax.imshow(
    raw_stack[0],
    cmap="gray",
    vmin=contrast_limits[MEMBRANE_CHANNEL][0],
    vmax=contrast_limits[MEMBRANE_CHANNEL][1],
    origin="upper"
)

ax.plot(
    initial_snake_rc[:, 1],
    initial_snake_rc[:, 0],
    color="cyan",
    linewidth=2,
    marker=".",
    markersize=3,
    label="Initial editable contour"
)

ax.set_title(
    "Initial membrane tracking curve — C0, Z=7, T=0"
)

ax.set_xlabel(
    "ROI X coordinate (pixels)"
)

ax.set_ylabel(
    "ROI Y coordinate (pixels)"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "cell10_initial_contour_seed.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 8. ACTIVE-CONTOUR TRACKING
# ============================================================

contours_xy = []

tracking_records = []

previous_snake_rc = initial_snake_rc.copy()

print("\nStarting open active-contour tracking...")


for t in range(N_TRACK_FRAMES):

    tracking_image = ridge_tracking_stack[t]

    if t == 0:

        initial_snake = initial_snake_rc.copy()

    else:

        initial_snake = previous_snake_rc.copy()


    # --------------------------------------------------------
    # Active contour
    # --------------------------------------------------------

    snake_rc = active_contour(
        tracking_image,
        initial_snake,

        alpha=ACTIVE_ALPHA,

        beta=ACTIVE_BETA,

        gamma=ACTIVE_GAMMA,

        w_line=1.0,

        w_edge=0.0,

        boundary_condition="free",

        max_px_move=ACTIVE_MAX_MOVE,

        max_num_iter=ACTIVE_MAX_ITER,

        convergence=0.1
    )


    snake_rc = np.asarray(
        snake_rc,
        dtype=np.float64
    )

    if (
        snake_rc.ndim != 2
        or snake_rc.shape[1] != 2
        or not np.all(np.isfinite(snake_rc))
    ):

        raise RuntimeError(
            f"Invalid active contour at frame {t}."
        )


    # --------------------------------------------------------
    # Preserve contour orientation
    # --------------------------------------------------------

    if t > 0:

        forward_error = np.mean(
            np.linalg.norm(
                snake_rc - previous_snake_rc,
                axis=1
            )
        )

        reverse_error = np.mean(
            np.linalg.norm(
                snake_rc[::-1] - previous_snake_rc,
                axis=1
            )
        )

        if reverse_error < forward_error:

            snake_rc = snake_rc[::-1].copy()


    # --------------------------------------------------------
    # Convert local [row,column] to global [x,y]
    # --------------------------------------------------------

    xy = np.column_stack([
        snake_rc[:, 1] + ROI_X_MIN,
        snake_rc[:, 0] + ROI_Y_MIN
    ])


    # Uniform arc-length sampling.
    xy = resample_open_curve(
        xy,
        N_CONTOUR_POINTS
    )


    # Track remains open.
    # No closing segment is added.

    contours_xy.append(
        xy.copy()
    )


    # --------------------------------------------------------
    # Tracking displacement relative to previous frame
    # --------------------------------------------------------

    if t == 0:

        rms_step = 0.0
        max_step = 0.0

    else:

        point_displacement = np.linalg.norm(
            xy - contours_xy[t-1],
            axis=1
        )

        rms_step = float(
            np.sqrt(
                np.mean(point_displacement**2)
            )
        )

        max_step = float(
            np.max(point_displacement)
        )


    # --------------------------------------------------------
    # Current curve geometry
    # --------------------------------------------------------

    segments = np.diff(
        xy,
        axis=0
    )

    contour_length = float(
        np.sum(
            np.linalg.norm(
                segments,
                axis=1
            )
        )
    )

    inside_fraction = float(
        np.mean(
            (xy[:, 0] >= ROI_X_MIN)
            & (xy[:, 0] < ROI_X_MAX)
            & (xy[:, 1] >= ROI_Y_MIN)
            & (xy[:, 1] < ROI_Y_MAX)
        )
    )


    # --------------------------------------------------------
    # Local normal directions
    # --------------------------------------------------------

    tangent = np.gradient(
        xy,
        axis=0
    )

    tangent_norm = np.linalg.norm(
        tangent,
        axis=1
    )

    tangent_norm = np.maximum(
        tangent_norm,
        1e-8
    )

    tangent = (
        tangent / tangent_norm[:, None]
    )

    normal = np.column_stack([
        -tangent[:, 1],
        tangent[:, 0]
    ])


    # --------------------------------------------------------
    # Sample membrane ridge and neighbouring background
    # --------------------------------------------------------

    corrected = corrected_stack[t]

    center_values = map_coordinates(
        corrected,
        [
            xy[:, 1] - ROI_Y_MIN,
            xy[:, 0] - ROI_X_MIN
        ],
        order=1,
        mode="nearest"
    )

    plus_xy = (
        xy + NORMAL_OFFSET_PX * normal
    )

    minus_xy = (
        xy - NORMAL_OFFSET_PX * normal
    )

    plus_values = map_coordinates(
        corrected,
        [
            plus_xy[:, 1] - ROI_Y_MIN,
            plus_xy[:, 0] - ROI_X_MIN
        ],
        order=1,
        mode="nearest"
    )

    minus_values = map_coordinates(
        corrected,
        [
            minus_xy[:, 1] - ROI_Y_MIN,
            minus_xy[:, 0] - ROI_X_MIN
        ],
        order=1,
        mode="nearest"
    )

    local_side_background = (
        0.5 * (plus_values + minus_values)
    )

    ridge_excess = (
        center_values - local_side_background
    )

    ridge_contrast = float(
        np.median(ridge_excess)
    )

    # Robust local dispersion of ridge contrast.
    ridge_noise = float(
        1.4826 * np.median(
            np.abs(
                ridge_excess - np.median(ridge_excess)
            )
        )
    )

    ridge_snr = float(
        ridge_contrast / max(ridge_noise, 1e-8)
    )

    # --------------------------------------------------------
    # Diagnostic flags
    # --------------------------------------------------------

    flags = []

    if ridge_contrast <= 0:

        flags.append(
            "nonpositive_ridge_contrast"
        )

    if ridge_snr < MIN_RIDGE_SNR_FLAG:

        flags.append(
            "low_local_ridge_snr"
        )

    if rms_step > LARGE_STEP_THRESHOLD_PX:

        flags.append(
            "large_tracking_step"
        )

    if inside_fraction < 0.98:

        flags.append(
            "contour_outside_roi"
        )

    if t > PRIMARY_LAST_FRAME:

        flags.append(
            "audit_only_low_snr_window"
        )


    # --------------------------------------------------------
    # Store frame metadata
    # --------------------------------------------------------

    tracking_records.append({

        "frame": int(t),

        "time_seconds": float(
            t * FRAME_INTERVAL_S
        ),

        "time_minutes": float(
            t * FRAME_INTERVAL_S / 60.0
        ),

        "z_index": int(PROVISIONAL_Z),

        "contour_length_pixels": contour_length,

        "median_ridge_intensity": float(
            np.median(center_values)
        ),

        "ridge_contrast": ridge_contrast,

        "ridge_noise": ridge_noise,

        "ridge_snr": ridge_snr,

        "rms_step_displacement_pixels": rms_step,

        "max_step_displacement_pixels": max_step,

        "inside_roi_fraction": inside_fraction,

        "primary_analysis_window": bool(
            t <= PRIMARY_LAST_FRAME
        ),

        "audit_only": bool(
            t > PRIMARY_LAST_FRAME
        ),

        "quality_flags": ";".join(flags)

    })


    previous_snake_rc = np.column_stack([
        xy[:, 1] - ROI_Y_MIN,
        xy[:, 0] - ROI_X_MIN
    ])


    if (t + 1) % 10 == 0:

        print(
            f"Frame {t+1}/{N_TRACK_FRAMES} | "
            f"length={contour_length:.2f}px | "
            f"ridge contrast={ridge_contrast:.3f} | "
            f"SNR={ridge_snr:.3f} | "
            f"step RMSE={rms_step:.2f}px"
        )


contours_xy = np.asarray(
    contours_xy,
    dtype=np.float64
)

tracking_df = pd.DataFrame(
    tracking_records
)

assert contours_xy.shape == (
    N_TRACK_FRAMES,
    N_CONTOUR_POINTS,
    2
)

assert tracking_df.shape[0] == N_TRACK_FRAMES

print("\nContour tracking completed.")
print("Contour array:", contours_xy.shape)


# ============================================================
# 9. VISUAL VALIDATION OF TRACKED CONTOURS
# ============================================================

DISPLAY_TIMES = [
    0, 7, 14, 21, 28, 35, 42, 49, 56
]

fig, contour_axes = plt.subplots(
    3,
    3,
    figsize=(15, 12),
    squeeze=False
)

for index, t in enumerate(DISPLAY_TIMES):

    ax = contour_axes.flat[index]

    # Original C0 channel, fixed display scale.
    ax.imshow(
        raw_stack[t],
        cmap="gray",
        vmin=contrast_limits[MEMBRANE_CHANNEL][0],
        vmax=contrast_limits[MEMBRANE_CHANNEL][1],
        origin="upper"
    )

    xy = contours_xy[t]

    ax.plot(
        xy[:, 0] - ROI_X_MIN,
        xy[:, 1] - ROI_Y_MIN,
        color="cyan",
        linewidth=1.8,
        label="Tracked C0 interface"
    )

    ax.scatter(
        [
            xy[0, 0] - ROI_X_MIN,
            xy[-1, 0] - ROI_X_MIN
        ],
        [
            xy[0, 1] - ROI_Y_MIN,
            xy[-1, 1] - ROI_Y_MIN
        ],
        color="red",
        s=15
    )

    ax.set_title(
        f"T={t} | {t*FRAME_INTERVAL_S/60:.1f} min"
    )

    ax.set_xticks(
        np.arange(0, ROI_WIDTH+1, 25)
    )

    ax.set_yticks(
        np.arange(0, ROI_HEIGHT+1, 25)
    )

    ax.set_xlabel("ROI X")
    ax.set_ylabel("ROI Y")

    ax.legend(
        fontsize=7,
        loc="best"
    )


fig.suptitle(
    "Open C0 membrane ridge tracking — Z=7",
    fontsize=15
)

fig.tight_layout()

tracking_overlay_path = (
    OUTPUT_DIR / "cell10_tracked_membrane_contours.png"
)

fig.savefig(
    tracking_overlay_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 10. TRACKING QUALITY PLOT
# ============================================================

fig, axes_qc = plt.subplots(
    3,
    1,
    figsize=(11, 9),
    sharex=True
)

time_minutes = tracking_df[
    "time_minutes"
].values

axes_qc[0].plot(
    time_minutes,
    tracking_df["ridge_contrast"],
    marker=".",
    label="Median ridge excess"
)

axes_qc[0].axvline(
    PRIMARY_LAST_FRAME * FRAME_INTERVAL_S / 60,
    linestyle="--",
    label="Primary window boundary"
)

axes_qc[0].set_ylabel("Ridge contrast")
axes_qc[0].legend()


axes_qc[1].plot(
    time_minutes,
    tracking_df["ridge_snr"],
    marker="."
)

axes_qc[1].axhline(
    MIN_RIDGE_SNR_FLAG,
    linestyle="--",
    color="red",
    label="Review threshold"
)

axes_qc[1].set_ylabel("Ridge SNR")
axes_qc[1].legend()


axes_qc[2].plot(
    time_minutes,
    tracking_df["rms_step_displacement_pixels"],
    marker="."
)

axes_qc[2].axhline(
    LARGE_STEP_THRESHOLD_PX,
    linestyle="--",
    color="red",
    label="Review threshold"
)

axes_qc[2].set_ylabel("Step displacement (px)")
axes_qc[2].set_xlabel("Time (minutes)")
axes_qc[2].legend()


fig.suptitle(
    "Tracked interface quality diagnostics"
)

fig.tight_layout()

qc_path = (
    OUTPUT_DIR / "cell10_tracking_quality.png"
)

fig.savefig(
    qc_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 11. COMPUTE LOCAL NORMAL DISPLACEMENT H(s,t)
# ============================================================

# The first accepted geometry is used as the reference contour.
# This is a relative displacement field, not an absolute
# mechanical deformation measurement.

primary_contours = contours_xy[
    :PRIMARY_LAST_FRAME + 1
]

assert primary_contours.shape[0] == 46


reference_xy = primary_contours[0].copy()


# Reference arc-length coordinate.
reference_segments = np.diff(
    reference_xy,
    axis=0
)

reference_segment_lengths = np.linalg.norm(
    reference_segments,
    axis=1
)

s_reference = np.concatenate([
    [0.0],
    np.cumsum(reference_segment_lengths)
])

assert np.all(
    np.diff(s_reference) > 0
)


# Tangent of the reference curve.
reference_tangent = np.gradient(
    reference_xy,
    s_reference,
    axis=0,
    edge_order=2
)

tangent_norm = np.linalg.norm(
    reference_tangent,
    axis=1
)

tangent_norm = np.maximum(
    tangent_norm,
    1e-10
)

reference_tangent = (
    reference_tangent / tangent_norm[:, None]
)


# Unit reference normal.
reference_normal = np.column_stack([
    -reference_tangent[:, 1],
    reference_tangent[:, 0]
])


# Matrices:
# H[t,j] = displacement along reference normal.
# G[t,j] = displacement along reference tangent.

H_full = np.empty(
    (
        len(primary_contours),
        N_CONTOUR_POINTS
    ),
    dtype=np.float64
)

G_full = np.empty_like(H_full)

for t in range(len(primary_contours)):

    displacement = (
        primary_contours[t] - reference_xy
    )

    H_full[t] = np.sum(
        displacement * reference_normal,
        axis=1
    )

    G_full[t] = np.sum(
        displacement * reference_tangent,
        axis=1
    )


# Endpoint exclusion:
# Local normal displacement near open-curve endpoints
# is more sensitive to tracking and boundary effects.

H = H_full.copy()
G = G_full.copy()

if ENDPOINT_EXCLUSION > 0:

    H[:, :ENDPOINT_EXCLUSION] = np.nan
    H[:, -ENDPOINT_EXCLUSION:] = np.nan

    G[:, :ENDPOINT_EXCLUSION] = np.nan
    G[:, -ENDPOINT_EXCLUSION:] = np.nan


time_minutes_primary = (
    PRIMARY_FRAMES * FRAME_INTERVAL_S / 60.0
)

print("\n" + "=" * 72)
print("LOCAL NORMAL DISPLACEMENT FIELD")
print("=" * 72)

print("H(s,t) shape:", H.shape)
print("Arc-length points:", len(s_reference))
print("Primary frames:", len(time_minutes_primary))

print("Arc length:", s_reference[-1], "pixels")
print("Endpoint exclusion:", ENDPOINT_EXCLUSION)


# ============================================================
# 12. PLOT H(s,t) HEATMAP
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 5.5)
)

mesh = ax.pcolormesh(
    s_reference,
    time_minutes_primary,
    H,
    shading="auto",
    cmap="RdBu_r"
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
    r"ICB-adjacent membrane normal displacement $H(s,t)$"
)

fig.tight_layout()

H_heatmap_path = (
    OUTPUT_DIR / "cell10_H_st_heatmap.png"
)

fig.savefig(
    H_heatmap_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 13. H(s,t) SELECTED-TIME VISUALIZATION
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 5)
)

for t in [
    0, 7, 14, 21, 28, 35, 42, 45
]:

    ax.plot(
        s_reference,
        H[t],
        label=f"{t*FRAME_INTERVAL_S/60:.1f} min"
    )

ax.set_xlabel(
    "Reference arc length s (pixels)"
)

ax.set_ylabel(
    "Normal displacement H (pixels)"
)

ax.set_title(
    "Membrane normal-displacement profiles"
)

ax.legend(
    ncol=2,
    fontsize=8
)

fig.tight_layout()

profiles_path = (
    OUTPUT_DIR / "cell10_H_profiles.png"
)

fig.savefig(
    profiles_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 14. FRAME-LEVEL CONTOUR QUALITY SUMMARY
# ============================================================

primary_tracking_df = tracking_df[
    tracking_df["frame"] <= PRIMARY_LAST_FRAME
].copy()

audit_tracking_df = tracking_df[
    tracking_df["frame"] > PRIMARY_LAST_FRAME
].copy()

print("\nPRIMARY WINDOW QUALITY")
print("----------------------")

print(
    "Frames:",
    len(primary_tracking_df)
)

print(
    "Median ridge contrast:",
    primary_tracking_df[
        "ridge_contrast"
    ].median()
)

print(
    "Median ridge SNR:",
    primary_tracking_df[
        "ridge_snr"
    ].median()
)

print(
    "Frames with low SNR:",
    int(
        np.sum(
            primary_tracking_df["ridge_snr"]
            < MIN_RIDGE_SNR_FLAG
        )
    )
)

print(
    "Frames with large tracking step:",
    int(
        np.sum(
            primary_tracking_df[
                "rms_step_displacement_pixels"
            ] > LARGE_STEP_THRESHOLD_PX
        )
    )
)


print("\nADDITIONAL AUDIT WINDOW")
print("-----------------------")

print(
    "Frames:",
    len(audit_tracking_df)
)

print(
    "Median ridge contrast:",
    audit_tracking_df[
        "ridge_contrast"
    ].median()
)

print(
    "Median ridge SNR:",
    audit_tracking_df[
        "ridge_snr"
    ].median()
)


# ============================================================
# 15. SAVE CONTOURS, H(s,t), AND TRACKING METADATA
# ============================================================

np.savez_compressed(

    OUTPUT_DIR / "cell10_H_st_interface_data.npz",

    H=H,

    H_full=H_full,

    tangential_displacement=G,

    reference_xy=reference_xy,

    contours_xy=contours_xy,

    reference_arc_length=s_reference,

    reference_normal=reference_normal,

    time_minutes=time_minutes_primary,

    primary_frame_indices=PRIMARY_FRAMES,

    z_index=PROVISIONAL_Z,

    frame_interval_seconds=FRAME_INTERVAL_S,

    xy_units="pixels"

)


# Save pointwise interface table.
point_records = []

for t in range(len(primary_contours)):

    for j in range(N_CONTOUR_POINTS):

        point_records.append({

            "frame": int(t),

            "time_seconds": float(
                t * FRAME_INTERVAL_S
            ),

            "time_minutes": float(
                t * FRAME_INTERVAL_S / 60.0
            ),

            "point_index": int(j),

            "arc_length_pixels": float(
                s_reference[j]
            ),

            "x_reference_pixels": float(
                reference_xy[j, 0]
            ),

            "y_reference_pixels": float(
                reference_xy[j, 1]
            ),

            "x_observed_pixels": float(
                primary_contours[t, j, 0]
            ),

            "y_observed_pixels": float(
                primary_contours[t, j, 1]
            ),

            "normal_displacement_pixels": (
                float(H[t, j])
                if np.isfinite(H[t, j])
                else None
            ),

            "tangential_displacement_pixels": (
                float(G[t, j])
                if np.isfinite(G[t, j])
                else None
            )

        })


H_dataframe = pd.DataFrame(
    point_records
)

H_csv_path = (
    OUTPUT_DIR / "cell10_H_st_pointwise.csv"
)

H_dataframe.to_csv(
    H_csv_path,
    index=False
)


# Save frame-level QC.
tracking_csv_path = (
    OUTPUT_DIR / "cell10_contour_tracking_quality.csv"
)

tracking_df.to_csv(
    tracking_csv_path,
    index=False
)


# ============================================================
# 16. COMPLETE REPRODUCIBILITY REPORT
# ============================================================

report = {

    "dataset": DATA_FILENAME,

    "tiff_axes": tiff_axes,

    "tiff_shape": list(shape),

    "membrane_channel": int(MEMBRANE_CHANNEL),

    "z_plane": int(PROVISIONAL_Z),

    "roi_xyxy": [
        int(ROI_X_MIN),
        int(ROI_X_MAX),
        int(ROI_Y_MIN),
        int(ROI_Y_MAX)
    ],

    "initialization_coordinates_xy": (
        INITIAL_CONTOUR_XY.tolist()
    ),

    "tracking_method": (
        "Background-corrected Sato bright-ridge response "
        "with open active-contour tracking."
    ),

    "background_sigma_pixels": float(
        BACKGROUND_SIGMA
    ),

    "ridge_sigmas": list(RIDGE_SIGMAS),

    "ridge_scale": float(RIDGE_SCALE),

    "active_contour": {

        "alpha": ACTIVE_ALPHA,

        "beta": ACTIVE_BETA,

        "gamma": ACTIVE_GAMMA,

        "w_line": 1.0,

        "w_edge": 0.0,

        "boundary_condition": "free",

        "maximum_iterations": ACTIVE_MAX_ITER

    },

    "time_interval_seconds": float(
        FRAME_INTERVAL_S
    ),

    "primary_window_frames": [
        0,
        PRIMARY_LAST_FRAME
    ],

    "audit_window_frames": [
        PRIMARY_LAST_FRAME + 1,
        AUDIT_LAST_FRAME
    ],

    "number_of_primary_frames": int(
        len(PRIMARY_FRAMES)
    ),

    "number_of_contour_points": int(
        N_CONTOUR_POINTS
    ),

    "coordinate_units": "pixels",

    "xy_calibration": "not independently verified",

    "geometry": "open, non-star-shaped interface",

    "observable": "H(s,t)",

    "reference_definition": (
        "Frame T=0 tracked contour."
    ),

    "normal_definition": (
        "Reference-curve unit normal."
    ),

    "photobleaching_correction": False,

    "channel_1_used_for_segmentation": False,

    "artificial_contour_closure": False,

    "endpoint_exclusion_points": int(
        ENDPOINT_EXCLUSION
    ),

    "quality_thresholds": {

        "minimum_ridge_snr_review": float(
            MIN_RIDGE_SNR_FLAG
        ),

        "large_tracking_step_review_pixels": float(
            LARGE_STEP_THRESHOLD_PX
        )

    },

    "important_limitation": (
        "Initial contour is an editable manually specified "
        "approximation based on the visual coordinate analysis. "
        "Automated tracking requires visual acceptance. "
        "H is a relative optical-interface displacement, "
        "not a direct mechanical stress or material property."
    )

}


report_path = (
    OUTPUT_DIR / "cell10_interface_extraction_report.json"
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
# 17. FINAL INTEGRITY CHECK
# ============================================================

assert contours_xy.shape == (
    57,
    N_CONTOUR_POINTS,
    2
)

assert H.shape == (
    46,
    N_CONTOUR_POINTS
)

assert np.all(
    np.isfinite(
        H_full
    )
)

assert len(primary_tracking_df) == 46

assert len(audit_tracking_df) == 11

for path in [

    tracking_overlay_path,

    qc_path,

    H_heatmap_path,

    profiles_path,

    H_csv_path,

    tracking_csv_path,

    report_path,

    OUTPUT_DIR / "cell10_H_st_interface_data.npz"

]:

    assert path.exists(), (
        f"Missing output: {path}"
    )

    print("VERIFIED:", path)


print("\n" + "=" * 72)
print("CELL 10 COMPLETED")
print("=" * 72)

print("Raw input channel: C0 only")
print("Provisional plane: Z=7")

print("Tracked frames:", N_TRACK_FRAMES)
print("Primary frames:", len(PRIMARY_FRAMES))
print("Audit frames:", len(AUDIT_FRAMES))

print("Contour representation: OPEN")
print("Artificial closure: NO")

print("H(s,t) shape:", H.shape)

print("Reference arc length:", s_reference[-1], "pixels")

print("Coordinate units: pixels")

print("\nIMPORTANT:")
print(
    "Cell 10 provides a candidate interface extraction. "
    "Inspect the tracked-contour montage and QC flags "
    "before accepting H(s,t) for Neural GLE fitting."
)

print(
    "No Neural GLE fitting has been performed in this cell."
)
