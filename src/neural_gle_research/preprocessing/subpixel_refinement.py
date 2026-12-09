# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [28]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 28 ----------------
# ============================================================
# CELL 10C
# SUB-PIXEL NORMAL-RAY REFINEMENT
# AND TEMPORAL-PENALTY SENSITIVITY ANALYSIS
#
# Input:
#   Cell 10B reference_xy
#   Cell 10B reference_normal
#   Cell 10B ridge_detection_stack
#
# C0 only.
# Z = 6, 7, 8.
#
# Three parameter configurations:
#   Baseline:  lambda_t=0.08, lambda_a=0.002
#   Moderate:  lambda_t=0.04, lambda_a=0.001
#   Relaxed:   lambda_t=0.02, lambda_a=0.001
#
# Sub-pixel localization:
#   Three-point parabolic interpolation around
#   the selected integer normal offset.
#
# Important:
#   Invalid or ambiguous local maxima receive NO
#   sub-pixel correction.
#
# No spline-generated waves.
# No artificial contour closure.
# No Arp66b segmentation.
# ============================================================


# ============================================================
# 0. IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import math

from pathlib import Path

from scipy.ndimage import map_coordinates


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT_DIR = Path(OUTPUT_DIR)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PRIMARY_LAST_FRAME = 45
AUDIT_LAST_FRAME = 56

N_FRAMES = 57
N_PRIMARY = 46

N_POINTS = 100

MAX_NORMAL_OFFSET = 15

OFFSETS = np.arange(
    -MAX_NORMAL_OFFSET,
    MAX_NORMAL_OFFSET + 1,
    1,
    dtype=np.float64
)

MAX_FINAL_MOVEMENT = 5.0

# Reserve 0.5 pixels for the maximum
# possible parabolic sub-pixel correction.
DP_MOVEMENT_LIMIT = 4.5

MAX_OFFSET_CHANGE = 3.0

LAMBDA_IMAGE_10C = 2.0

LAMBDA_SPATIAL_10C = 0.12

# Reference geometry and ridge stack
# must already exist from Cell 10B.

required_variables = [
    "reference_xy",
    "reference_normal",
    "ridge_detection_stack",
    "raw_mean_stack",
    "ROI_X_MIN",
    "ROI_X_MAX",
    "ROI_Y_MIN",
    "ROI_Y_MAX",
    "ROI_WIDTH",
    "ROI_HEIGHT",
    "contrast_limits",
    "MEMBRANE_CHANNEL",
    "N_CONTOUR_POINTS",
    "Z_AVERAGE_PLANES",
    "DATA_FILENAME",
    "FRAME_INTERVAL_S",
    "tiff_axes",
    "shape"
]

missing_variables = [
    name for name in required_variables
    if name not in globals()
]

if missing_variables:

    raise RuntimeError(
        "Run Cell 10B first. Missing variables: "
        + ", ".join(missing_variables)
    )


assert reference_xy.shape == (N_POINTS, 2)

assert reference_normal.shape == (N_POINTS, 2)

assert ridge_detection_stack.shape == (
    N_FRAMES,
    ROI_HEIGHT,
    ROI_WIDTH
)

assert raw_mean_stack.shape[0] >= N_FRAMES


# Parameter sensitivity configurations.
# We do not automatically choose a winner.

PARAMETER_CONFIGS = [

    {
        "name": "baseline",
        "lambda_temporal": 0.08,
        "lambda_anchor": 0.002
    },

    {
        "name": "moderate",
        "lambda_temporal": 0.04,
        "lambda_anchor": 0.001
    },

    {
        "name": "relaxed",
        "lambda_temporal": 0.02,
        "lambda_anchor": 0.001
    }

]


print("=" * 72)
print("CELL 10C — SUB-PIXEL INTERFACE REFINEMENT")
print("=" * 72)

print("Reference points:", N_POINTS)

print("Primary frames:", N_PRIMARY)

print("Audit frames:", N_FRAMES - N_PRIMARY)

print("Normal search interval:", OFFSETS[0], "to", OFFSETS[-1])

print("Final movement limit:", MAX_FINAL_MOVEMENT)

print("Parameter configurations:", len(PARAMETER_CONFIGS))


# ============================================================
# 2. VALIDATE ORIGINAL REFERENCE GEOMETRY
# ============================================================

if not np.all(
    np.isfinite(reference_xy)
):

    raise ValueError(
        "Reference contour contains non-finite coordinates."
    )

if not np.all(
    np.isfinite(reference_normal)
):

    raise ValueError(
        "Reference normals contain non-finite values."
    )

normal_norms = np.linalg.norm(
    reference_normal,
    axis=1
)

assert np.allclose(
    normal_norms,
    1.0,
    atol=1e-5
)

assert np.all(
    np.diff(reference_xy[:, 0]) > 0
)

assert np.all(
    reference_xy[:, 0] >= ROI_X_MIN
)

assert np.all(
    reference_xy[:, 0] <= ROI_X_MAX - 1
)

assert np.all(
    reference_xy[:, 1] >= ROI_Y_MIN
)

assert np.all(
    reference_xy[:, 1] <= ROI_Y_MAX - 1
)


# ============================================================
# 3. PARAMETERIZED DYNAMIC PROGRAMMING
# ============================================================

def run_dp_10c(

    ridge_image,

    base_curve,

    base_normal,

    previous_curve,

    lambda_temporal,

    lambda_anchor

):

    """
    DP over integer normal offsets.

    The temporal displacement constraint is 4.5 px
    to reserve a 0.5 px allowance for sub-pixel refinement.

    Endpoints remain fixed.
    """

    n_points = len(base_curve)

    n_states = len(OFFSETS)

    zero_index = int(
        np.argmin(np.abs(OFFSETS))
    )

    # --------------------------------------------------------
    # Candidate coordinates
    # --------------------------------------------------------

    candidates = (

        base_curve[:, None, :]

        +

        OFFSETS[None, :, None]

        * base_normal[:, None, :]

    )

    cx = candidates[:, :, 0]
    cy = candidates[:, :, 1]

    local_x = cx - ROI_X_MIN
    local_y = cy - ROI_Y_MIN


    # --------------------------------------------------------
    # Spatial constraints
    # --------------------------------------------------------

    valid = (

        (local_x >= 0.0)

        & (local_x <= ROI_WIDTH - 1.0)

        & (local_y >= 0.0)

        & (local_y <= ROI_HEIGHT - 1.0)

    )


    # --------------------------------------------------------
    # Sample image ridge evidence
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


    # --------------------------------------------------------
    # Local energy
    # --------------------------------------------------------

    local_cost = (

        -LAMBDA_IMAGE_10C * sampled_score

        +

        lambda_anchor
        * OFFSETS[None, :]**2

    )


    # --------------------------------------------------------
    # Temporal energy
    # --------------------------------------------------------

    displacement = np.linalg.norm(

        candidates - previous_curve[:, None, :],

        axis=2

    )

    valid &= (
        displacement
        <= DP_MOVEMENT_LIMIT + 1e-9
    )

    local_cost += (
        lambda_temporal * displacement**2
    )


    # --------------------------------------------------------
    # Fixed endpoint states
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
    # DP initialization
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


    # --------------------------------------------------------
    # Spatial transition energy
    # --------------------------------------------------------

    delta = (

        OFFSETS[None, :]

        -

        OFFSETS[:, None]

    )

    transition_cost = (
        LAMBDA_SPATIAL_10C * delta**2
    )

    transition_allowed = (
        np.abs(delta) <= MAX_OFFSET_CHANGE
    )


    # --------------------------------------------------------
    # Forward recurrence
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
            transition_cost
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
            +
            local_cost[j]
        )

        backpointer[j] = best_previous


    # --------------------------------------------------------
    # Fixed final endpoint
    # --------------------------------------------------------

    final_cost = dp[
        -1,
        zero_index
    ]

    if not np.isfinite(final_cost):

        raise RuntimeError(
            "No feasible DP path. Check the reference contour "
            "and ridge evidence."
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


    integer_offsets = OFFSETS[
        selected_states
    ].copy()

    integer_curve = (

        base_curve

        +

        integer_offsets[:, None]
        * base_normal

    )


    # --------------------------------------------------------
    # Geometry checks
    # --------------------------------------------------------

    if not np.all(
        np.diff(integer_curve[:, 0]) > 0
    ):

        raise RuntimeError(
            "DP contour is not strictly monotonic."
        )

    if not np.all(
        (
            integer_curve[:, 0] >= ROI_X_MIN
        )

        &

        (
            integer_curve[:, 0] <= ROI_X_MAX - 1
        )

        &

        (
            integer_curve[:, 1] >= ROI_Y_MIN
        )

        &

        (
            integer_curve[:, 1] <= ROI_Y_MAX - 1
        )
    ):

        raise RuntimeError(
            "DP contour is outside ROI."
        )


    return integer_offsets, integer_curve


# ============================================================
# 4. SUB-PIXEL PARABOLIC INTERPOLATION
# ============================================================

def refine_subpixel_offsets(

    ridge_image,

    base_curve,

    base_normal,

    integer_offsets

):

    """
    Local 3-point parabolic peak interpolation.

    For three responses:
        R(-1), R(0), R(+1)

    The fractional peak correction is:

        delta = 0.5 * (R(-1)-R(+1))
                / (R(-1)-2R(0)+R(+1))

    Only concave local maxima are accepted.

    If evidence is flat, ambiguous or invalid,
    the original integer offset is preserved.
    """

    refined_offsets = (
        integer_offsets.astype(np.float64).copy()
    )

    correction = np.zeros(
        len(integer_offsets),
        dtype=np.float64
    )

    interpolation_valid = np.zeros(
        len(integer_offsets),
        dtype=bool
    )

    peak_curvature = np.zeros(
        len(integer_offsets),
        dtype=np.float64
    )

    selected_index = np.rint(
        integer_offsets
    ).astype(int) + MAX_NORMAL_OFFSET


    for j in range(len(integer_offsets)):

        k = selected_index[j]

        # Need both neighbouring offset states.
        if k <= 0 or k >= len(OFFSETS) - 1:

            continue


        three_offsets = OFFSETS[
            k-1:k+2
        ]


        three_candidates = (

            base_curve[j][None, :]

            +

            three_offsets[:, None]
            * base_normal[j][None, :]

        )


        lx = (
            three_candidates[:, 0]
            - ROI_X_MIN
        )

        ly = (
            three_candidates[:, 1]
            - ROI_Y_MIN
        )


        # Do not interpolate if one neighbour is outside ROI.
        if not np.all(

            (
                (lx >= 0)
                &
                (lx <= ROI_WIDTH - 1)
            )

            &

            (
                (ly >= 0)
                &
                (ly <= ROI_HEIGHT - 1)
            )

        ):

            continue


        response = map_coordinates(

            ridge_image,

            [
                ly,
                lx
            ],

            order=1,

            mode="constant",

            cval=0.0

        )


        r_minus = float(response[0])

        r_zero = float(response[1])

        r_plus = float(response[2])


        # A real central maximum is required.
        if (
            r_zero < r_minus
            or
            r_zero < r_plus
        ):

            continue


        denominator = (
            r_minus
            - 2.0*r_zero
            + r_plus
        )


        # Only well-defined concave peaks are acceptable.
        if denominator >= -1e-8:

            continue


        delta = (
            0.5
            * (r_minus - r_plus)
            / denominator
        )


        if not np.isfinite(delta):

            continue


        if abs(delta) > 0.5:

            continue


        refined_offsets[j] += delta

        correction[j] = delta

        interpolation_valid[j] = True

        peak_curvature[j] = -denominator


    # Endpoints are deliberately fixed.
    refined_offsets[0] = 0.0
    refined_offsets[-1] = 0.0

    correction[0] = 0.0
    correction[-1] = 0.0

    interpolation_valid[0] = False
    interpolation_valid[-1] = False


    return (
        refined_offsets,
        correction,
        interpolation_valid,
        peak_curvature
    )


# ============================================================
# 5. APPLY SUB-PIXEL CORRECTION WITHOUT BREAKING CONSTRAINTS
# ============================================================

def apply_safe_subpixel_refinement(

    integer_offsets,

    fractional_correction,

    base_curve,

    base_normal,

    previous_curve

):

    """
    Applies sub-pixel corrections while enforcing:

    - ROI containment
    - Strict left-to-right geometry
    - Maximum final displacement <= 5 px
    - Fixed endpoints

    If full correction violates constraints,
    a global interpolation factor alpha is reduced.

    This does not create a temporal smoothing wave.
    """

    def construct(alpha):

        offsets = (
            integer_offsets
            +
            alpha * fractional_correction
        )

        offsets = offsets.copy()

        offsets[0] = 0.0
        offsets[-1] = 0.0

        curve = (

            base_curve

            +

            offsets[:, None]
            * base_normal

        )

        return offsets, curve


    def acceptable(alpha):

        offsets, curve = construct(alpha)

        inside = np.all(

            (
                (curve[:, 0] >= ROI_X_MIN)
                &
                (curve[:, 0] <= ROI_X_MAX - 1)
            )

            &

            (
                (curve[:, 1] >= ROI_Y_MIN)
                &
                (curve[:, 1] <= ROI_Y_MAX - 1)
            )

        )

        monotonic = np.all(
            np.diff(curve[:, 0]) > 0
        )

        if previous_curve is None:

            max_movement = 0.0

        else:

            max_movement = float(
                np.max(
                    np.linalg.norm(
                        curve - previous_curve,
                        axis=1
                    )
                )
            )

        return (

            inside

            and monotonic

            and (
                max_movement
                <= MAX_FINAL_MOVEMENT + 1e-8
            )

        )


    # Full sub-pixel correction.
    if acceptable(1.0):

        alpha = 1.0

    else:

        # Check integer solution first.
        if not acceptable(0.0):

            raise RuntimeError(
                "Integer DP solution violates final geometry "
                "or temporal constraints."
            )

        # Find maximal valid interpolation factor.
        lower = 0.0
        upper = 1.0

        for _ in range(30):

            middle = (
                lower + upper
            ) / 2.0

            if acceptable(middle):

                lower = middle

            else:

                upper = middle

        alpha = lower


    offsets, curve = construct(alpha)

    actual_correction = (
        alpha * fractional_correction
    )

    return (
        offsets,
        curve,
        actual_correction,
        float(alpha)
    )


# ============================================================
# 6. RUN THREE PARAMETER CONFIGURATIONS
# ============================================================

all_results = {}

summary_records = []

print("\nStarting parameter sensitivity analysis...")

for config in PARAMETER_CONFIGS:

    name = config["name"]

    lambda_t = config["lambda_temporal"]

    lambda_a = config["lambda_anchor"]

    print("\n" + "-" * 68)

    print("Configuration:", name)

    print("lambda_t:", lambda_t)

    print("lambda_a:", lambda_a)


    # --------------------------------------------------------
    # Allocate arrays
    # --------------------------------------------------------

    integer_offsets_all = np.zeros(
        (
            N_FRAMES,
            N_POINTS
        ),
        dtype=np.float64
    )

    subpixel_offsets_all = np.zeros_like(
        integer_offsets_all
    )

    correction_all = np.zeros_like(
        integer_offsets_all
    )

    contours_all = np.empty(
        (
            N_FRAMES,
            N_POINTS,
            2
        ),
        dtype=np.float64
    )

    ridge_scores_all = np.zeros(
        N_FRAMES,
        dtype=np.float64
    )

    interpolation_valid_all = np.zeros(
        (
            N_FRAMES,
            N_POINTS
        ),
        dtype=bool
    )

    curvature_all = np.zeros_like(
        integer_offsets_all
    )

    alpha_all = np.ones(
        N_FRAMES,
        dtype=np.float64
    )


    # --------------------------------------------------------
    # Reference frame
    # --------------------------------------------------------

    contours_all[0] = reference_xy

    subpixel_offsets_all[0] = 0.0

    integer_offsets_all[0] = 0.0


    previous_curve = reference_xy.copy()


    # --------------------------------------------------------
    # Track subsequent frames
    # --------------------------------------------------------

    for t in range(1, N_FRAMES):

        # Discrete DP solution.
        integer_offsets, integer_curve = run_dp_10c(

            ridge_detection_stack[t],

            reference_xy,

            reference_normal,

            previous_curve,

            lambda_t,

            lambda_a

        )


        # Local sub-pixel ridge interpolation.
        (
            subpixel_offsets,
            raw_correction,
            valid_interpolation,
            peak_curvature
        ) = refine_subpixel_offsets(

            ridge_detection_stack[t],

            reference_xy,

            reference_normal,

            integer_offsets

        )


        # Bound the correction without changing the
        # reference geometry or allowing tracking escape.
        (
            final_offsets,
            final_curve,
            applied_correction,
            alpha
        ) = apply_safe_subpixel_refinement(

            integer_offsets,

            raw_correction,

            reference_xy,

            reference_normal,

            previous_curve

        )


        # Geometry checks.
        movement = np.linalg.norm(
            final_curve - previous_curve,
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

        if max_step > MAX_FINAL_MOVEMENT + 1e-8:

            raise RuntimeError(
                f"{name}, frame {t}: movement bound violated."
            )


        integer_offsets_all[t] = integer_offsets

        subpixel_offsets_all[t] = final_offsets

        correction_all[t] = applied_correction

        contours_all[t] = final_curve

        ridge_scores_all[t] = float(
            np.mean(
                map_coordinates(

                    ridge_detection_stack[t],

                    [
                        final_curve[:, 1] - ROI_Y_MIN,
                        final_curve[:, 0] - ROI_X_MIN
                    ],

                    order=1,

                    mode="constant",

                    cval=0.0

                )
            )
        )

        interpolation_valid_all[t] = valid_interpolation

        curvature_all[t] = peak_curvature

        alpha_all[t] = alpha

        previous_curve = final_curve.copy()


        if (t + 1) % 10 == 0:

            print(

                f"{name} | Frame {t+1}/{N_FRAMES} | "

                f"ridge={ridge_scores_all[t]:.4f} | "

                f"RMS movement={rms_step:.3f}px | "

                f"max movement={max_step:.3f}px | "

                f"subpixel alpha={alpha:.3f}"

            )


    # --------------------------------------------------------
    # Construct normal-displacement field
    # --------------------------------------------------------

    H_continuous = subpixel_offsets_all.copy()

    H_analysis = H_continuous[
        :N_PRIMARY
    ].copy()


    # Exclude uncertain endpoints.
    H_analysis[:, :ENDPOINT_EXCLUSION] = np.nan

    H_analysis[:, -ENDPOINT_EXCLUSION:] = np.nan


    # --------------------------------------------------------
    # Arc-length coordinate
    # --------------------------------------------------------

    reference_segment_lengths = np.linalg.norm(
        np.diff(reference_xy, axis=0),
        axis=1
    )

    s_coordinate = np.concatenate([
        [0.0],
        np.cumsum(reference_segment_lengths)
    ])


    # --------------------------------------------------------
    # Inter-frame movement
    # --------------------------------------------------------

    motion = np.linalg.norm(

        np.diff(contours_all, axis=0),

        axis=2

    )

    max_motion = float(
        np.max(motion)
    )

    rms_motion = float(
        np.sqrt(np.mean(motion**2))
    )

    zero_motion_fraction = float(
        np.mean(motion < 1e-6)
    )


    # --------------------------------------------------------
    # Sub-pixel diagnostics
    # --------------------------------------------------------

    interior = slice(
        ENDPOINT_EXCLUSION,
        N_POINTS - ENDPOINT_EXCLUSION
    )

    valid_fraction = float(
        np.mean(
            interpolation_valid_all[
                1:N_PRIMARY,
                interior
            ]
        )
    )

    fractional_correction_rms = float(
        np.sqrt(
            np.mean(
                correction_all[
                    1:N_PRIMARY,
                    interior
                ]**2
            )
        )
    )

    fractional_correction_max = float(
        np.max(
            np.abs(
                correction_all[
                    1:N_PRIMARY,
                    interior
                ]
            )
        )
    )

    integer_fraction = float(
        np.mean(
            np.abs(
                subpixel_offsets_all[
                    1:N_PRIMARY,
                    interior
                ]
                -
                np.rint(
                    subpixel_offsets_all[
                        1:N_PRIMARY,
                        interior
                    ]
                )
            ) < 1e-8
        )
    )


    # --------------------------------------------------------
    # Additional quality metrics
    # --------------------------------------------------------

    boundary_offset_fraction = float(
        np.mean(
            np.abs(
                integer_offsets_all[
                    1:N_PRIMARY,
                    interior
                ]
            ) >= MAX_NORMAL_OFFSET - 1e-9
        )
    )

    max_H = float(
        np.max(
            np.abs(
                H_continuous[
                    :N_PRIMARY
                ]
            )
        )
    )

    mean_ridge = float(
        np.mean(
            ridge_scores_all[
                :N_PRIMARY
            ]
        )
    )

    min_inside = float(
        np.min(

            (

                (
                    contours_all[:, :, 0]
                    >= ROI_X_MIN
                )

                &

                (
                    contours_all[:, :, 0]
                    <= ROI_X_MAX - 1
                )

                &

                (
                    contours_all[:, :, 1]
                    >= ROI_Y_MIN
                )

                &

                (
                    contours_all[:, :, 1]
                    <= ROI_Y_MAX - 1
                )

            ).mean(axis=1)

        )
    )


    # --------------------------------------------------------
    # Save scenario results in memory
    # --------------------------------------------------------

    all_results[name] = {

        "config": config,

        "integer_offsets": integer_offsets_all,

        "offsets": subpixel_offsets_all,

        "correction": correction_all,

        "contours": contours_all,

        "H_continuous": H_continuous,

        "H": H_analysis,

        "ridge_scores": ridge_scores_all,

        "interpolation_valid": interpolation_valid_all,

        "curvature": curvature_all,

        "alpha": alpha_all,

        "arc_length": s_coordinate,

        "motion": motion,

        "max_motion": max_motion,

        "rms_motion": rms_motion,

        "zero_motion_fraction": zero_motion_fraction,

        "valid_fraction": valid_fraction,

        "integer_fraction": integer_fraction,

        "correction_rms": fractional_correction_rms,

        "correction_max": fractional_correction_max,

        "max_H": max_H,

        "mean_ridge": mean_ridge,

        "boundary_fraction": boundary_offset_fraction,

        "min_inside": min_inside

    }


    summary_records.append({

        "configuration": name,

        "lambda_temporal": lambda_t,

        "lambda_anchor": lambda_a,

        "mean_primary_ridge_response": mean_ridge,

        "maximum_abs_H_pixels": max_H,

        "maximum_interframe_movement_pixels": max_motion,

        "rms_interframe_movement_pixels": rms_motion,

        "zero_motion_fraction": zero_motion_fraction,

        "valid_subpixel_fraction": valid_fraction,

        "integer_valued_fraction": integer_fraction,

        "subpixel_correction_RMS_pixels": fractional_correction_rms,

        "maximum_subpixel_correction_pixels": fractional_correction_max,

        "boundary_state_fraction": boundary_offset_fraction,

        "minimum_inside_ROI_fraction": min_inside

    })


    print("\nConfiguration summary:", name)

    print("Mean ridge response:", mean_ridge)

    print("Maximum |H|:", max_H)

    print("Maximum inter-frame movement:", max_motion)

    print("RMS inter-frame movement:", rms_motion)

    print("Zero-motion fraction:", zero_motion_fraction)

    print("Valid sub-pixel fraction:", valid_fraction)

    print("Integer-valued fraction:", integer_fraction)

    print(
        "Sub-pixel correction RMS:",
        fractional_correction_rms
    )

    print("Final interpolation alpha mean:", np.mean(alpha_all))


# ============================================================
# 7. SUMMARY TABLE
# ============================================================

summary_df = pd.DataFrame(
    summary_records
)

print("\n" + "=" * 72)
print("CELL 10C — PARAMETER SENSITIVITY SUMMARY")
print("=" * 72)

display(
    summary_df.round(5)
)


# ============================================================
# 8. THREE-CONFIGURATION H(s,t) COMPARISON
# ============================================================

fig, axes_heatmap = plt.subplots(
    1,
    3,
    figsize=(18, 5),
    sharey=True
)

for ax, config in zip(
    axes_heatmap,
    PARAMETER_CONFIGS
):

    name = config["name"]

    result = all_results[name]

    mesh = ax.pcolormesh(

        result["arc_length"],

        np.arange(N_PRIMARY) * FRAME_INTERVAL_S / 60,

        result["H"],

        cmap="RdBu_r",

        shading="auto"

    )

    ax.set_title(
        f"{name}\n"
        f"lambda_t={config['lambda_temporal']}"
    )

    ax.set_xlabel(
        "Reference arc length s (pixels)"
    )

    fig.colorbar(
        mesh,
        ax=ax,
        label="H(s,t) in pixels"
    )

axes_heatmap[0].set_ylabel(
    "Time (minutes)"
)

fig.suptitle(
    "Cell 10C — Sub-pixel normal displacement sensitivity"
)

fig.tight_layout()

heatmap_path = (
    OUTPUT_DIR / "cell10C_H_st_sensitivity.png"
)

fig.savefig(
    heatmap_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 9. CONTOUR OVERLAYS AT SELECTED FRAMES
# ============================================================

DISPLAY_TIMES = [
    0, 14, 28, 42, 45
]

fig, overlay_axes = plt.subplots(
    3,
    5,
    figsize=(20, 11),
    squeeze=False
)

for row, config in enumerate(PARAMETER_CONFIGS):

    name = config["name"]

    result = all_results[name]

    for col, t in enumerate(DISPLAY_TIMES):

        ax = overlay_axes[row, col]

        ax.imshow(

            raw_mean_stack[t],

            cmap="gray",

            origin="upper",

            vmin=contrast_limits[
                MEMBRANE_CHANNEL
            ][0],

            vmax=contrast_limits[
                MEMBRANE_CHANNEL
            ][1]

        )

        curve = result["contours"][t]

        ax.plot(

            curve[:, 0] - ROI_X_MIN,

            curve[:, 1] - ROI_Y_MIN,

            color="cyan",

            linewidth=1.5

        )

        ax.scatter(

            curve[[0, -1], 0] - ROI_X_MIN,

            curve[[0, -1], 1] - ROI_Y_MIN,

            color="red",

            s=15

        )

        ax.set_title(
            f"{name} | T={t}",
            fontsize=8
        )

        ax.set_xticks([])
        ax.set_yticks([])

fig.suptitle(
    "Cell 10C — C0 interface tracking under three penalties"
)

fig.tight_layout()

overlay_path = (
    OUTPUT_DIR / "cell10C_tracking_sensitivity.png"
)

fig.savefig(
    overlay_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 10. SUB-PIXEL LOCALIZATION DIAGNOSTICS
# ============================================================

fig, axes_diag = plt.subplots(
    2,
    2,
    figsize=(13, 9)
)

names = [
    cfg["name"]
    for cfg in PARAMETER_CONFIGS
]

x_positions = np.arange(
    len(names)
)

axes_diag[0, 0].bar(
    x_positions,
    summary_df["valid_subpixel_fraction"]
)

axes_diag[0, 0].set_title(
    "Fraction of points with valid parabolic interpolation"
)

axes_diag[0, 0].set_xticks(
    x_positions
)

axes_diag[0, 0].set_xticklabels(
    names
)

axes_diag[0, 0].set_ylim(
    0,
    1
)


axes_diag[0, 1].bar(
    x_positions,
    summary_df["integer_valued_fraction"]
)

axes_diag[0, 1].set_title(
    "Fraction of integer-valued refined offsets"
)

axes_diag[0, 1].set_xticks(
    x_positions
)

axes_diag[0, 1].set_xticklabels(
    names
)

axes_diag[0, 1].set_ylim(
    0,
    1
)


axes_diag[1, 0].bar(
    x_positions,
    summary_df["zero_motion_fraction"]
)

axes_diag[1, 0].set_title(
    "Fraction of zero-motion point transitions"
)

axes_diag[1, 0].set_xticks(
    x_positions
)

axes_diag[1, 0].set_xticklabels(
    names
)

axes_diag[1, 0].set_ylim(
    0,
    1
)


axes_diag[1, 1].bar(
    x_positions,
    summary_df["subpixel_correction_RMS_pixels"]
)

axes_diag[1, 1].set_title(
    "RMS sub-pixel correction (pixels)"
)

axes_diag[1, 1].set_xticks(
    x_positions
)

axes_diag[1, 1].set_xticklabels(
    names
)


fig.tight_layout()

diagnostics_path = (
    OUTPUT_DIR / "cell10C_subpixel_diagnostics.png"
)

fig.savefig(
    diagnostics_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 11. TRACKING MOVEMENT COMPARISON
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 5)
)

for config in PARAMETER_CONFIGS:

    name = config["name"]

    result = all_results[name]

    movement_rms = np.sqrt(
        np.mean(
            result["motion"]**2,
            axis=1
        )
    )

    time_axis = (
        np.arange(1, N_FRAMES)
        * FRAME_INTERVAL_S / 60
    )

    ax.plot(
        time_axis,
        movement_rms,
        label=name
    )

ax.axhline(
    MAX_FINAL_MOVEMENT,
    linestyle="--",
    color="red",
    label="Maximum allowed displacement"
)

ax.set_xlabel("Time (minutes)")
ax.set_ylabel("RMS inter-frame displacement (pixels)")

ax.set_title(
    "Cell 10C — Temporal tracking response"
)

ax.legend()

fig.tight_layout()

movement_path = (
    OUTPUT_DIR / "cell10C_temporal_movement.png"
)

fig.savefig(
    movement_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 12. SAVE NUMERICAL ARRAYS
# ============================================================

configuration_names = [
    cfg["name"]
    for cfg in PARAMETER_CONFIGS
]

H_stack = np.stack([
    all_results[name]["H"]
    for name in configuration_names
])

H_continuous_stack = np.stack([
    all_results[name]["H_continuous"]
    for name in configuration_names
])

contour_stack = np.stack([
    all_results[name]["contours"]
    for name in configuration_names
])

integer_offset_stack = np.stack([
    all_results[name]["integer_offsets"]
    for name in configuration_names
])

subpixel_offset_stack = np.stack([
    all_results[name]["offsets"]
    for name in configuration_names
])

correction_stack = np.stack([
    all_results[name]["correction"]
    for name in configuration_names
])

interpolation_valid_stack = np.stack([
    all_results[name]["interpolation_valid"]
    for name in configuration_names
])


npz_path = (
    OUTPUT_DIR / "cell10C_subpixel_interface_data.npz"
)

np.savez_compressed(

    npz_path,

    configuration_names=np.asarray(
        configuration_names
    ),

    H=H_stack,

    H_continuous=H_continuous_stack,

    contours=contour_stack,

    integer_offsets=integer_offset_stack,

    subpixel_offsets=subpixel_offset_stack,

    subpixel_corrections=correction_stack,

    interpolation_valid=interpolation_valid_stack,

    reference_contour=reference_xy,

    reference_normal=reference_normal,

    arc_length=all_results[
        "baseline"
    ]["arc_length"],

    time_minutes=np.arange(N_PRIMARY)
        * FRAME_INTERVAL_S / 60

)


# ============================================================
# 13. SAVE CSV SUMMARY
# ============================================================

summary_csv = (
    OUTPUT_DIR / "cell10C_parameter_sensitivity.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False
)


# Pointwise result CSV for every parameter configuration.
point_records = []

for config in PARAMETER_CONFIGS:

    name = config["name"]

    result = all_results[name]

    for t in range(N_PRIMARY):

        for j in range(N_POINTS):

            h_value = result["H"][t, j]

            point_records.append({

                "configuration": name,

                "lambda_temporal": float(
                    config["lambda_temporal"]
                ),

                "lambda_anchor": float(
                    config["lambda_anchor"]
                ),

                "frame": int(t),

                "time_seconds": float(
                    t * FRAME_INTERVAL_S
                ),

                "arc_point": int(j),

                "arc_length_px": float(
                    result["arc_length"][j]
                ),

                "x_px": float(
                    result["contours"][t, j, 0]
                ),

                "y_px": float(
                    result["contours"][t, j, 1]
                ),

                "normal_displacement_px": (

                    float(h_value)

                    if np.isfinite(h_value)

                    else None

                ),

                "subpixel_interpolation_valid": bool(
                    result["interpolation_valid"][t, j]
                )

            })


point_df = pd.DataFrame(
    point_records
)

point_csv = (
    OUTPUT_DIR / "cell10C_H_st_pointwise.csv"
)

point_df.to_csv(
    point_csv,
    index=False
)


# ============================================================
# 14. STRICT JSON REPORT
# ============================================================

report = {

    "experiment": (
        "Cell 10C — Sub-pixel normal-ray refinement"
    ),

    "dataset": str(DATA_FILENAME),

    "input_channel": 0,

    "z_planes": [6, 7, 8],

    "primary_frames": [0, 45],

    "audit_frames": [46, 56],

    "geometry": "open interface",

    "subpixel_method": (
        "Three-point parabolic interpolation "
        "of local C0 ridge response."
    ),

    "spatial_spline_smoothing": False,

    "artificial_temporal_wave_generation": False,

    "reference_curve": (
        "Cell 10B DP-refined T=0 reference."
    ),

    "maximum_normal_offset_px": 15.0,

    "dp_interframe_displacement_limit_px": 4.5,

    "final_interframe_displacement_limit_px": 5.0,

    "parameter_sensitivity_results": (
        summary_df.to_dict(
            orient="records"
        )
    ),

    "xy_calibration": (
        "not independently verified; pixels only"
    ),

    "photobleaching_correction": False,

    "c1_segmentation": False,

    "interpretation": (
        "Sub-pixel interpolation is conditional on a valid "
        "concave local ridge maximum. Missing or ambiguous "
        "sub-pixel estimates retain their integer DP location. "
        "Fractional pixel estimates do not establish physical "
        "sub-pixel accuracy or prove genuine membrane dynamics."
    )

}


# Recursively sanitize all possible non-finite values.
report = make_json_serializable(
    report
)

json_path = (
    OUTPUT_DIR / "cell10C_refinement_report.json"
)

with open(
    json_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4,
        allow_nan=False
    )


# Reopen and verify JSON.
with open(
    json_path,
    "r",
    encoding="utf-8"
) as f:

    verified_report = json.load(f)


assert len(
    verified_report["parameter_sensitivity_results"]
) == 3


# ============================================================
# 15. FINAL INTEGRITY CHECKS
# ============================================================

assert H_stack.shape == (
    3, 46, 100
)

assert contour_stack.shape == (
    3, 57, 100, 2
)

assert interpolation_valid_stack.shape == (
    3, 57, 100
)

assert np.all(
    np.isfinite(contour_stack)
)

assert np.all(
    np.isfinite(H_continuous_stack)
)

for scenario_index in range(3):

    scenario_contours = contour_stack[
        scenario_index
    ]

    scenario_offsets = subpixel_offset_stack[
        scenario_index
    ]

    scenario_motion = np.linalg.norm(
        np.diff(
            scenario_contours,
            axis=0
        ),
        axis=2
    )

    assert np.max(
        np.abs(scenario_offsets)
    ) <= 15.0 + 1e-8

    assert np.max(
        scenario_motion
    ) <= 5.0 + 1e-8

    assert np.all(
        np.diff(
            scenario_contours[:, :, 0],
            axis=1
        ) > 0
    )

    assert np.all(
        scenario_contours[:, :, 0] >= ROI_X_MIN
    )

    assert np.all(
        scenario_contours[:, :, 0] <= ROI_X_MAX - 1
    )

    assert np.all(
        scenario_contours[:, :, 1] >= ROI_Y_MIN
    )

    assert np.all(
        scenario_contours[:, :, 1] <= ROI_Y_MAX - 1
    )


# Verify endpoint exclusion.
for index in range(3):

    assert np.isnan(
        H_stack[
            index,
            :,
            :ENDPOINT_EXCLUSION
        ]
    ).all()

    assert np.isnan(
        H_stack[
            index,
            :,
            -ENDPOINT_EXCLUSION:
        ]
    ).all()


# ============================================================
# 16. FINAL OUTPUT VERIFICATION
# ============================================================

output_files = [

    seed_overlay_path,

    heatmap_path,

    overlay_path,

    diagnostics_path,

    movement_path,

    npz_path,

    summary_csv,

    point_csv,

    json_path

]

for path in output_files:

    assert path.exists()

    assert path.stat().st_size > 0

    print("VERIFIED:", path)


print("\n" + "=" * 72)
print("CELL 10C COMPLETED")
print("=" * 72)

print("Three parameter configurations completed.")

print("C0-only ridge evidence: YES")

print("Sub-pixel parabolic interpolation: YES")

print("Invalid peak interpolation: REJECTED")

print("Artificial spline waves: NO")

print("Maximum |normal offset|:", 15.0, "pixels")

print("Maximum final frame displacement:", 5.0, "pixels")

print("Contour closure: NO")

print("ROI escape: NO")

print("JSON serialization: PASSED")

print("JSON reopening: PASSED")

print("Neural GLE training: NOT YET PERFORMED")

print(
    "\nNo parameter configuration has been "
    "automatically declared scientifically optimal."
)
