# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [21]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 21 ----------------
# ============================================================
# CELL 8 — FULL TEMPORAL ICB LOCALIZATION AND ROI AUDIT
#
# Dataset: Neural stem-cell membrane microscopy
# Axes: TZCYX
#
# C0 = PLCd-PH-mCherry
# C1 = Arp66b-GFP
#
# Candidate Z planes: 5, 7, 9
# Full recording: 114 frames
#
# This cell does NOT perform automatic segmentation.
# The purpose is to validate an ICB candidate ROI.
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tifffile
import json

from pathlib import Path
from scipy.ndimage import gaussian_filter
from matplotlib.patches import Rectangle


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = Path(DATA_PATH)
OUTPUT_DIR = Path(OUTPUT_DIR)

MEMBRANE_CHANNEL = 0
ARP66B_CHANNEL = 1

Z_CANDIDATES = [5, 7, 9]

T_CONTACT = [
    0, 14, 28, 42, 56,
    70, 85, 99, 113
]

FRAME_INTERVAL_S = 20.0

# Broad candidate search window, based on the supplied
# dual-channel montage. This is NOT yet the accepted ROI.
#
# Coordinates:
# xmin, xmax, ymin, ymax
#
# Change after visually inspecting the output.

ROI_CANDIDATE = (
    95, 250,
    145, 300
)

assert DATA_PATH.exists()

assert tiff_axes == "TZCYX"

assert shape == (
    114, 15, 2, 317, 317
)

assert all(
    0 <= z < Z for z in Z_CANDIDATES
)

assert all(
    0 <= t < T for t in T_CONTACT
)

x_min, x_max, y_min, y_max = ROI_CANDIDATE

assert (
    0 <= x_min < x_max <= X
    and
    0 <= y_min < y_max <= Y
)

print("=" * 72)
print("CELL 8 — FULL TEMPORAL ICB LOCALIZATION")
print("=" * 72)

print("Z candidates:", Z_CANDIDATES)
print("Time points:", T)
print("Frame interval:", FRAME_INTERVAL_S)

print("Candidate ROI:", ROI_CANDIDATE)


# ============================================================
# 2. COMMON DISPLAY NORMALIZATION
# ============================================================

# Use the fixed Cell 6 channel limits.
# No independent frame-wise contrast stretching.

def display_normalize(image, channel):

    low, high = contrast_limits[channel]

    if high <= low:
        raise ValueError(
            f"Invalid display range for channel {channel}"
        )

    result = (
        image.astype(np.float32) - low
    ) / (high - low)

    return np.clip(result, 0.0, 1.0)


def make_overlay(membrane, arp):

    red = display_normalize(
        membrane,
        MEMBRANE_CHANNEL
    )

    green = display_normalize(
        arp,
        ARP66B_CHANNEL
    )

    rgb = np.zeros(
        (Y, X, 3),
        dtype=np.float32
    )

    rgb[:, :, 0] = red
    rgb[:, :, 1] = green

    return rgb


# ============================================================
# 3. TIFF READING
# ============================================================

def read_plane_from_tiff(tif, t, z, c):

    idx = (t * Z + z) * C + c

    image = tif.pages[idx].asarray()

    if image.shape != (Y, X):
        raise ValueError(
            f"Unexpected image shape at T={t}, Z={z}, C={c}"
        )

    return image.astype(
        np.float32,
        copy=False
    )


# ============================================================
# 4. FULL-TIMEPOINT QUANTITATIVE AUDIT
# ============================================================

# Store compact metrics, not entire 3D image stacks.

audit_records = []

# Keep only selected montage images.
contact_overlays = {}

print("\nReading all 114 timepoints on candidate Z planes...")


with tifffile.TiffFile(DATA_PATH) as tif:

    assert tif.series[0].axes == "TZCYX"

    for z in Z_CANDIDATES:

        print(f"\nProcessing Z={z}")

        for t in range(T):

            membrane = read_plane_from_tiff(
                tif,
                t,
                z,
                MEMBRANE_CHANNEL
            )

            arp = read_plane_from_tiff(
                tif,
                t,
                z,
                ARP66B_CHANNEL
            )

            # ------------------------------------------------
            # Candidate ROI crops
            # ------------------------------------------------

            membrane_roi = membrane[
                y_min:y_max,
                x_min:x_max
            ]

            arp_roi = arp[
                y_min:y_max,
                x_min:x_max
            ]

            # ------------------------------------------------
            # Membrane-channel intensity metrics
            # ------------------------------------------------

            c0_median = float(
                np.median(membrane_roi)
            )

            c0_p95 = float(
                np.percentile(membrane_roi, 95)
            )

            c0_p99 = float(
                np.percentile(membrane_roi, 99)
            )

            c0_contrast = c0_p95 - c0_median

            # ------------------------------------------------
            # Arp66b intensity metrics
            # ------------------------------------------------

            c1_median = float(
                np.median(arp_roi)
            )

            c1_p95 = float(
                np.percentile(arp_roi, 95)
            )

            c1_contrast = c1_p95 - c1_median

            # ------------------------------------------------
            # Membrane edge-energy metric
            # ------------------------------------------------

            membrane_smooth = gaussian_filter(
                membrane_roi,
                sigma=1.0
            )

            gy, gx = np.gradient(
                membrane_smooth
            )

            gradient_energy = float(
                np.mean(gx**2 + gy**2)
            )

            # ------------------------------------------------
            # Arp66b edge-energy metric
            # ------------------------------------------------

            arp_smooth = gaussian_filter(
                arp_roi,
                sigma=1.0
            )

            ay, ax = np.gradient(
                arp_smooth
            )

            arp_gradient_energy = float(
                np.mean(ax**2 + ay**2)
            )

            # ------------------------------------------------
            # Saturation diagnostics
            # ------------------------------------------------

            saturation_fraction = float(
                np.mean(
                    membrane_roi >= np.iinfo(np.uint16).max
                )
            )

            # ------------------------------------------------
            # Store quantitative record
            # ------------------------------------------------

            audit_records.append({

                "time_index": int(t),

                "time_seconds": float(
                    t * FRAME_INTERVAL_S
                ),

                "time_minutes": float(
                    t * FRAME_INTERVAL_S / 60
                ),

                "z_index": int(z),

                "z_position_um": float(
                    z * Z_SPACING_UM
                ),

                "membrane_median": c0_median,

                "membrane_p95": c0_p95,

                "membrane_p99": c0_p99,

                "membrane_contrast": float(
                    c0_contrast
                ),

                "membrane_gradient_energy": gradient_energy,

                "arp66b_median": c1_median,

                "arp66b_p95": c1_p95,

                "arp66b_contrast": float(
                    c1_contrast
                ),

                "arp66b_gradient_energy": arp_gradient_energy,

                "membrane_saturation_fraction": saturation_fraction

            })

            # ------------------------------------------------
            # Store selected overlays for visualization
            # ------------------------------------------------

            if t in T_CONTACT:

                contact_overlays[
                    (z, t)
                ] = make_overlay(
                    membrane,
                    arp
                )

            del membrane
            del arp

        print(f"Completed Z={z}: {T} frames")


# ============================================================
# 5. CONVERT METRICS TO DATAFRAME
# ============================================================

audit_df = pd.DataFrame(
    audit_records
)

assert len(audit_df) == (
    len(Z_CANDIDATES) * T
)

assert audit_df[
    "membrane_gradient_energy"
].notna().all()

assert audit_df[
    "membrane_contrast"
].notna().all()

print("\nFull temporal audit completed.")

display(
    audit_df.groupby("z_index").agg({
        "membrane_median": ["mean", "std"],
        "membrane_contrast": ["mean", "std"],
        "membrane_gradient_energy": ["mean", "std"],
        "arp66b_contrast": ["mean", "std"]
    }).round(4)
)


# ============================================================
# 6. TEMPORAL MEMBRANE SIGNAL AUDIT
# ============================================================

fig, axes_temporal = plt.subplots(
    2, 2,
    figsize=(13, 8)
)

for z in Z_CANDIDATES:

    sub = audit_df[
        audit_df["z_index"] == z
    ]

    axes_temporal[0, 0].plot(
        sub["time_minutes"],
        sub["membrane_median"],
        label=f"Z={z}"
    )

    axes_temporal[0, 1].plot(
        sub["time_minutes"],
        sub["membrane_contrast"],
        label=f"Z={z}"
    )

    axes_temporal[1, 0].plot(
        sub["time_minutes"],
        sub["membrane_gradient_energy"],
        label=f"Z={z}"
    )

    axes_temporal[1, 1].plot(
        sub["time_minutes"],
        sub["arp66b_contrast"],
        label=f"Z={z}"
    )


axes_temporal[0, 0].set_title(
    "Membrane ROI median intensity"
)

axes_temporal[0, 1].set_title(
    "Membrane ROI contrast"
)

axes_temporal[1, 0].set_title(
    "Membrane ROI gradient energy"
)

axes_temporal[1, 1].set_title(
    "Arp66b ROI contrast"
)

for ax in axes_temporal.ravel():

    ax.set_xlabel("Time (minutes)")
    ax.legend()

fig.suptitle(
    "Full-time ICB candidate ROI quality audit"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "cell8_temporal_roi_quality.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 7. TIME × Z-PLANE HEATMAPS
# ============================================================

def create_metric_heatmap(
    dataframe,
    metric,
    title,
    output_name
):

    matrix = dataframe.pivot(
        index="z_index",
        columns="time_index",
        values=metric
    )

    fig, ax = plt.subplots(
        figsize=(14, 4.5)
    )

    image = ax.imshow(
        matrix.values,
        aspect="auto",
        origin="lower",
        interpolation="nearest"
    )

    ax.set_yticks(
        np.arange(len(matrix.index))
    )

    ax.set_yticklabels(
        matrix.index
    )

    ax.set_xticks(
        np.linspace(
            0,
            len(matrix.columns)-1,
            10
        ).astype(int)
    )

    ax.set_xticklabels(
        matrix.columns[
            np.linspace(
                0,
                len(matrix.columns)-1,
                10
            ).astype(int)
        ]
    )

    ax.set_xlabel("Time index")
    ax.set_ylabel("Z-plane")
    ax.set_title(title)

    fig.colorbar(
        image,
        ax=ax,
        label=metric
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / output_name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close(fig)


create_metric_heatmap(
    audit_df,
    "membrane_gradient_energy",
    "Membrane edge visibility: time versus Z",
    "cell8_membrane_gradient_heatmap.png"
)

create_metric_heatmap(
    audit_df,
    "membrane_contrast",
    "Membrane contrast: time versus Z",
    "cell8_membrane_contrast_heatmap.png"
)


# ============================================================
# 8. FULL-TIME DUAL-CHANNEL CONTACT SHEET
# ============================================================

fig, contact_axes = plt.subplots(
    len(Z_CANDIDATES),
    len(T_CONTACT),
    figsize=(22, 8),
    squeeze=False
)

for zi, z in enumerate(Z_CANDIDATES):

    for ti, t in enumerate(T_CONTACT):

        rgb = contact_overlays[
            (z, t)
        ]

        ax = contact_axes[zi, ti]

        ax.imshow(
            rgb,
            origin="upper",
            interpolation="nearest"
        )

        # Candidate ROI boundary:
        # This box is for inspection, not a segmentation mask.

        rect = Rectangle(
            (x_min, y_min),
            x_max-x_min,
            y_max-y_min,
            fill=False,
            edgecolor="cyan",
            linewidth=1.2
        )

        ax.add_patch(rect)

        ax.set_title(
            f"T={t}\nZ={z}",
            fontsize=8
        )

        ax.set_xticks(
            [0, 100, 200, 300]
        )

        ax.set_yticks(
            [0, 100, 200, 300]
        )

        if ti == 0:

            ax.set_ylabel(
                f"Z={z}\n"
                "Y (pixels)"
            )

fig.suptitle(
    "ICB candidate ROI — membrane red / Arp66b green\n"
    "Cyan rectangle = provisional search window"
)

fig.tight_layout()

contact_path = (
    OUTPUT_DIR / "cell8_temporal_icb_roi_contact_sheet.png"
)

fig.savefig(
    contact_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 9. ROI-ONLY DUAL-CHANNEL CROPS
# ============================================================

roi_crop_width = x_max - x_min
roi_crop_height = y_max - y_min

fig, crop_axes = plt.subplots(
    len(Z_CANDIDATES),
    len(T_CONTACT),
    figsize=(22, 8),
    squeeze=False
)

for zi, z in enumerate(Z_CANDIDATES):

    for ti, t in enumerate(T_CONTACT):

        full_rgb = contact_overlays[
            (z, t)
        ]

        crop = full_rgb[
            y_min:y_max,
            x_min:x_max
        ]

        ax = crop_axes[zi, ti]

        ax.imshow(
            crop,
            origin="upper"
        )

        ax.set_title(
            f"T={t}, Z={z}",
            fontsize=8
        )

        ax.set_xticks([])
        ax.set_yticks([])

        if ti == 0:

            ax.set_ylabel(
                f"Z={z}"
            )

fig.suptitle(
    "Magnified ICB candidate region — dual-channel overlay"
)

fig.tight_layout()

crop_path = (
    OUTPUT_DIR / "cell8_magnified_icb_candidate_roi.png"
)

fig.savefig(
    crop_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 10. EARLY / LATE SIGNAL RETENTION AUDIT
# ============================================================

# This is NOT an estimate of photobleaching alone.
# It is a raw ROI intensity comparison which may also reflect
# biology, motion, focus changes and membrane remodeling.

retention_records = []

for z in Z_CANDIDATES:

    sub = audit_df[
        audit_df["z_index"] == z
    ].sort_values("time_index")

    early = sub[
        sub["time_index"] < 12
    ]

    middle = sub[
        (sub["time_index"] >= 40)
        & (sub["time_index"] <= 65)
    ]

    late = sub[
        sub["time_index"] >= 102
    ]

    early_signal = float(
        early["membrane_contrast"].median()
    )

    middle_signal = float(
        middle["membrane_contrast"].median()
    )

    late_signal = float(
        late["membrane_contrast"].median()
    )

    retention_records.append({

        "z_index": z,

        "early_membrane_contrast": early_signal,

        "middle_membrane_contrast": middle_signal,

        "late_membrane_contrast": late_signal,

        "late_to_early_ratio": (
            late_signal / early_signal
            if early_signal > 0 else None
        )

    })


retention_df = pd.DataFrame(
    retention_records
)

print("\nEARLY / LATE SIGNAL RETENTION")
print("-" * 55)

display(retention_df.round(5))


# ============================================================
# 11. SAVE FULL AUDIT
# ============================================================

audit_csv = (
    OUTPUT_DIR / "cell8_full_temporal_roi_audit.csv"
)

audit_df.to_csv(
    audit_csv,
    index=False
)

retention_csv = (
    OUTPUT_DIR / "cell8_signal_retention.csv"
)

retention_df.to_csv(
    retention_csv,
    index=False
)

roi_report = {

    "dataset": DATA_FILENAME,

    "candidate_roi_xyxy": [
        int(x_min),
        int(x_max),
        int(y_min),
        int(y_max)
    ],

    "z_candidates": [
        int(z) for z in Z_CANDIDATES
    ],

    "time_points": int(T),

    "frame_interval_seconds": float(
        FRAME_INTERVAL_S
    ),

    "channel_mapping": {
        "0": "PLCδ-PH-mCherry",
        "1": "Arp66b-GFP"
    },

    "number_of_metric_rows": int(
        len(audit_df)
    ),

    "signal_retention": retention_df.to_dict(
        orient="records"
    ),

    "final_z_selection": None,

    "final_roi_selection": None,

    "interpretation": (
        "This is a candidate ROI quality audit only. "
        "No automatic medial plane or biological ROI "
        "selection has been made."
    )

}

with open(
    OUTPUT_DIR / "cell8_icb_roi_audit.json",
    "w"
) as f:

    json.dump(
        roi_report,
        f,
        indent=4,
        allow_nan=False
    )


# Verify saved outputs
for path in [
    audit_csv,
    retention_csv,
    contact_path,
    crop_path,
    OUTPUT_DIR / "cell8_temporal_roi_quality.png",
    OUTPUT_DIR / "cell8_membrane_gradient_heatmap.png",
    OUTPUT_DIR / "cell8_membrane_contrast_heatmap.png",
    OUTPUT_DIR / "cell8_icb_roi_audit.json"
]:

    assert path.exists()

    print("VERIFIED:", path)


print("\n" + "=" * 72)
print("CELL 8 COMPLETED")
print("=" * 72)

print("Audited frames:", T)
print("Audited Z planes:", Z_CANDIDATES)
print("Audited image planes:", len(audit_df))

print("\nNo segmentation mask has been generated.")
print("No membrane contour has been artificially closed.")
print("No photobleaching correction has been applied.")

print("\nFinal ICB ROI selection remains pending.")
