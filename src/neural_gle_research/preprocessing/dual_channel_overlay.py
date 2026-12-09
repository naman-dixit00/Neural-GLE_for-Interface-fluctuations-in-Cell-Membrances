# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [20]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 20 ----------------
# ============================================================
# CELL 7 — DUAL-CHANNEL OVERLAY AND ICB LOCALIZATION
#
# C0: PLCδ-PH-mCherry (membrane)
# C1: Arp66b-GFP
#
# Objective:
# 1. Visualize membrane and Arp66b simultaneously.
# 2. Inspect their spatial relationship near the ICB.
# 3. Compare the same structures across time and Z.
# 4. Prepare for manual ICB ROI selection.
#
# IMPORTANT:
# Maximum-intensity projections are visualization only.
# Quantitative contour extraction will use the actual planes.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import tifffile
import json

from pathlib import Path


# ============================================================
# 1. CONFIGURATION AND INPUT VERIFICATION
# ============================================================

DATA_PATH = Path(DATA_PATH)
OUTPUT_DIR = Path(OUTPUT_DIR)

MEMBRANE_CHANNEL = 0
ARP66B_CHANNEL = 1

TIME_INDICES = [0, 28, 56, 85, 113]

assert DATA_PATH.exists()

assert tiff_axes == "TZCYX"

assert shape == (114, 15, 2, 317, 317)

assert len(TIME_INDICES) == 5

print("=" * 72)
print("CELL 7 — DUAL-CHANNEL ICB LOCALIZATION")
print("=" * 72)

print("Membrane channel:", MEMBRANE_CHANNEL)
print("Arp66b channel:", ARP66B_CHANNEL)

print("Selected timepoints:", TIME_INDICES)


# ============================================================
# 2. FIXED DISPLAY NORMALIZATION
# ============================================================

# Use exactly the same channel-wise limits used in Cell 6.
# Do not normalize each image independently.
#
# This is display normalization only.
# The original uint16 measurements are preserved.

def normalize_for_display(image, channel):

    vmin, vmax = contrast_limits[channel]

    if vmax <= vmin:
        raise ValueError(
            f"Invalid contrast limits for channel {channel}"
        )

    normalized = (
        image.astype(np.float32) - vmin
    ) / (vmax - vmin)

    normalized = np.clip(
        normalized,
        0.0,
        1.0
    )

    return normalized


# ============================================================
# 3. READ SELECTED TWO-CHANNEL Z-STACKS
# ============================================================

# Only five selected timepoints are loaded.
# Full dataset remains on disk.

sampled_volume = np.empty(
    (
        len(TIME_INDICES),
        Z,
        C,
        Y,
        X
    ),
    dtype=np.uint16
)


def page_index(t, z, c):

    return (t * Z + z) * C + c


with tifffile.TiffFile(DATA_PATH) as tif:

    series = tif.series[0]

    assert series.axes == "TZCYX"

    assert tuple(series.shape) == (
        T, Z, C, Y, X
    )

    for ti, t in enumerate(TIME_INDICES):

        for z in range(Z):

            for c in range(C):

                idx = page_index(t, z, c)

                image = tif.pages[idx].asarray()

                assert image.shape == (Y, X)

                sampled_volume[
                    ti, z, c
                ] = image


print("\nSelected volume shape:")
print(sampled_volume.shape)

print("Expected:")
print((5, 15, 2, 317, 317))

assert sampled_volume.shape == (
    5, 15, 2, 317, 317
)


# ============================================================
# 4. GENERATE RGB OVERLAY
# ============================================================

def make_dual_channel_overlay(
    membrane_image,
    arp_image
):

    membrane = normalize_for_display(
        membrane_image,
        MEMBRANE_CHANNEL
    )

    arp = normalize_for_display(
        arp_image,
        ARP66B_CHANNEL
    )

    rgb = np.zeros(
        (
            Y,
            X,
            3
        ),
        dtype=np.uint8
    )

    # Red: membrane signal
    rgb[:, :, 0] = np.round(
        membrane * 255
    ).astype(np.uint8)

    # Green: Arp66b signal
    rgb[:, :, 1] = np.round(
        arp * 255
    ).astype(np.uint8)

    # Small blue background contribution.
    # This is for visual readability only.
    rgb[:, :, 2] = np.round(
        0.04 * membrane * 255
    ).astype(np.uint8)

    return rgb


# ============================================================
# 5. FIVE-TIMEPOINT / FIFTEEN-PLANE OVERLAY MONTAGE
# ============================================================

fig, overlay_axes = plt.subplots(
    len(TIME_INDICES),
    Z,
    figsize=(23, 9),
    squeeze=False
)

for ti, t in enumerate(TIME_INDICES):

    for z in range(Z):

        membrane_image = sampled_volume[
            ti, z, MEMBRANE_CHANNEL
        ]

        arp_image = sampled_volume[
            ti, z, ARP66B_CHANNEL
        ]

        overlay = make_dual_channel_overlay(
            membrane_image,
            arp_image
        )

        ax = overlay_axes[ti, z]

        ax.imshow(
            overlay,
            interpolation="nearest"
        )

        if ti == 0:

            ax.set_title(
                f"Z={z}",
                fontsize=8
            )

        if z == 0:

            ax.set_ylabel(
                f"T={t}\n"
                f"({t*FRAME_INTERVAL_S/60:.1f} min)",
                fontsize=9
            )

        ax.set_xticks([])
        ax.set_yticks([])

fig.suptitle(
    "Dual-channel overlay: membrane (red) and Arp66b (green)",
    fontsize=14
)

fig.tight_layout()

overlay_montage_path = (
    OUTPUT_DIR / "cell7_dual_channel_overlay_montage.png"
)

fig.savefig(
    overlay_montage_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 6. CREATE Z-PROJECTIONS FOR ANATOMICAL LOCALIZATION
# ============================================================

# These projections are strictly for visual localization.
# They must NOT be used for quantitative H extraction.

projection_data = {}

for ti, t in enumerate(TIME_INDICES):

    membrane_stack = sampled_volume[
        ti, :, MEMBRANE_CHANNEL
    ]

    arp_stack = sampled_volume[
        ti, :, ARP66B_CHANNEL
    ]

    membrane_mip = np.max(
        membrane_stack,
        axis=0
    )

    arp_mip = np.max(
        arp_stack,
        axis=0
    )

    projection_data[t] = {
        "membrane": membrane_mip,
        "arp66b": arp_mip
    }


fig, projection_axes = plt.subplots(
    1,
    len(TIME_INDICES),
    figsize=(19, 4.5),
    squeeze=False
)

for ti, t in enumerate(TIME_INDICES):

    membrane_mip = projection_data[t]["membrane"]
    arp_mip = projection_data[t]["arp66b"]

    rgb_projection = make_dual_channel_overlay(
        membrane_mip,
        arp_mip
    )

    ax = projection_axes[0, ti]

    ax.imshow(
        rgb_projection,
        origin="upper"
    )

    ax.set_title(
        f"T={t}\n{t*FRAME_INTERVAL_S/60:.1f} min"
    )

    ax.set_xlabel("X (pixels)")

    if ti == 0:

        ax.set_ylabel("Y (pixels)")

    ax.set_xticks(
        [0, 100, 200, 300]
    )

    ax.set_yticks(
        [0, 100, 200, 300]
    )

fig.suptitle(
    "3D maximum-intensity projections — visual localization only",
    fontsize=14
)

fig.tight_layout()

mip_path = (
    OUTPUT_DIR / "cell7_dual_channel_3d_projection.png"
)

fig.savefig(
    mip_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 7. DISPLAY ACTUAL MEMBRANE-CHANNEL PLANES
# ============================================================

# The next segmentation step must use C0, not C1.
# Show selected planes without projection.

CANDIDATE_Z_PLANES = [
    0, 3, 6, 9, 12, 14
]

fig, axes_membrane = plt.subplots(
    len(TIME_INDICES),
    len(CANDIDATE_Z_PLANES),
    figsize=(16, 12),
    squeeze=False
)

for ti, t in enumerate(TIME_INDICES):

    for zi, z in enumerate(CANDIDATE_Z_PLANES):

        image = sampled_volume[
            ti, z, MEMBRANE_CHANNEL
        ]

        ax = axes_membrane[ti, zi]

        ax.imshow(
            image,
            cmap="gray",
            vmin=contrast_limits[
                MEMBRANE_CHANNEL
            ][0],
            vmax=contrast_limits[
                MEMBRANE_CHANNEL
            ][1]
        )

        ax.set_title(
            f"Z={z}",
            fontsize=9
        )

        ax.set_xticks(
            [0, 100, 200, 300]
        )

        ax.set_yticks(
            [0, 100, 200, 300]
        )

        if zi == 0:

            ax.set_ylabel(
                f"T={t}\n({t*FRAME_INTERVAL_S/60:.1f} min)"
            )

fig.suptitle(
    "PLCδ-PH-mCherry — candidate planes for interface analysis",
    fontsize=14
)

fig.tight_layout()

membrane_candidates_path = (
    OUTPUT_DIR / "cell7_membrane_candidate_planes.png"
)

fig.savefig(
    membrane_candidates_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 8. TEMPORAL SAMPLING LIMITATIONS
# ============================================================

TOTAL_DURATION = (
    (T - 1) * FRAME_INTERVAL_S
)

NYQUIST_FREQUENCY = (
    1.0 / (2.0 * FRAME_INTERVAL_S)
)

MIN_RESOLVABLE_PERIOD = (
    1.0 / NYQUIST_FREQUENCY
)

print("\nTEMPORAL RESOLUTION")
print("-" * 55)

print(
    f"Frame interval: {FRAME_INTERVAL_S:.2f} s"
)

print(
    f"Number of frames: {T}"
)

print(
    f"Total recording duration: "
    f"{TOTAL_DURATION:.2f} s"
)

print(
    f"Total duration: "
    f"{TOTAL_DURATION/60:.2f} minutes"
)

print(
    f"Sampling frequency: "
    f"{1/FRAME_INTERVAL_S:.5f} Hz"
)

print(
    f"Nyquist frequency: "
    f"{NYQUIST_FREQUENCY:.5f} Hz"
)

print(
    f"Nyquist limiting period: "
    f"{MIN_RESOLVABLE_PERIOD:.2f} s"
)


# ============================================================
# 9. SAVE DUAL-CHANNEL AUDIT
# ============================================================

cell7_report = {

    "dataset": DATA_FILENAME,

    "axes": tiff_axes,

    "shape": list(shape),

    "channels": {
        "0": "PLCδ-PH-mCherry",
        "1": "Arp66b-GFP"
    },

    "membrane_channel": int(
        MEMBRANE_CHANNEL
    ),

    "arp66b_channel": int(
        ARP66B_CHANNEL
    ),

    "time_indices": [
        int(v) for v in TIME_INDICES
    ],

    "candidate_z_planes": [
        int(v) for v in CANDIDATE_Z_PLANES
    ],

    "frame_interval_seconds": float(
        FRAME_INTERVAL_S
    ),

    "total_duration_seconds": float(
        TOTAL_DURATION
    ),

    "sampling_frequency_hz": float(
        1.0 / FRAME_INTERVAL_S
    ),

    "nyquist_frequency_hz": float(
        NYQUIST_FREQUENCY
    ),

    "nyquist_limiting_period_seconds": float(
        MIN_RESOLVABLE_PERIOD
    ),

    "xy_calibration": "not independently verified",

    "mip_usage": (
        "visual anatomical localization only; "
        "not used for quantitative contour extraction"
    )

}

report_path = (
    OUTPUT_DIR / "cell7_dual_channel_audit.json"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        cell7_report,
        f,
        indent=4,
        allow_nan=False
    )

# Verify outputs
for path in [
    overlay_montage_path,
    mip_path,
    membrane_candidates_path,
    report_path
]:

    assert path.exists()

    print("VERIFIED:", path)


print("\n" + "=" * 72)
print("CELL 7 COMPLETED")
print("=" * 72)

print("Dual-channel overlay generated.")
print("Z-projection generated for visual localization.")
print("Membrane candidate-plane montage generated.")
print("Temporal sampling audit completed.")

print(
    "\nNo ROI or medial Z-plane has been automatically "
    "selected. Biological geometry must be checked first."
)
