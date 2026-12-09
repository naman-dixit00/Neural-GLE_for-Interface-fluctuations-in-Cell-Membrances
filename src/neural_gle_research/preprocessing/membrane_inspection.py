# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [22]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 22 ----------------
# ============================================================
# CELL 9 — ISOLATED MEMBRANE INTERFACE INSPECTION
#
# Provisional working plane: Z=7
#
# C0: PLCδ-PH-mCherry — actual membrane marker
# C1: Arp66b-GFP — associated protein signal
#
# Goal:
# Examine the actual membrane boundary independently
# before any segmentation or contour tracking.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import tifffile
import json

from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROVISIONAL_Z = 7

INSPECTION_TIMES = [
    0, 14, 28, 42, 56,
    70, 85, 99, 113
]

# Existing broad context ROI from Cell 8.
# Coordinates refer to the original 317 x 317 TIFF.
CONTEXT_ROI = (
    95, 250,
    145, 300
)

x0, x1, y0, y1 = CONTEXT_ROI

assert PROVISIONAL_Z in range(Z)

assert len(INSPECTION_TIMES) == 9

assert all(
    0 <= t < T for t in INSPECTION_TIMES
)

assert 0 <= x0 < x1 <= X
assert 0 <= y0 < y1 <= Y

assert DATA_PATH.exists()

print("=" * 72)
print("CELL 9 — ISOLATED MEMBRANE CHANNEL INSPECTION")
print("=" * 72)

print("Provisional Z:", PROVISIONAL_Z)
print("Context ROI:", CONTEXT_ROI)

print("Membrane channel:", MEMBRANE_CHANNEL)
print("Arp66b channel:", ARP66B_CHANNEL)


# ============================================================
# 2. READ ACTUAL TIFF PLANES
# ============================================================

channel_crops = {
    MEMBRANE_CHANNEL: {},
    ARP66B_CHANNEL: {}
}

with tifffile.TiffFile(DATA_PATH) as tif:

    assert tif.series[0].axes == "TZCYX"

    assert tuple(tif.series[0].shape) == (
        114, 15, 2, 317, 317
    )

    for t in INSPECTION_TIMES:

        for channel in [
            MEMBRANE_CHANNEL,
            ARP66B_CHANNEL
        ]:

            page_idx = (
                (t * Z + PROVISIONAL_Z) * C
                + channel
            )

            image = tif.pages[
                page_idx
            ].asarray()

            assert image.shape == (Y, X)

            crop = image[
                y0:y1,
                x0:x1
            ].copy()

            channel_crops[channel][t] = crop

print("\nExtracted images:")
print(
    "Membrane:",
    len(channel_crops[MEMBRANE_CHANNEL])
)

print(
    "Arp66b:",
    len(channel_crops[ARP66B_CHANNEL])
)


# ============================================================
# 3. FIXED-CONTRAST DISPLAY FUNCTION
# ============================================================

def show_channel_crop(
    ax,
    image,
    channel,
    title
):

    low, high = contrast_limits[channel]

    ax.imshow(
        image,
        cmap="gray",
        origin="upper",
        vmin=low,
        vmax=high,
        interpolation="nearest"
    )

    ax.set_title(
        title,
        fontsize=9
    )

    # Original image coordinates on cropped images.
    local_width = x1 - x0
    local_height = y1 - y0

    xticks = np.arange(
        0,
        local_width + 1,
        25
    )

    yticks = np.arange(
        0,
        local_height + 1,
        25
    )

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(
        [str(x0 + int(v)) for v in xticks],
        fontsize=7
    )

    ax.set_yticklabels(
        [str(y0 + int(v)) for v in yticks],
        fontsize=7
    )

    ax.set_xlabel(
        "Original X coordinate (pixels)",
        fontsize=7
    )

    ax.set_ylabel(
        "Original Y coordinate (pixels)",
        fontsize=7
    )

    ax.grid(
        alpha=0.15,
        linewidth=0.4
    )


# ============================================================
# 4. MEMBRANE CHANNEL: C0 ONLY
# ============================================================

fig, membrane_axes = plt.subplots(
    3,
    3,
    figsize=(15, 12),
    squeeze=False
)

for index, t in enumerate(INSPECTION_TIMES):

    ax = membrane_axes.flat[index]

    image = channel_crops[
        MEMBRANE_CHANNEL
    ][t]

    show_channel_crop(
        ax,
        image,
        MEMBRANE_CHANNEL,
        f"C0 membrane | T={t} | {t*FRAME_INTERVAL_S/60:.1f} min"
    )

fig.suptitle(
    "PLCδ-PH-mCherry — Isolated Plasma-Membrane Signal, Z=7",
    fontsize=14
)

fig.tight_layout()

membrane_only_path = (
    OUTPUT_DIR / "cell9_membrane_channel_only_z7.png"
)

fig.savefig(
    membrane_only_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 5. ARP66B CHANNEL: C1 ONLY
# ============================================================

fig, arp_axes = plt.subplots(
    3,
    3,
    figsize=(15, 12),
    squeeze=False
)

for index, t in enumerate(INSPECTION_TIMES):

    ax = arp_axes.flat[index]

    image = channel_crops[
        ARP66B_CHANNEL
    ][t]

    show_channel_crop(
        ax,
        image,
        ARP66B_CHANNEL,
        f"C1 Arp66b | T={t} | {t*FRAME_INTERVAL_S/60:.1f} min"
    )

fig.suptitle(
    "Arp66b-GFP — Isolated Associated Signal, Z=7",
    fontsize=14
)

fig.tight_layout()

arp_only_path = (
    OUTPUT_DIR / "cell9_arp66b_channel_only_z7.png"
)

fig.savefig(
    arp_only_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 6. DIRECT CHANNEL COMPARISON AT KEY FRAMES
# ============================================================

KEY_TIMES = [
    0, 28, 56, 85
]

fig, comparison_axes = plt.subplots(
    len(KEY_TIMES),
    2,
    figsize=(11, 15),
    squeeze=False
)

for row, t in enumerate(KEY_TIMES):

    membrane = channel_crops[
        MEMBRANE_CHANNEL
    ][t]

    arp = channel_crops[
        ARP66B_CHANNEL
    ][t]

    show_channel_crop(
        comparison_axes[row, 0],
        membrane,
        MEMBRANE_CHANNEL,
        f"Membrane C0 — T={t}"
    )

    show_channel_crop(
        comparison_axes[row, 1],
        arp,
        ARP66B_CHANNEL,
        f"Arp66b C1 — T={t}"
    )

fig.suptitle(
    "Independent fluorescence-channel comparison at Z=7",
    fontsize=14
)

fig.tight_layout()

channel_comparison_path = (
    OUTPUT_DIR / "cell9_channel_comparison_z7.png"
)

fig.savefig(
    channel_comparison_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 7. PIXEL-COORDINATE REFERENCE
# ============================================================

# This image provides a full-frame coordinate reference
# for later manual annotation of the ICB-associated membrane.

REFERENCE_TIME = 28

with tifffile.TiffFile(DATA_PATH) as tif:

    full_membrane = tif.pages[
        (REFERENCE_TIME * Z + PROVISIONAL_Z) * C
        + MEMBRANE_CHANNEL
    ].asarray()

    full_arp = tif.pages[
        (REFERENCE_TIME * Z + PROVISIONAL_Z) * C
        + ARP66B_CHANNEL
    ].asarray()


fig, axes_reference = plt.subplots(
    1,
    2,
    figsize=(12, 5)
)

for ax, image, channel, title in [

    (
        axes_reference[0],
        full_membrane,
        MEMBRANE_CHANNEL,
        "C0 — Plasma membrane"
    ),

    (
        axes_reference[1],
        full_arp,
        ARP66B_CHANNEL,
        "C1 — Arp66b"
    )

]:

    low, high = contrast_limits[channel]

    ax.imshow(
        image,
        cmap="gray",
        origin="upper",
        vmin=low,
        vmax=high
    )

    ax.set_title(
        title + f" | T={REFERENCE_TIME}, Z=7"
    )

    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")

    ax.set_xticks(
        np.arange(0, X + 1, 25)
    )

    ax.set_yticks(
        np.arange(0, Y + 1, 25)
    )

    ax.grid(alpha=0.3, linewidth=0.4)


# Candidate ROI outline
for ax in axes_reference:

    rectangle = plt.Rectangle(
        (x0, y0),
        x1-x0,
        y1-y0,
        fill=False,
        edgecolor="cyan",
        linewidth=1.5
    )

    ax.add_patch(rectangle)

fig.tight_layout()

coordinate_path = (
    OUTPUT_DIR / "cell9_full_frame_coordinate_reference.png"
)

fig.savefig(
    coordinate_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ============================================================
# 8. DATA AVAILABILITY AND INTENSITY DECLARATIONS
# ============================================================

cell9_report = {

    "dataset": DATA_FILENAME,

    "provisional_z_plane": int(
        PROVISIONAL_Z
    ),

    "candidate_context_roi_xyxy": [
        int(x0),
        int(x1),
        int(y0),
        int(y1)
    ],

    "membrane_channel": int(
        MEMBRANE_CHANNEL
    ),

    "arp66b_channel": int(
        ARP66B_CHANNEL
    ),

    "inspection_time_indices": [
        int(t) for t in INSPECTION_TIMES
    ],

    "frame_interval_seconds": float(
        FRAME_INTERVAL_S
    ),

    "xy_measurements": "pixels only; calibration unavailable",

    "display_normalization": (
        "Fixed channel-wise display limits from Cell 6. "
        "No frame-specific normalization."
    ),

    "biological_interpretation": (
        "C0 is used for membrane-boundary identification. "
        "C1 is used as an associated protein signal and "
        "is not treated as a substitute for the membrane."
    ),

    "segmentation_performed": False,

    "contour_closed_artificially": False,

    "final_z_selection": None,

    "final_membrane_roi": None

}

report_path = (
    OUTPUT_DIR / "cell9_isolated_channel_audit.json"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        cell9_report,
        f,
        indent=4,
        allow_nan=False
    )


# ============================================================
# 9. FINAL OUTPUT VERIFICATION
# ============================================================

for path in [

    membrane_only_path,

    arp_only_path,

    channel_comparison_path,

    coordinate_path,

    report_path

]:

    assert path.exists()

    print("VERIFIED:", path)


print("\n" + "=" * 72)
print("CELL 9 COMPLETED")
print("=" * 72)

print("Working plane: Z=7 (PROVISIONAL)")
print("Membrane channel isolated: YES")
print("Arp66b channel isolated: YES")
print("Fixed contrast used: YES")
print("Original pixel coordinates preserved: YES")

print("Automatic segmentation: NO")
print("Artificial contour closure: NO")
print("Final ICB contour selection: PENDING")
