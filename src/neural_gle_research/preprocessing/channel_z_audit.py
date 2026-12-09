# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [19]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 19 ----------------
# ============================================================
# CELL 6 — CHANNEL IDENTIFICATION & Z-PLANE AUDIT
#
# Dataset:
# 6D_Arp66b_NSC2_time_20_sec_per_frame.tif
#
# Channel 0: TRITC / PLCδ-PH-mCherry (plasma membrane)
# Channel 1: FITC / Arp66b-GFP (Arp2/3-associated signal)
#
# TIFF axes: TZCYX
#
# Outputs:
#   1. Membrane-channel Z-plane montage
#   2. Arp66b-channel Z-plane montage
#   3. Quantitative Z-plane diagnostics
#   4. XY calibration audit
#   5. JSON metadata report with integrity verification
# ============================================================


# ============================================================
# 0. IMPORTS AND CONFIGURATION
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tifffile
import re
import json
import math

from pathlib import Path
from scipy.ndimage import gaussian_filter
from IPython.display import display


# ------------------------------------------------------------
# Verify input paths
# ------------------------------------------------------------

DATA_PATH = Path(DATA_PATH)
OUTPUT_DIR = Path(OUTPUT_DIR)

assert DATA_PATH.exists(), (
    f"Dataset not found: {DATA_PATH}"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 68)
print("CELL 6 — CHANNEL IDENTIFICATION & Z-PLANE AUDIT")
print("=" * 68)

print("Input:", DATA_PATH)
print("Output directory:", OUTPUT_DIR.resolve())


# ============================================================
# 1. VERIFY TIFF STRUCTURE
# ============================================================

with tifffile.TiffFile(DATA_PATH) as tif:

    series = tif.series[0]

    # Important: preserve TIFF axes as a string.
    # Do not reuse this variable for matplotlib plotting axes.

    tiff_axes = str(series.axes)

    shape = tuple(
        int(v) for v in series.shape
    )

    assert tiff_axes == "TZCYX", (
        f"Unexpected TIFF axes: {tiff_axes}"
    )

    T, Z, C, Y, X = shape

    assert shape == (
        114, 15, 2, 317, 317
    ), (
        f"Unexpected TIFF shape: {shape}"
    )

    assert len(tif.pages) == T * Z * C, (
        "TIFF page count does not agree with declared dimensions."
    )

    print("\nTIFF SERIES INFORMATION")
    print("-" * 50)

    print("Axes:", tiff_axes)
    print("Shape:", shape)
    print("Time points:", T)
    print("Z slices:", Z)
    print("Channels:", C)
    print("Image height:", Y)
    print("Image width:", X)
    print("Data type:", series.dtype)
    print("Pages:", len(tif.pages))


    # --------------------------------------------------------
    # ImageJ metadata
    # --------------------------------------------------------

    ij = tif.imagej_metadata or {}

    info = ij.get("Info", "")

    if isinstance(info, bytes):
        info = info.decode(errors="replace")

    info = str(info)

    # Channel metadata extraction

    channel_1_match = re.search(
        r"Name\s+#1\s*=\s*(.+)",
        info
    )

    channel_2_match = re.search(
        r"Name\s+#2\s*=\s*(.+)",
        info
    )

    channel_1_name = (
        channel_1_match.group(1).strip()
        if channel_1_match
        else "UNKNOWN"
    )

    channel_2_name = (
        channel_2_match.group(1).strip()
        if channel_2_match
        else "UNKNOWN"
    )

    print("\nCHANNEL METADATA")
    print("-" * 50)

    print("Channel 1:", channel_1_name)
    print("Channel 2:", channel_2_name)

    # Validate the filter/channel identity
    assert "TRITC" in channel_1_name.upper(), (
        f"Unexpected channel 1 metadata: {channel_1_name}"
    )

    assert "FITC" in channel_2_name.upper(), (
        f"Unexpected channel 2 metadata: {channel_2_name}"
    )


    # --------------------------------------------------------
    # Validate TIFF page indexing against ImageJ Labels
    # --------------------------------------------------------

    labels = ij.get("Labels", [])

    def parse_page_label(label):

        match = re.search(
            r"c:(\d+)/(\d+)\s+z:(\d+)/(\d+)\s+t:(\d+)/(\d+)",
            str(label)
        )

        if match is None:
            return None

        c, nc, z, nz, t, nt = map(
            int,
            match.groups()
        )

        return c - 1, z - 1, t - 1


    def expected_page_index(t, z, c):

        return (t * Z + z) * C + c


    if labels:

        test_coordinates = [
            (0, 0, 0),
            (0, 0, 1),
            (0, 1, 0),
            (0, 1, 1),
            (56, 7, 0),
            (113, 14, 1)
        ]

        for t, z, c in test_coordinates:

            page_index = expected_page_index(
                t, z, c
            )

            actual = parse_page_label(
                labels[page_index]
            )

            expected = (c, z, t)

            assert actual == expected, (
                f"Page ordering mismatch: "
                f"page={page_index}, "
                f"expected={expected}, "
                f"actual={actual}"
            )

        print("\nTIFF page ordering: VERIFIED")

    else:

        print(
            "\nWARNING: TIFF page labels unavailable. "
            "Page ordering is inferred from TZCYX axes."
        )


    # ========================================================
    # 2. BIOLOGICAL CHANNEL ASSIGNMENT
    # ========================================================

    MEMBRANE_CHANNEL = 0

    ARP66B_CHANNEL = 1

    CHANNEL_MAP = {
        0: "PLCδ-PH-mCherry — plasma membrane",
        1: "Arp66b-GFP — Arp2/3-associated signal"
    }

    # Recording interval from the selected time-lapse dataset.
    FRAME_INTERVAL_S = 20.0

    # Z-stack spacing specified in the acquisition description.
    # This is a declared metadata value, not a TIFF-extracted tag.
    Z_SPACING_UM = 0.3

    print("\nBIOLOGICAL CHANNEL ASSIGNMENT")
    print("-" * 50)

    for channel, name in CHANNEL_MAP.items():

        print(
            f"C{channel}: {name}"
        )

    print(
        "\nFrame interval:",
        FRAME_INTERVAL_S,
        "seconds"
    )

    print(
        "Z spacing:",
        Z_SPACING_UM,
        "µm"
    )


    # ========================================================
    # 3. SELECT TIME POINTS AND EXTRACT Z PLANES
    # ========================================================

    TIME_INDICES = [
        0,
        28,
        56,
        85,
        113
    ]

    Z_INDICES = list(range(Z))


    def read_plane(t, z, c):

        assert 0 <= t < T
        assert 0 <= z < Z
        assert 0 <= c < C

        page_index = expected_page_index(
            t, z, c
        )

        image = tif.pages[
            page_index
        ].asarray()

        assert image.shape == (Y, X), (
            f"Unexpected image shape at "
            f"T={t}, Z={z}, C={c}"
        )

        return image.astype(
            np.float32,
            copy=False
        )


    sampled_images = {}

    for c in range(C):

        for t in TIME_INDICES:

            for z in Z_INDICES:

                sampled_images[
                    (c, t, z)
                ] = read_plane(t, z, c)


    print("\nSELECTED PLANES EXTRACTED")
    print("-" * 50)

    print("Sampled images:", len(sampled_images))

    assert len(sampled_images) == (
        C * len(TIME_INDICES) * Z
    )


    # ========================================================
    # 4. COMMON DISPLAY CONTRAST LIMITS
    # ========================================================

    contrast_limits = {}

    for c in range(C):

        values = np.concatenate([

            sampled_images[
                (c, t, z)
            ].ravel()

            for t in TIME_INDICES
            for z in Z_INDICES

        ])

        vmin, vmax = np.percentile(
            values,
            [1, 99.7]
        )

        contrast_limits[c] = (
            float(vmin),
            float(vmax)
        )

        print(
            f"Channel {c} display limits:",
            contrast_limits[c]
        )


    # ========================================================
    # 5. MEMBRANE CHANNEL Z-PLANE MONTAGE
    # ========================================================

    fig, membrane_plot_axes = plt.subplots(
        len(TIME_INDICES),
        Z,
        figsize=(21, 12),
        squeeze=False
    )

    for row, t in enumerate(TIME_INDICES):

        for z in Z_INDICES:

            ax = membrane_plot_axes[row, z]

            ax.imshow(
                sampled_images[
                    (MEMBRANE_CHANNEL, t, z)
                ],
                cmap="gray",
                vmin=contrast_limits[
                    MEMBRANE_CHANNEL
                ][0],
                vmax=contrast_limits[
                    MEMBRANE_CHANNEL
                ][1],
                interpolation="nearest"
            )

            if row == 0:

                ax.set_title(
                    f"Z={z}",
                    fontsize=8
                )

            if z == 0:

                ax.set_ylabel(
                    f"T={t}\n"
                    f"({t * FRAME_INTERVAL_S / 60:.1f} min)",
                    fontsize=9
                )

            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "PLCδ-PH-mCherry — Membrane Channel Z-plane Audit",
        fontsize=15
    )

    fig.tight_layout()

    membrane_montage_path = (
        OUTPUT_DIR / "cell6_membrane_z_montage.png"
    )

    fig.savefig(
        membrane_montage_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close(fig)


    # ========================================================
    # 6. ARP66B-GFP CHANNEL Z-PLANE MONTAGE
    # ========================================================

    fig, arp_plot_axes = plt.subplots(
        len(TIME_INDICES),
        Z,
        figsize=(21, 12),
        squeeze=False
    )

    for row, t in enumerate(TIME_INDICES):

        for z in Z_INDICES:

            ax = arp_plot_axes[row, z]

            ax.imshow(
                sampled_images[
                    (ARP66B_CHANNEL, t, z)
                ],
                cmap="gray",
                vmin=contrast_limits[
                    ARP66B_CHANNEL
                ][0],
                vmax=contrast_limits[
                    ARP66B_CHANNEL
                ][1],
                interpolation="nearest"
            )

            if row == 0:

                ax.set_title(
                    f"Z={z}",
                    fontsize=8
                )

            if z == 0:

                ax.set_ylabel(
                    f"T={t}\n"
                    f"({t * FRAME_INTERVAL_S / 60:.1f} min)",
                    fontsize=9
                )

            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Arp66b-GFP — Arp2/3-associated Signal Z-plane Audit",
        fontsize=15
    )

    fig.tight_layout()

    arp_montage_path = (
        OUTPUT_DIR / "cell6_arp66b_z_montage.png"
    )

    fig.savefig(
        arp_montage_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close(fig)


    # ========================================================
    # 7. QUANTITATIVE Z-PLANE DIAGNOSTICS
    # ========================================================

    z_quality = []

    for z in Z_INDICES:

        membrane_images = [

            sampled_images[
                (MEMBRANE_CHANNEL, t, z)
            ]

            for t in TIME_INDICES

        ]

        median_intensity = np.mean([

            np.median(im)

            for im in membrane_images

        ])

        upper_percentile = np.mean([

            np.percentile(im, 99)

            for im in membrane_images

        ])

        robust_contrast = (
            upper_percentile - median_intensity
        )

        gradient_energy = []

        for im in membrane_images:

            smoothed = gaussian_filter(
                im,
                sigma=1.0
            )

            gy, gx = np.gradient(
                smoothed
            )

            energy = np.mean(
                gx**2 + gy**2
            )

            gradient_energy.append(
                float(energy)
            )

        z_quality.append({

            "z_index": int(z),

            "z_position_um": float(
                z * Z_SPACING_UM
            ),

            "median_intensity": float(
                median_intensity
            ),

            "p99_intensity": float(
                upper_percentile
            ),

            "robust_contrast": float(
                robust_contrast
            ),

            "gradient_energy": float(
                np.mean(gradient_energy)
            )

        })


    z_quality_df = pd.DataFrame(
        z_quality
    )

    print("\nMEMBRANE CHANNEL — Z-PLANE DIAGNOSTICS")
    print("-" * 50)

    display(z_quality_df)


    # ========================================================
    # 8. XY SPATIAL CALIBRATION AUDIT
    # ========================================================

    pixel_width = ij.get(
        "pixel_width",
        None
    )

    pixel_height = ij.get(
        "pixel_height",
        None
    )

    print("\nXY SPATIAL CALIBRATION")
    print("-" * 50)

    print("Pixel width:", pixel_width)
    print("Pixel height:", pixel_height)

    if pixel_width is None or pixel_height is None:

        print(
            "XY calibration is NOT available in the "
            "ImageJ metadata extracted from this TIFF."
        )

        print(
            "All contour measurements must remain "
            "in pixel units until spatial calibration "
            "is independently verified."
        )

    else:

        print(
            "XY calibration values detected."
        )

        print(
            "Verify exported TIFF calibration against "
            "the original acquisition metadata."
        )


    # ========================================================
    # 9. JSON-SAFE SERIALIZATION FUNCTION
    # ========================================================

    def make_json_serializable(obj):

        if isinstance(obj, np.ndarray):

            return obj.tolist()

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


    # --------------------------------------------------------
    # 10. Build the complete audit report
    # --------------------------------------------------------

    audit_report = {

        "dataset": DATA_FILENAME,

        "dataset_path": str(DATA_PATH),

        "axes": tiff_axes,

        "shape": list(shape),

        "dtype": str(series.dtype),

        "number_of_pages": int(len(tif.pages)),

        "channels": CHANNEL_MAP,

        "channel_metadata": {

            "c0": channel_1_name,

            "c1": channel_2_name

        },

        "membrane_channel": int(
            MEMBRANE_CHANNEL
        ),

        "arp66b_channel": int(
            ARP66B_CHANNEL
        ),

        "frame_interval_seconds": float(
            FRAME_INTERVAL_S
        ),

        "z_spacing_um": float(
            Z_SPACING_UM
        ),

        "time_indices_inspected": [
            int(v) for v in TIME_INDICES
        ],

        "z_indices_inspected": [
            int(v) for v in Z_INDICES
        ],

        "xy_pixel_width": (
            float(pixel_width)
            if pixel_width is not None
            else None
        ),

        "xy_pixel_height": (
            float(pixel_height)
            if pixel_height is not None
            else None
        ),

        "z_plane_diagnostics": z_quality

    }


    # --------------------------------------------------------
    # 11. Save JSON metadata audit
    # --------------------------------------------------------

    audit_report = make_json_serializable(
        audit_report
    )

    audit_path = (
        OUTPUT_DIR / "cell6_channel_z_audit.json"
    )

    with open(
        audit_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            audit_report,
            f,
            indent=4,
            allow_nan=False
        )


    # --------------------------------------------------------
    # 12. Reopen and validate the JSON
    # --------------------------------------------------------

    with open(
        audit_path,
        "r",
        encoding="utf-8"
    ) as f:

        verified_report = json.load(f)


    assert verified_report["axes"] == "TZCYX"

    assert verified_report["shape"] == [
        114, 15, 2, 317, 317
    ]

    assert verified_report["membrane_channel"] == 0

    assert verified_report["arp66b_channel"] == 1

    assert len(
        verified_report["z_plane_diagnostics"]
    ) == 15


# ============================================================
# 13. FINAL OUTPUT VERIFICATION
# ============================================================

print("\n" + "=" * 68)
print("CELL 6 COMPLETED SUCCESSFULLY")
print("=" * 68)

print("\nTIFF INFORMATION")

print("Axes:", tiff_axes)
print("Shape:", shape)

print("\nBIOLOGICAL CHANNELS")

print(
    "Membrane:",
    CHANNEL_MAP[MEMBRANE_CHANNEL]
)

print(
    "Arp66b:",
    CHANNEL_MAP[ARP66B_CHANNEL]
)

print("\nACQUISITION INFORMATION")

print(
    "Frame interval:",
    FRAME_INTERVAL_S,
    "seconds"
)

print(
    "Z spacing:",
    Z_SPACING_UM,
    "µm"
)

print("\nSAVED OUTPUTS")

output_files = [

    membrane_montage_path,

    arp_montage_path,

    audit_path

]

for path in output_files:

    assert path.exists(), (
        f"Missing output file: {path}"
    )

    print(
        "VERIFIED:",
        path
    )

print("\nJSON serialization: PASSED")
print("JSON reopening: PASSED")
print("JSON integrity verification: PASSED")

print("\nAll Cell 6 execution and integrity checks passed.")

print(
    "\nIMPORTANT: No Z-plane has been automatically selected. "
    "Final medial-plane selection requires biological "
    "and geometrical inspection."
)
