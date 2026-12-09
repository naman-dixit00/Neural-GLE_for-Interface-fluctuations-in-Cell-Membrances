# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [18]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 18 ----------------
# CELL 5 — RAW IMAGE PREVIEW

with tifffile.TiffFile(DATA_PATH) as tif:

    n_preview = min(8, len(tif.pages))

    fig, axes = plt.subplots(
        2, 4,
        figsize=(15, 7)
    )

    axes = axes.ravel()

    for index in range(n_preview):

        image = tif.pages[index].asarray()

        image = np.squeeze(image)

        if image.ndim == 3:

            if image.shape[-1] in (3, 4):
                display_image = image
            else:
                display_image = image[0]

        elif image.ndim == 2:

            display_image = image

        else:

            raise ValueError(
                f"Unexpected TIFF page dimensions: {image.shape}"
            )

        axes[index].imshow(
            display_image,
            cmap="gray" if display_image.ndim == 2 else None
        )

        axes[index].set_title(
            f"TIFF page {index}"
        )

        axes[index].axis("off")

    for index in range(n_preview, len(axes)):
        axes[index].axis("off")

    fig.suptitle(
        "Neural Stem-Cell Plasma Membrane Microscopy Preview"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "raw_microscopy_preview.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
