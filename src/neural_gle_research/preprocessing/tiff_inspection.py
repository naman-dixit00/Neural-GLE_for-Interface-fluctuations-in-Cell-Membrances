# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [17]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 17 ----------------
# CELL 4 — TIFF STRUCTURE INSPECTION

from xml.etree import ElementTree as ET

with tifffile.TiffFile(DATA_PATH) as tif:

    print("=" * 68)
    print("TIFF SERIES INFORMATION")
    print("=" * 68)

    for index, series in enumerate(tif.series):

        print(f"\nSeries {index}")

        print("Shape:", series.shape)
        print("Axes:", series.axes)
        print("Dtype:", series.dtype)
        print("Pages:", len(series.pages))

    print("\nTotal TIFF pages:", len(tif.pages))

    # OME channel metadata
    if tif.ome_metadata:

        print("\nOME CHANNEL METADATA")

        root = ET.fromstring(tif.ome_metadata)

        channel_metadata = []

        for element in root.iter():

            if element.tag.endswith("Channel"):

                channel_metadata.append(
                    element.attrib
                )

        for channel in channel_metadata:
            print(channel)

    else:

        print(
            "\nNo OME XML metadata detected. "
            "Channel mapping will need page-level inspection."
        )

    # Preview page metadata only
    print("\nFIRST TIFF PAGES")

    for index in range(min(8, len(tif.pages))):

        page = tif.pages[index]

        print(
            f"Page {index}: "
            f"shape={page.shape}, "
            f"dtype={page.dtype}, "
            f"samples_per_pixel={page.samplesperpixel}"
        )

print("\nTIFF metadata inspection completed.")
