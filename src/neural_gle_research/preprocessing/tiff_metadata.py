# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [16]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 16 ----------------
import tifffile

tif_path = "nsc_microscopy_data/6D_Arp66b_NSC2_time_20_sec_per_frame.tif"
with tifffile.TiffFile(tif_path) as tif:
    s = tif.series[0]
    print("TIFF Integrity : OK")
    print("Series Count   :", len(tif.series))
    print("Shape          :", s.shape)
    print("Axes           :", s.axes)
    print("Dtype          :", s.dtype)
    if tif.imagej_metadata:
        print("ImageJ Metadata:", tif.imagej_metadata)
