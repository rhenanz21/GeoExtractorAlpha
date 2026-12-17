"""
Geo Extractor Alpha v0.4 - High Pass processor
Usage: GeoExtractorAlpha.exe input.tif output.tif
No Python required on target PC when packaged as EXE.
"""
import sys, os
import numpy as np
from PIL import Image, ImageFilter

def process(src, dst, radius=12.0, strength=2.5, threshold=1.5, soft_clip=42.0):
    im = Image.open(src).convert("F")
    original = np.asarray(im, dtype=np.float32)
    # Gaussian low-frequency estimate; subtract it to isolate local details.
    low = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)
    detail = original - low
    # Suppress tiny fluctuations/noise without erasing stronger edges.
    detail = np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0.0)
    # Amplify detail around neutral gray, retaining positive and negative polarity.
    centered = detail * strength
    # Smoothly limit extremes to avoid clipped, lumpy white/black patches.
    centered = soft_clip * np.tanh(centered / soft_clip)
    result = np.clip(32768.0 + centered * 256.0, 0, 65535).astype(np.uint16)
    out = Image.fromarray(result, mode="I;16")
    out.save(dst, format="TIFF")
    return original.shape[1], original.shape[0]

def main():
    if len(sys.argv) < 3:
        print("Usage: GeoExtractorAlpha.exe input.tif output.tif")
        input("Press Enter to close...")
        return
    src, dst = sys.argv[1], sys.argv[2]
    try:
        w,h = process(src,dst)
        print(f"Processed {w} x {h} -> {dst}")
    except Exception as e:
        print("Processing failed:", e)
        input("Press Enter to close...")
        raise

if __name__ == "__main__":
    main()
