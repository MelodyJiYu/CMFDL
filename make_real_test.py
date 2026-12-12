
import cv2
import numpy as np
from pathlib import Path

data_dir = Path("data")
image = cv2.imread(str(data_dir / "building.png"))

if image is None:
    raise FileNotFoundError("Cannot find data/building.png")

# Source region: the white SUV
src_x, src_y = 260, 775
width, height = 200, 120

# Destination: road area
dst_x, dst_y = 480, 935

h, w = image.shape[:2]

if (src_x + width > w or src_y + height > h or
    dst_x + width > w or dst_y + height > h):
    raise ValueError("Copy region exceeds image boundaries")

# Copy the source region
patch = image[
    src_y:src_y + height,
    src_x:src_x + width
].copy()

# Create forged image
forged = image.copy()
forged[
    dst_y:dst_y + height,
    dst_x:dst_x + width
] = patch

# Ground truth: pasted region
mask = np.zeros((h, w), dtype=np.uint8)
mask[
    dst_y:dst_y + height,
    dst_x:dst_x + width
] = 255

cv2.imwrite(str(data_dir / "original_real.png"), image)
cv2.imwrite(str(data_dir / "forged_real.png"), forged)
cv2.imwrite(str(data_dir / "mask_real.png"), mask)

print("Real-image test samples generated!")
print("Image size:", w, "x", h)
print("Source:", (src_x, src_y))
print("Destination:", (dst_x, dst_y))
print("Expected translation:",
      (dst_x - src_x, dst_y - src_y))
