
import cv2
import numpy as np
from pathlib import Path

# Prepare folders
out_dir = Path("data")
out_dir.mkdir(exist_ok=True)

rng = np.random.default_rng(42)

# Create a textured background
image = rng.integers(60, 170, (512, 512, 3), dtype=np.uint8)
image = cv2.GaussianBlur(image, (5, 5), 0)

# Create a distinctive textured source patch
patch = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)

for _ in range(25):
    x, y = rng.integers(5, 95, size=2)
    cv2.circle(
        patch, (int(x), int(y)),
        int(rng.integers(2, 9)),
        (255, 255, 255), -1
    )

# Put the source patch into the image
image[80:180, 80:180] = patch

# Copy it to another location
forged = image.copy()
forged[300:400, 320:420] = patch

# Ground truth: pasted region only
mask = np.zeros((512, 512), dtype=np.uint8)
mask[300:400, 320:420] = 255

cv2.imwrite(str(out_dir / "original.png"), image)
cv2.imwrite(str(out_dir / "forged.png"), forged)
cv2.imwrite(str(out_dir / "mask.png"), mask)

print("Images generated successfully!")
