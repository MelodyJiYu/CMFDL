
import cv2
import numpy as np
from pathlib import Path

# 1. Load image
image = cv2.imread("data/forged.png")

if image is None:
    raise FileNotFoundError("Cannot load forged.png")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 2. Extract ORB features
orb = cv2.ORB_create(nfeatures=2000)
keypoints, descriptors = orb.detectAndCompute(gray, None)

print("ORB keypoints:", len(keypoints))

if descriptors is None or len(keypoints) < 3:
    raise RuntimeError("Not enough ORB features.")

# 3. Self-matching with Hamming distance
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
knn_matches = matcher.knnMatch(
    descriptors, descriptors, k=8
)

good_matches = []

for neighbors in knn_matches:
    valid = []

    for m in neighbors:
        if m.queryIdx == m.trainIdx:
            continue

        p1 = np.array(keypoints[m.queryIdx].pt)
        p2 = np.array(keypoints[m.trainIdx].pt)

        if np.linalg.norm(p1 - p2) < 40:
            continue

        valid.append(m)

    if len(valid) < 2:
        continue

    best, second = valid[:2]

    if best.distance >= 0.75 * second.distance:
        continue

    if best.queryIdx < best.trainIdx:
        good_matches.append(best)

print("Good matches:", len(good_matches))

# 4. RANSAC verification
if len(good_matches) < 3:
    print("Not enough matches for RANSAC.")
    raise SystemExit

src_pts = np.float32([
    keypoints[m.queryIdx].pt for m in good_matches
])

dst_pts = np.float32([
    keypoints[m.trainIdx].pt for m in good_matches
])

matrix, inlier_mask = cv2.estimateAffinePartial2D(
    src_pts,
    dst_pts,
    method=cv2.RANSAC,
    ransacReprojThreshold=3.0
)

if matrix is None or inlier_mask is None:
    print("RANSAC failed.")
    raise SystemExit

inlier_mask = inlier_mask.ravel().astype(bool)

inliers = [
    m for m, keep in zip(good_matches, inlier_mask)
    if keep
]

print("RANSAC inliers:", len(inliers))
print("Estimated transformation:")
print(matrix)

# 5. Draw verified matches
result = image.copy()

for m in inliers:
    p1 = tuple(np.int32(keypoints[m.queryIdx].pt))
    p2 = tuple(np.int32(keypoints[m.trainIdx].pt))

    cv2.circle(result, p1, 3, (0, 255, 0), -1)
    cv2.circle(result, p2, 3, (0, 0, 255), -1)
    cv2.line(result, p1, p2, (255, 0, 0), 1)

# 6. Save results
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "orb_matches.png"
cv2.imwrite(str(output_path), result)

print("Result saved to:", output_path)
