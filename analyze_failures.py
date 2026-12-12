
import csv
from pathlib import Path
from collections import Counter

RESULTS = Path("results")
MIN_INLIERS = 8
MIN_RATIO = 0.30


def read_csv(name):
    with (RESULTS / name).open(
        newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


# Load the previous evaluation results
predictions = read_csv("micc_full_results.csv")
splits = read_csv("micc_split.csv")

split_map = {
    row["filename"]: row["split"]
    for row in splits
}

images = {}

for row in predictions:
    name = row["filename"]
    method = row["method"]

    if name not in images:
        images[name] = {
            "filename": name,
            "true_label": int(row["true_label"]),
            "split": split_map[name],
        }

    images[name][method] = {
        "detected": int(row["predicted_label"]),
        "keypoints": int(row["keypoints"]),
        "matches": int(row["good_matches"]),
        "inliers": int(row["inliers"]),
        "ratio": float(row["inlier_ratio"]),
    }


def failure_reason(result):
    count_ok = result["inliers"] >= MIN_INLIERS
    ratio_ok = result["ratio"] >= MIN_RATIO

    if not count_ok and not ratio_ok:
        return "Both insufficient"
    elif not count_ok:
        return "Too few inliers"
    elif not ratio_ok:
        return "Low inlier ratio"
    return "Thresholds passed"


records = []

for item in images.values():
    if item["true_label"] != 1:
        continue

    sift = item["sift"]
    orb = item["orb"]

    if not sift["detected"] and not orb["detected"]:
        category = "Both missed"
    elif sift["detected"] and not orb["detected"]:
        category = "SIFT only"
    elif orb["detected"] and not sift["detected"]:
        category = "ORB only"
    else:
        category = "Both detected"

    records.append({
        "filename": item["filename"],
        "split": item["split"],
        "category": category,
        "sift_matches": sift["matches"],
        "sift_inliers": sift["inliers"],
        "sift_ratio": sift["ratio"],
        "sift_reason": failure_reason(sift),
        "orb_matches": orb["matches"],
        "orb_inliers": orb["inliers"],
        "orb_ratio": orb["ratio"],
        "orb_reason": failure_reason(orb),
    })


# Save all forged-image analysis
output = RESULTS / "micc_failure_analysis.csv"

with output.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0].keys())
    )
    writer.writeheader()
    writer.writerows(records)

print("Saved:", output)

# Summary of detection categories
for split in ("validation", "test"):
    subset = [r for r in records if r["split"] == split]

    print(f"\n========== {split.upper()} ==========")

    counts = Counter(r["category"] for r in subset)

    for category in [
        "Both detected",
        "SIFT only",
        "ORB only",
        "Both missed",
    ]:
        print(f"{category}: {counts[category]}")


# Examine images missed by both methods
missed = [
    r for r in records
    if r["category"] == "Both missed"
]

print("\n========== BOTH MISSED ==========")
print("Total:", len(missed))

for method in ("sift", "orb"):
    reasons = Counter(
        r[f"{method}_reason"] for r in missed
    )

    print(f"\n{method.upper()} failure reasons:")
    for reason, count in reasons.items():
        print(f"  {reason}: {count}")


print("\n========== TEST SET FAILURES ==========")

for r in missed:
    if r["split"] != "test":
        continue

    print("\nImage:", r["filename"])

    print(
        f"  SIFT: matches={r['sift_matches']}, "
        f"inliers={r['sift_inliers']}, "
        f"ratio={r['sift_ratio']:.3f}"
    )

    print(
        f"  ORB: matches={r['orb_matches']}, "
        f"inliers={r['orb_inliers']}, "
        f"ratio={r['orb_ratio']:.3f}"
    )

    print("  SIFT reason:", r["sift_reason"])
    print("  ORB reason:", r["orb_reason"])


print("\n========== COMPLEMENTARY CASES ==========")

for category in ("SIFT only", "ORB only"):
    subset = [
        r for r in records
        if r["category"] == category
    ]

    print(f"\n{category}: {len(subset)} images")

    for r in subset[:8]:
        print(
            r["filename"],
            f"({r['split']})"
        )
