
import argparse
import csv
from pathlib import Path

import cv2
from baseline import detect_copy_move

DATA_DIR = Path("data/MICC-F220")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def load_dataset():
    """Read images and image-level labels."""
    items = []
    for path in sorted(DATA_DIR.glob("*.jpg")):
        # MICC-F220 naming convention
        label = 1 if "tamp" in path.stem.lower() else 0
        items.append((path, label))
    return items


def run_evaluation(items):
    rows = []

    total = len(items) * 2
    current = 0

    for image_path, label in items:
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"[SKIP] Cannot read: {image_path.name}")
            continue

        for method in ("sift", "orb"):
            current += 1
            result = detect_copy_move(image, method=method)
            prediction = int(result["detected"])

            row = {
                "filename": image_path.name,
                "method": method,
                "true_label": label,
                "predicted_label": prediction,
                "correct": int(prediction == label),
                "keypoints": result["n_keypoints"],
                "good_matches": result["n_good_matches"],
                "inliers": result["n_inliers"],
                "inlier_ratio": round(result["inlier_ratio"], 4),
                "runtime_s": round(result["runtime_s"], 4),
            }
            rows.append(row)

            status = "OK" if prediction == label else "WRONG"
            print(
                f"[{current}/{total}] {image_path.name} "
                f"| {method.upper()} "
                f"| True={label} Pred={prediction} "
                f"| {status}"
            )

    return rows


def save_results(rows, filename):
    if not rows:
        print("No results to save.")
        return

    output_path = RESULTS_DIR / filename

    with output_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results: {output_path}")

    for method in ("sift", "orb"):
        subset = [r for r in rows if r["method"] == method]
        if not subset:
            continue

        correct = sum(r["correct"] for r in subset)
        accuracy = correct / len(subset)

        print(
            f"{method.upper()}: "
            f"{correct}/{len(subset)} correct, "
            f"accuracy={accuracy:.2%}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate the full dataset"
    )
    args = parser.parse_args()

    items = load_dataset()
    originals = [x for x in items if x[1] == 0]
    forged = [x for x in items if x[1] == 1]

    print(f"Original images: {len(originals)}")
    print(f"Forged images: {len(forged)}")

    if len(originals) != 110 or len(forged) != 110:
        raise RuntimeError(
            "Unexpected dataset counts. Check folder and labels."
        )

    if args.all:
        selected = items
        output_name = "micc_full_results.csv"
    else:
        # Smoke test only, not a representative evaluation
        selected = originals[:5] + forged[:5]
        output_name = "micc_smoke_test.csv"

    print(f"Testing {len(selected)} images...\n")

    rows = run_evaluation(selected)
    save_results(rows, output_name)
