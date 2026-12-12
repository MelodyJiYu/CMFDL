
import csv
from pathlib import Path

RESULTS = Path("results")


def read_csv(name):
    with (RESULTS / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


predictions = read_csv("micc_full_results.csv")
splits = read_csv("micc_split.csv")

split_map = {
    r["filename"]: r["split"]
    for r in splits
}

# Collect SIFT and ORB predictions per image
images = {}

for r in predictions:
    name = r["filename"]

    if name not in images:
        images[name] = {
            "filename": name,
            "true_label": int(r["true_label"]),
            "split": split_map[name],
        }

    images[name][r["method"]] = int(
        r["predicted_label"]
    )

rows = []

for item in images.values():
    sift = item["sift"]
    orb = item["orb"]

    item["or_prediction"] = int(sift or orb)
    item["and_prediction"] = int(sift and orb)
    rows.append(item)


def metrics(subset, pred_key):
    tp = sum(
        r["true_label"] == 1 and r[pred_key] == 1
        for r in subset
    )
    tn = sum(
        r["true_label"] == 0 and r[pred_key] == 0
        for r in subset
    )
    fp = sum(
        r["true_label"] == 0 and r[pred_key] == 1
        for r in subset
    )
    fn = sum(
        r["true_label"] == 1 and r[pred_key] == 0
        for r in subset
    )

    accuracy = (tp + tn) / len(subset)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return accuracy, precision, recall, f1, tp, tn, fp, fn


for split in ("validation", "test"):
    subset = [r for r in rows if r["split"] == split]

    print(f"\n========== {split.upper()} ==========")

    for method in ("sift", "orb", "or_prediction",
                   "and_prediction"):
        result = metrics(subset, method)
        acc, prec, rec, f1, tp, tn, fp, fn = result

        print(
            f"{method:15s} "
            f"Accuracy={acc:.2%} "
            f"Precision={prec:.2%} "
            f"Recall={rec:.2%} "
            f"F1={f1:.2%} "
            f"TP={tp} TN={tn} FP={fp} FN={fn}"
        )

output = RESULTS / "micc_fusion_baselines.csv"

with output.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=[
            "filename", "true_label", "split",
            "sift", "orb",
            "or_prediction", "and_prediction"
        ]
    )
    writer.writeheader()
    writer.writerows(sorted(
        rows, key=lambda r: r["filename"]
    ))

print("\nSaved:", output)
