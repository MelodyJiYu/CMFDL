
import csv
from pathlib import Path

RESULT_DIR = Path("results")

def read_csv(filename):
    with (RESULT_DIR / filename).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


# Load saved predictions and split information
predictions = read_csv("micc_full_results.csv")
splits = read_csv("micc_split.csv")

split_map = {
    row["filename"]: row["split"]
    for row in splits
}

def calculate_metrics(rows):
    tp = sum(
        int(r["true_label"]) == 1 and
        int(r["predicted_label"]) == 1
        for r in rows
    )
    tn = sum(
        int(r["true_label"]) == 0 and
        int(r["predicted_label"]) == 0
        for r in rows
    )
    fp = sum(
        int(r["true_label"]) == 0 and
        int(r["predicted_label"]) == 1
        for r in rows
    )
    fn = sum(
        int(r["true_label"]) == 1 and
        int(r["predicted_label"]) == 0
        for r in rows
    )

    accuracy = (tp + tn) / len(rows)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    avg_time = sum(float(r["runtime_s"]) for r in rows) / len(rows)

    return {
        "samples": len(rows),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "AvgRuntime": avg_time,
    }


summary = []

for split in ("validation", "test"):
    print(f"\n========== {split.upper()} ==========")

    for method in ("sift", "orb"):
        rows = [
            r for r in predictions
            if split_map.get(r["filename"]) == split
            and r["method"] == method
        ]

        if not rows:
            raise RuntimeError(
                f"No predictions for {split}/{method}"
            )

        metrics = calculate_metrics(rows)

        print(
            f"{method.upper()}: "
            f"N={metrics['samples']} "
            f"Accuracy={metrics['Accuracy']:.2%} "
            f"Precision={metrics['Precision']:.2%} "
            f"Recall={metrics['Recall']:.2%} "
            f"F1={metrics['F1']:.2%} "
            f"AvgTime={metrics['AvgRuntime']:.4f}s"
        )

        summary.append({
            "split": split,
            "method": method,
            **metrics
        })


output = RESULT_DIR / "micc_split_summary.csv"

with output.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(summary[0].keys())
    )
    writer.writeheader()
    writer.writerows(summary)

print("\nSaved:", output)
