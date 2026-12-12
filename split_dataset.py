
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("data/MICC-F220")
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)

SEED = 42
TEST_RATIO = 0.30

def parse_image(path):
    stem = path.stem

    # Example: CRW_4853tamp131
    forged = re.fullmatch(r"(.+?)tamp(\d+)", stem, re.I)

    if forged:
        return forged.group(1), 1

    # Reject unfamiliar names containing "tamp"
    if "tamp" in stem.lower():
        raise ValueError(f"Unknown forged filename: {path.name}")

    # Example: CRW_4853_scale
    group_id = re.sub(r"_scale$", "", stem, flags=re.I)
    return group_id, 0


# 1. Read files and identify source groups
files = sorted(DATA_DIR.glob("*.jpg"))

groups = defaultdict(list)

for path in files:
    group_id, label = parse_image(path)
    groups[group_id].append({
        "filename": path.name,
        "group_id": group_id,
        "true_label": label,
    })

all_rows = [r for g in groups.values() for r in g]

n_original = sum(r["true_label"] == 0 for r in all_rows)
n_forged = sum(r["true_label"] == 1 for r in all_rows)

print("Total images:", len(all_rows))
print("Original images:", n_original)
print("Forged images:", n_forged)
print("Source groups:", len(groups))

if len(all_rows) != 220 or n_original != 110 or n_forged != 110:
    raise RuntimeError("Unexpected dataset counts!")

# 2. Audit inferred source relationships
unpaired = [
    gid for gid, rows in groups.items()
    if not any(r["true_label"] == 0 for r in rows)
]

print("Groups without authentic counterpart:", len(unpaired))
print("Examples:", unpaired[:10])

largest = sorted(
    groups.items(),
    key=lambda x: len(x[1]),
    reverse=True
)[:5]

print("\nLargest groups:")
for gid, rows in largest:
    print(gid, ":", len(rows), "images")

# 3. Choose group-level split
# Try several seeded splits to balance image counts
group_ids = sorted(groups)
n_test_groups = max(1, round(len(group_ids) * TEST_RATIO))

target_total = len(all_rows) * TEST_RATIO
target_original = n_original * TEST_RATIO
target_forged = n_forged * TEST_RATIO

rng = random.Random(SEED)
best_score = float("inf")
best_test = None

for _ in range(2000):
    candidate = set(rng.sample(group_ids, n_test_groups))
    test_rows = [
        r for gid in candidate for r in groups[gid]
    ]

    total = len(test_rows)
    original = sum(r["true_label"] == 0 for r in test_rows)
    forged = total - original

    score = (
        abs(total - target_total)
        + abs(original - target_original)
        + abs(forged - target_forged)
    )

    if score < best_score:
        best_score = score
        best_test = candidate.copy()

# 4. Assign splits
for gid, rows in groups.items():
    split = "test" if gid in best_test else "validation"
    for r in rows:
        r["split"] = split

# 5. Verify source-group separation
validation_groups = {
    r["group_id"] for r in all_rows
    if r["split"] == "validation"
}
test_groups = {
    r["group_id"] for r in all_rows
    if r["split"] == "test"
}

assert validation_groups.isdisjoint(test_groups)

# 6. Save CSV without copying images
output = OUT_DIR / "micc_split.csv"

with output.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filename", "group_id",
            "true_label", "split"
        ]
    )
    writer.writeheader()
    writer.writerows(sorted(
        all_rows, key=lambda r: r["filename"]
    ))

print("\nSplit summary:")

for split in ("validation", "test"):
    subset = [r for r in all_rows if r["split"] == split]
    normal = sum(r["true_label"] == 0 for r in subset)
    forged = sum(r["true_label"] == 1 for r in subset)

    print(
        f"{split}: {len(subset)} images "
        f"(normal={normal}, forged={forged})"
    )

print("\nNo overlapping source-group IDs.")
print("Saved:", output)
