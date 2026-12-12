"""Run frozen inference on one image or on the archived MICC-F220 test split."""
import argparse
import csv
import json
from pathlib import Path

import cv2

from adaptive_policy import adaptive_fusion
from evaluation import FREEZE, RESULTS, rows, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--test-dir", type=Path, help="Directory of MICC-F220 JPEGs")
    parser.add_argument("--output", type=Path, help="New CSV path for test-set predictions")
    args = parser.parse_args()
    if args.output and not args.test_dir:
        parser.error("--output is for --test-dir")
    manifest = json.loads(FREEZE.read_text())
    cv2.setNumThreads(manifest["environment"]["opencv_threads"])

    def infer(path):
        image = cv2.imread(str(path))
        if image is None:
            parser.exit(2, f"Cannot read input image: {path}\n")
        return adaptive_fusion(image, manifest["config"])

    if args.image:
        print(json.dumps(infer(args.image), indent=2))
        return
    predictions = []
    for sample in rows(RESULTS / "micc_split.csv"):
        if sample["split"] == "test":
            result = infer(args.test_dir / sample["filename"])
            predictions.append(dict(filename=sample["filename"], true_label=sample["true_label"],
                                    **result))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=predictions[0].keys())
            writer.writeheader()
            writer.writerows(predictions)
    print(json.dumps(dict(images=len(predictions), **scores(predictions, "detected")), indent=2))


if __name__ == "__main__":
    main()
