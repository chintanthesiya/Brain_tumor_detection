from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = {".jpg", ".jpeg", ".png"}
FEATURE_SIZE = (96, 96)


def collect_images(root: Path, class_names: list[str] | None = None):
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    names = class_names or sorted(path.name for path in root.iterdir() if path.is_dir())
    images, labels, filenames = [], [], []
    for label, name in enumerate(names):
        class_dir = root / name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory is missing: {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in SUPPORTED:
                continue
            with Image.open(path) as image:
                images.append(
                    np.asarray(
                        image.convert("L").resize(FEATURE_SIZE, Image.Resampling.BILINEAR),
                        dtype=np.uint8,
                    )
                )
            labels.append(label)
            filenames.append(path.relative_to(root).as_posix())
    if not images:
        raise ValueError(f"No supported images found in {root}")
    return np.stack(images), np.asarray(labels), filenames


def extract_features(images: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            hog(
                image,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
            )
            for image in images
        ]
    ).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a HOG + linear SVM baseline using the same fixed test split."
    )
    parser.add_argument("--train-dir", type=Path, default=ROOT / "Training")
    parser.add_argument("--test-dir", type=Path, default=ROOT / "Testing")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()

    class_names = sorted(path.name for path in args.train_dir.iterdir() if path.is_dir())
    train_images, train_labels, _ = collect_images(args.train_dir, class_names)
    test_images, test_labels, test_filenames = collect_images(args.test_dir, class_names)
    train_features = extract_features(train_images)
    test_features = extract_features(test_images)
    model = LinearSVC(class_weight="balanced", max_iter=5000, random_state=42)
    model.fit(train_features, train_labels)
    predicted = model.predict(test_features)
    report = classification_report(
        test_labels,
        predicted,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    errors = [
        {
            "file": filename,
            "true_class": class_names[int(actual)],
            "predicted_class": class_names[int(predicted_label)],
        }
        for filename, actual, predicted_label in zip(test_filenames, test_labels, predicted)
        if actual != predicted_label
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "model": "HOG + LinearSVC",
        "feature_size": list(FEATURE_SIZE),
        "test_accuracy": float(accuracy_score(test_labels, predicted)),
        "class_names": class_names,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            test_labels, predicted, labels=list(range(len(class_names)))
        ).tolist(),
        "misclassifications": errors,
    }
    with (args.output_dir / "classical_baseline_evaluation.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=2)
    print(f"HOG + LinearSVC test accuracy: {result['test_accuracy']:.4f}")
    print(f"Saved baseline metrics under {args.output_dir}")


if __name__ == "__main__":
    main()
