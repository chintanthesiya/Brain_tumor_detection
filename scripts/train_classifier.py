from __future__ import annotations

import argparse
from pathlib import Path

from src.classifier_training import ROOT, train_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the MRI image classifier.")
    parser.add_argument("--train-dir", type=Path, default=ROOT / "Training")
    parser.add_argument("--test-dir", type=Path, default=ROOT / "Testing")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()

    metrics = train_classifier(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        head_epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
    )
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Saved model and evaluation artifacts under {args.output_dir}")


if __name__ == "__main__":
    main()
