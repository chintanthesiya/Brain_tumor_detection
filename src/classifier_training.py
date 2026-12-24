from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = (224, 224)
SUPPORTED_IMAGES = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}


def _image_counts(directory: Path, class_names: list[str] | None = None) -> dict[str, int]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    names = class_names or sorted(path.name for path in directory.iterdir() if path.is_dir())
    return {
        name: sum(
            1
            for path in (directory / name).iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGES
        )
        for name in names
        if (directory / name).is_dir()
    }


def train_classifier(
    train_dir: Path = ROOT / "Training",
    test_dir: Path = ROOT / "Testing",
    output_dir: Path = ROOT / "models",
    head_epochs: int = 12,
    fine_tune_epochs: int = 3,
    epoch_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Train MobileNetV2 and save deployable model plus held-out test results."""
    try:
        import numpy as np
        import tensorflow as tf
        from sklearn.metrics import classification_report, confusion_matrix
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow, NumPy, and scikit-learn are required. Install project dependencies "
            "in the same Python environment that runs Streamlit."
        ) from error

    if head_epochs < 1 or fine_tune_epochs < 0:
        raise ValueError("Head training must have at least one epoch; fine-tuning may be zero.")
    tf.keras.utils.set_random_seed(42)

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory does not exist: {train_dir}")
    class_names = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    if len(class_names) < 2:
        raise ValueError(f"Expected at least two class folders in {train_dir}.")
    training_counts = _image_counts(train_dir, class_names)
    test_counts = _image_counts(test_dir, class_names)
    if set(training_counts) != set(class_names) or set(test_counts) != set(class_names):
        raise ValueError("Training and Testing must contain the same class folders.")
    if any(count < 5 for count in training_counts.values()):
        raise ValueError("Each training class needs at least five supported images for the validation split.")
    if any(count < 1 for count in test_counts.values()):
        raise ValueError("Each class needs at least one supported image in Testing.")

    for split_name, directory in (("Training", train_dir), ("Testing", test_dir)):
        actual_classes = sorted(path.name for path in directory.iterdir() if path.is_dir())
        if actual_classes != class_names:
            raise ValueError(
                f"{split_name} classes {actual_classes} do not match training classes {class_names}."
            )

    training = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMAGE_SIZE,
        batch_size=32,
        label_mode="categorical",
        validation_split=0.2,
        subset="training",
        seed=42,
    )
    validation = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMAGE_SIZE,
        batch_size=32,
        label_mode="categorical",
        validation_split=0.2,
        subset="validation",
        seed=42,
    )
    if training.class_names != class_names or validation.class_names != class_names:
        raise ValueError("Dataset loader class order does not match the discovered training classes.")

    test = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        class_names=class_names,
        image_size=IMAGE_SIZE,
        batch_size=32,
        label_mode="categorical",
        shuffle=False,
    )
    test_paths = list(test.file_paths)
    test = test.prefetch(tf.data.AUTOTUNE)
    training = training.prefetch(tf.data.AUTOTUNE)
    validation = validation.prefetch(tf.data.AUTOTUNE)

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.04),
            tf.keras.layers.RandomZoom(0.08),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="training_augmentation",
    )
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    values = augmentation(inputs)
    values = tf.keras.applications.mobilenet_v2.preprocess_input(values)
    values = backbone(values, training=False)
    values = tf.keras.layers.GlobalAveragePooling2D()(values)
    values = tf.keras.layers.Dropout(0.25)(values)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(values)
    model = tf.keras.Model(inputs, outputs, name="mri_mobilenetv2_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    head_model_path = output_dir / "classifier_head_best.keras"
    fine_tune_model_path = output_dir / "classifier_finetune_best.keras"

    class EpochProgress(tf.keras.callbacks.Callback):
        def __init__(self, offset: int, total: int, phase: str):
            super().__init__()
            self.offset = offset
            self.total = total
            self.phase = phase

        def on_epoch_end(self, epoch, logs=None):
            if epoch_callback:
                epoch_callback(self.offset + epoch + 1, self.total, self.phase)

    def callbacks(offset: int, total: int, phase: str, checkpoint_path: Path):
        return [
            tf.keras.callbacks.EarlyStopping(
                patience=4, restore_best_weights=True, monitor="val_loss"
            ),
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint_path, save_best_only=True, monitor="val_loss"
            ),
            EpochProgress(offset, total, phase),
        ]

    model.fit(
        training,
        validation_data=validation,
        epochs=head_epochs,
        callbacks=callbacks(
            0,
            head_epochs + fine_tune_epochs,
            "Training classification head",
            head_model_path,
        ),
        verbose=0 if epoch_callback else 1,
    )
    if fine_tune_epochs:
        backbone.trainable = True
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            training,
            validation_data=validation,
            epochs=fine_tune_epochs,
            callbacks=callbacks(
                head_epochs,
                head_epochs + fine_tune_epochs,
                "Fine-tuning",
                fine_tune_model_path,
            ),
            verbose=0 if epoch_callback else 1,
        )

    candidates = [head_model_path]
    if fine_tune_epochs:
        candidates.append(fine_tune_model_path)
    validation_losses = [
        float(tf.keras.models.load_model(path).evaluate(validation, verbose=0)[0])
        for path in candidates
    ]
    best_model_path = candidates[int(np.argmin(validation_losses))]
    model = tf.keras.models.load_model(best_model_path)
    model.save(output_dir / "classifier.keras")
    with (output_dir / "classifier_classes.json").open("w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2)

    y_true = np.concatenate([np.argmax(labels.numpy(), axis=1) for _, labels in test])
    y_probability = model.predict(test, verbose=0)
    y_predicted = np.argmax(y_probability, axis=1)
    report = classification_report(
        y_true,
        y_predicted,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_predicted, labels=list(range(len(class_names)))).tolist()
    errors = [
        {
            "file": str(test_paths[index]),
            "true_class": class_names[int(actual)],
            "predicted_class": class_names[int(predicted)],
            "model_score": float(y_probability[index, predicted]),
        }
        for index, (actual, predicted) in enumerate(zip(y_true, y_predicted))
        if actual != predicted
    ]
    validation_loss, validation_accuracy = model.evaluate(validation, verbose=0)
    source_training_count = int(sum(training_counts.values()))
    validation_count = int(source_training_count * 0.2)
    metrics = {
        "architecture": "MobileNetV2 transfer learning",
        "input_size": list(IMAGE_SIZE),
        "class_names": class_names,
        "source_training_images": source_training_count,
        "training_images": source_training_count - validation_count,
        "validation_images": validation_count,
        "validation_fraction": 0.2,
        "test_images": int(len(y_true)),
        "training_class_counts": training_counts,
        "test_class_counts": test_counts,
        "validation_loss": float(validation_loss),
        "validation_accuracy": float(validation_accuracy),
        "test_accuracy": float(np.mean(y_true == y_predicted)),
        "classification_report": report,
        "confusion_matrix": matrix,
        "confidence_scores_calibrated": False,
        "random_seed": 42,
        "notes": [
            "The supplied folder dataset has no verified patient identifiers; image-level splits may leak related slices.",
            "Test performance is specific to this dataset and is not evidence of clinical accuracy or external generalization.",
        ],
    }
    with (output_dir / "classifier_evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    with (output_dir / "classification_errors.json").open("w", encoding="utf-8") as file:
        json.dump(errors, file, indent=2)
    return metrics
