from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from skimage.filters import threshold_otsu

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = (256, 256)


def paired_files(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError("Both image and mask directories must exist.")
    supported = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    masks = {path.stem: path for path in mask_dir.iterdir() if path.suffix.lower() in supported}
    pairs = [
        (path, masks[path.stem])
        for path in image_dir.iterdir()
        if path.suffix.lower() in supported and path.stem in masks
    ]
    if len(pairs) < 2:
        raise ValueError(
            f"Found {len(pairs)} matching image/mask pairs. At least two exact-stem pairs are required."
        )
    return sorted(pairs)


def load_pair(image_path: Path, mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(image_path).convert("L").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    mask = Image.open(mask_path).convert("L").resize(IMAGE_SIZE, Image.Resampling.NEAREST)
    image_array = np.asarray(image, dtype=np.float32)[..., None] / 255.0
    mask_array = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)[..., None]
    return image_array, mask_array


def dice_score(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred >= 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    total = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3])
    return tf.reduce_mean((2.0 * intersection + 1e-6) / (total + 1e-6))


def dice_loss(y_true, y_pred):
    return 1.0 - dice_score(y_true, y_pred)


def build_unet():
    inputs = tf.keras.Input((*IMAGE_SIZE, 1))
    skips = []
    x = inputs
    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        skips.append(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(512, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(512, 3, padding="same", activation="relu")(x)
    for filters, skip in zip((256, 128, 64, 32), reversed(skips)):
        x = tf.keras.layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
        x = tf.keras.layers.Concatenate()([x, skip])
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    outputs = tf.keras.layers.Conv2D(1, 1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name="mri_unet_segmenter")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a U-Net from paired MRI images and binary masks.")
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "segmentation" / "images")
    parser.add_argument("--masks", type=Path, default=ROOT / "data" / "segmentation" / "masks")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()

    pairs = paired_files(args.images, args.masks)
    loaded = [load_pair(image_path, mask_path) for image_path, mask_path in pairs]
    images = np.stack([pair[0] for pair in loaded])
    masks = np.stack([pair[1] for pair in loaded])
    train_images, validation_images, train_masks, validation_masks = train_test_split(
        images, masks, test_size=0.2, random_state=42
    )
    model = build_unet()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=lambda y_true, y_pred: tf.keras.losses.binary_crossentropy(y_true, y_pred) + dice_loss(
            y_true, y_pred
        ),
        metrics=[dice_score],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.fit(
        train_images,
        train_masks,
        validation_data=(validation_images, validation_masks),
        batch_size=8,
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_loss")
        ],
    )
    prediction = model.predict(validation_images, verbose=0) >= 0.5
    truth = validation_masks >= 0.5
    intersection = np.logical_and(prediction, truth).sum(axis=(1, 2, 3))
    total = prediction.sum(axis=(1, 2, 3)) + truth.sum(axis=(1, 2, 3))
    dice = (2 * intersection + 1e-6) / (total + 1e-6)
    union = np.logical_or(prediction, truth).sum(axis=(1, 2, 3))
    iou = (intersection + 1e-6) / (union + 1e-6)
    otsu_prediction = np.stack(
        [
            (image[..., 0] >= threshold_otsu(image[..., 0]))[..., None]
            for image in validation_images
        ]
    )
    otsu_intersection = np.logical_and(otsu_prediction, truth).sum(axis=(1, 2, 3))
    otsu_total = otsu_prediction.sum(axis=(1, 2, 3)) + truth.sum(axis=(1, 2, 3))
    otsu_dice = (2 * otsu_intersection + 1e-6) / (otsu_total + 1e-6)
    otsu_union = np.logical_or(otsu_prediction, truth).sum(axis=(1, 2, 3))
    otsu_iou = (otsu_intersection + 1e-6) / (otsu_union + 1e-6)
    model.save(args.output_dir / "segmenter.keras")
    metrics = {
        "validation_images": int(len(validation_images)),
        "mean_dice": float(dice.mean()),
        "mean_iou": float(iou.mean()),
        "otsu_baseline_mean_dice": float(otsu_dice.mean()),
        "otsu_baseline_mean_iou": float(otsu_iou.mean()),
        "threshold": 0.5,
        "note": "Validation is image-level random split; use patient-level splits for valid estimates.",
    }
    import json

    with (args.output_dir / "segmentation_evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print(f"Validation Dice: {metrics['mean_dice']:.4f}; IoU: {metrics['mean_iou']:.4f}")
    print(f"Saved segmenter and evaluation under {args.output_dir}")


if __name__ == "__main__":
    main()
