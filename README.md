<<<<<<< HEAD
# NeuroVision: Brain MRI Research Prototype

A Streamlit research application for image-level brain MRI classification, optional pixel-mask segmentation, model explanations, evaluation, and downloadable reports. It is designed to run against the `Training/` and `Testing/` class-folder dataset already in this repository.

> **Research use only — not a medical device or diagnosis.** Predictions and masks can be wrong and must not guide care. Have MRI studies interpreted by a qualified clinician. Do not upload identifiable patient data to a public deployment.

## What is included

- **Four image-level classes:** `glioma`, `meningioma`, `notumor`, and `pituitary`.
- **Classifier:** MobileNetV2 transfer learning, online geometric/intensity augmentation, fine-tuning, test-set classification report, confusion matrix, and misclassification list.
- **Classification baseline:** HOG + LinearSVC evaluated on the same fixed `Testing/` split for a classical-versus-deep-learning comparison.
- **Visual explanation:** model-agnostic occlusion sensitivity map. This indicates score sensitivity, not tumor location.
- **Optional segmentation:** U-Net training and inference from paired 2D MRI/mask files. The included `Training/` and `Testing/` folders contain class labels only, not pixel masks; therefore segmentation is disabled until a separately annotated dataset is supplied.
- **Assessment report:** downloadable PDF with model output, class scores, mask area if available, timestamp, and limitations.
- **Evaluation artifacts:** machine-readable JSON in `models/` generated after training.

## Project layout

```text
app.py
src/mri_models.py
scripts/train_classifier.py
scripts/train_segmentation.py
Training/<class>/*
Testing/<class>/*
data/segmentation/images/       # add paired annotated images
data/segmentation/masks/        # add corresponding binary masks
models/                         # generated model weights and metrics
```

## Setup

Use Python 3.10 on native Windows (TensorFlow 2.10 CPU) or Python 3.10/3.11 on Linux/macOS. Native Windows TensorFlow is not available for newer Python versions in this dependency setup; if Python 3.10 is not installed, install it first or use WSL2/Linux. The version markers in `requirements.txt` select compatible TensorFlow and NumPy versions.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Linux/macOS, substitute `python3.11 -m venv .venv` for the first command.

Run the app:

```powershell
streamlit run app.py
```

No trained weights are committed. When no classifier is present, the dashboard offers **Train classifier from this dataset**; training creates `models/classifier.keras`, class metadata, held-out test metrics, a confusion matrix, and misclassified-image records. The dashboard can also load `models/segmenter.keras`, but segmentation requires separately annotated masks.

## Train the classifier

Expected layout:

```text
Training/
  glioma/ meningioma/ notumor/ pituitary/
Testing/
  glioma/ meningioma/ notumor/ pituitary/
```

You can train directly from the dashboard or from the project root using:

```powershell
python -m scripts.train_classifier --epochs 12 --fine-tune-epochs 3
```

The first run downloads ImageNet MobileNetV2 weights. The model uses augmentation, trains a MobileNetV2 classification head, fine-tunes the last backbone layers, selects the best checkpoint using validation loss, and evaluates on `Testing/`. For custom paths or training durations:

```powershell
python -m scripts.train_classifier --train-dir Training --test-dir Testing --epochs 12 --fine-tune-epochs 3
```

Generated files include the deployable model, class order, test classification report/confusion matrix, and `classification_errors.json`. The PDF and dashboard separate per-image model scores from test-set evaluation metrics. Scores are not calibrated and accuracy cannot be guaranteed or inferred before running evaluation. Review class-level precision/recall and errors; aggregate accuracy alone is not enough. The supplied folder dataset has no verified patient identifiers, so possible slice leakage must be addressed before research performance claims.

Run the classical image-feature baseline separately:

```powershell
python scripts/compare_classification.py
```

It saves HOG + LinearSVC metrics and error examples to `models/classical_baseline_evaluation.json`. Compare this report with `models/classifier_evaluation.json`; identical test data does not fix patient leakage or dataset bias.

## Train segmentation (requires annotated masks)

Add image and binary mask pairs with matching file stems (the extensions may differ), for example `case_001.jpg` and `case_001.png`:

```text
data/segmentation/
  images/
    case_001.jpg
  masks/
    case_001.png
```

Masks should have background value 0 and foreground greater than 0. Run:

```powershell
python scripts/train_segmentation.py --epochs 50
```

The script trains a U-Net with binary cross-entropy plus Dice loss and reports validation Dice/IoU alongside a per-image Otsu intensity-threshold baseline on the same held-out annotated cases. The current script uses a random image split; replace it with a patient-level split before reporting meaningful generalization. Do not interpret segmentation area as physical volume; spacing metadata is not included in this 2D image dataset.

## Research evaluation checklist

1. Split by patient, not by image or slice; keep a final untouched test set.
2. Report per-class precision, recall, F1, confusion matrix, and confidence calibration.
3. Evaluate segmentation with Dice and IoU on held-out expert masks, including per-class/per-site results.
4. Compare augmentation/model variants and a conventional baseline (for example HOG + SVM) under identical splits.
5. Test external datasets/scanners, inspect subgroup performance, and document distribution shift.
6. Treat explanations as visualization aids only; do not claim they establish causal evidence.
7. Record dataset provenance, annotation protocol, licensing, model version, and limitations.

## Privacy and deployment

The prototype does not intentionally persist uploaded images, but hosting platforms, proxies, or deployment logs may retain data. Use only de-identified data with proper authorization. Do not deploy for clinical use or expose a public upload endpoint for patient studies.
=======
# Brain_tumor_detection
company weekly task
>>>>>>> 1f858972c98e7e31a51c8bec7e0000170c827cf3
