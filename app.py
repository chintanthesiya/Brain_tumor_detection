from __future__ import annotations

import io
import json
import sys
from datetime import datetime, timezone
from importlib.util import find_spec
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.mri_models import (
    MODEL_DIR,
    compute_occlusion_map,
    load_classifier,
    load_segmenter,
    predict_class,
    predict_mask,
)

st.set_page_config(
    page_title="NeuroVision | MRI Research",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; color: #172b3a; }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
    .stApp [data-testid="stMarkdownContainer"] { color: #172b3a; }
    .notice, .notice b { color: #493817 !important; }
    [data-testid="stSidebar"] { background: #ffffff; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label { color: #172b3a; }
    .block-container { padding-top: 2rem; max-width: 1280px; }
    .hero { padding: 1.6rem 1.8rem; border-radius: 18px; color: white;
            background: linear-gradient(120deg, #10243a, #174f66); margin-bottom: 1.2rem; }
    .hero h1 { margin: 0 0 .4rem 0; font-size: 2.2rem; }
    .hero p { margin: 0; color: #d3e6ee; }
    .notice { padding: 1rem; border-left: 4px solid #d69335; background: #fff7e8;
              border-radius: 8px; color: #493817; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_models():
    return load_classifier(), load_segmenter()


def load_evaluation() -> dict | None:
    path = MODEL_DIR / "classifier_evaluation.json"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as file:
        result = json.load(file)
    if not isinstance(result, dict):
        raise ValueError(f"Invalid classifier evaluation file: {path}")
    return result


def _report_image(image: Image.Image) -> tuple[ReportImage, io.BytesIO]:
    buffer = io.BytesIO()
    preview = image.convert("RGB").copy()
    preview.thumbnail((700, 700))
    preview.save(buffer, format="JPEG", quality=88)
    buffer.seek(0)
    width = min(300, preview.width)
    height = width * preview.height / preview.width
    return ReportImage(buffer, width=width, height=height), buffer


def build_report(
    filename: str,
    predicted_class: str,
    top_score: float,
    class_scores: dict[str, float],
    area_percent: float | None,
    evaluation: dict | None,
    image: Image.Image,
    mask_overlay: Image.Image | None,
) -> bytes:
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        title="Brain MRI Research Assessment",
        leftMargin=48,
        rightMargin=48,
    )
    styles = getSampleStyleSheet()
    scan_figure, scan_buffer = _report_image(image)
    story = [
        Paragraph("Brain MRI Research Assessment", styles["Title"]),
        Spacer(1, 8),
        Paragraph(
            "<b>Research use only — not a diagnosis.</b> Do not use this output for "
            "treatment or care decisions. A qualified clinician must interpret medical imaging.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        scan_figure,
        Spacer(1, 10),
    ]
    rows = [
        ["Field", "Result"],
        ["Generated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")],
        ["Uploaded image", escape(filename)],
        ["Predicted image category", escape(predicted_class)],
        ["Top-class softmax score (uncalibrated)", f"{top_score:.1%}"],
        ["Model input", "RGB image resized to 224 × 224 pixels"],
        [
            "Training / validation images",
            f"{evaluation.get('training_images', 'not recorded')} / "
            f"{evaluation.get('validation_images', 'not recorded')}"
            if evaluation
            else "Evaluation metadata not available",
        ],
        [
            "Held-out Testing images",
            str(evaluation.get("test_images", "not recorded"))
            if evaluation
            else "Evaluation metadata not available",
        ],
        [
            "Predicted mask area",
            f"{area_percent:.2f}% of the 256 × 256 output mask"
            if area_percent is not None
            else "Not available: no trained segmentation model",
        ],
        [
            "Segmentation note",
            "Model overlay is not a verified tumor boundary."
            if mask_overlay is not None
            else "The supplied dataset has image-level labels only; expert pixel masks are required.",
        ],
        ["Classifier", "MobileNetV2 transfer learning"],
    ]
    details = Table(rows, colWidths=[180, 335], repeatRows=1)
    details.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174f66")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5df")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.extend([details, Spacer(1, 12), Paragraph("Scores by class", styles["Heading2"])])
    score_rows = [["Class", "Softmax score (not calibrated)"]]
    score_rows.extend(
        [escape(name), f"{score:.2%}"]
        for name, score in sorted(class_scores.items(), key=lambda item: item[1], reverse=True)
    )
    score_table = Table(score_rows, colWidths=[180, 335], repeatRows=1)
    score_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7eef3")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5df")),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(score_table)

    if evaluation:
        report = evaluation.get("classification_report", {})
        macro = report.get("macro avg", {})
        story.extend(
            [
                Spacer(1, 14),
                Paragraph("Held-out Testing dataset evaluation", styles["Heading2"]),
                Paragraph(
                    f"Test images: {evaluation.get('test_images', 'not recorded')} · "
                    f"Accuracy: {evaluation.get('test_accuracy', 0):.1%} · "
                    f"Macro F1: {macro.get('f1-score', 0):.1%}",
                    styles["BodyText"],
                ),
                Paragraph(
                    f"Training images: {evaluation.get('training_images', 'not recorded')} · "
                    f"Validation images: {evaluation.get('validation_images', 'not recorded')} · "
                    f"Validation accuracy: {evaluation.get('validation_accuracy', 0):.1%}",
                    styles["BodyText"],
                ),
                Paragraph(
                    "These are dataset-level results, not the accuracy for this uploaded image.",
                    styles["BodyText"],
                ),
                Spacer(1, 8),
            ]
        )
        class_rows = [["Class", "Precision", "Recall", "F1", "Support"]]
        for name in evaluation.get("class_names", []):
            scores = report.get(name, {})
            class_rows.append(
                [
                    escape(name),
                    f"{scores.get('precision', 0):.1%}",
                    f"{scores.get('recall', 0):.1%}",
                    f"{scores.get('f1-score', 0):.1%}",
                    str(scores.get("support", 0)),
                ]
            )
        class_table = Table(class_rows, colWidths=[145, 95, 95, 80, 85], repeatRows=1)
        class_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7eef3")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5df")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.extend([class_table, Spacer(1, 10)])

        matrix = evaluation.get("confusion_matrix")
        names = evaluation.get("class_names", [])
        if matrix and names:
            story.append(Paragraph("Confusion matrix", styles["Heading3"]))
            matrix_rows = [["Actual \\ Predicted"] + [escape(name) for name in names]]
            matrix_rows.extend(
                [[escape(names[index])] + [str(value) for value in row]
                for index, row in enumerate(matrix)
                if index < len(names)]
            )
            story.append(
                Table(
                    matrix_rows,
                    colWidths=[110] + [75] * len(names),
                    repeatRows=1,
                )
            )
            story.append(Spacer(1, 10))

    if mask_overlay is not None:
        overlay_figure, overlay_buffer = _report_image(mask_overlay)
        story.extend(
            [
                Paragraph("Model mask overlay", styles["Heading2"]),
                overlay_figure,
                Spacer(1, 10),
            ]
        )
        _ = overlay_buffer

    story.append(
        Paragraph(
            "A model score is not a calibrated probability or diagnosis and may be incorrect, "
            "especially for images unlike the training data. Testing metrics are specific to "
            "this dataset and do not establish clinical accuracy or external generalization. "
            "The supplied class-folder dataset has no verified patient identifiers, so related "
            "slices may occur across splits. A mask's pixel area is not physical tumor volume.",
            styles["BodyText"],
        )
    )
    document.build(story)
    _ = scan_buffer
    return buffer.getvalue()


def make_overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    resized = image.convert("RGB").resize((mask.shape[1], mask.shape[0]))
    base = np.asarray(resized, dtype=np.uint8)
    tint = np.zeros_like(base)
    tint[:, :, 0] = 255
    alpha = (mask.astype(np.uint8) * 105)[:, :, None]
    blended = (base * (1 - alpha / 255) + tint * (alpha / 255)).astype(np.uint8)
    return Image.fromarray(blended)


def render_training_panel() -> None:
    st.subheader("Train the MRI classifier")
    st.write(
        "No trained classifier is saved yet. Train it from `Training/` and evaluate it "
        "on `Testing/`. The first run downloads MobileNetV2 ImageNet weights and can take "
        "several minutes."
    )
    st.caption(
        "This dataset has image-level labels (glioma, meningioma, no tumor, pituitary), "
        "not tumor-pixel annotations."
    )
    tensorflow_available = find_spec("tensorflow") is not None
    windows_requires_older_python = sys.platform == "win32" and sys.version_info >= (3, 11)
    if not tensorflow_available and windows_requires_older_python:
        st.warning(
            "TensorFlow is unavailable for this native Windows Python version. Install Python "
            "3.10 first, stop this Streamlit process, then install dependencies and relaunch "
            "from that supported environment."
        )
        st.code(
            "py -3.10 -m venv .venv; "
            ".\\.venv\\Scripts\\Activate.ps1; "
            "python -m pip install -r requirements.txt; "
            "streamlit run app.py",
            language="powershell",
        )
        return
    if not tensorflow_available:
        st.warning(
            "TensorFlow is not installed in the active Python environment. Install the project "
            "requirements and restart Streamlit with that same environment."
        )
        return
    if st.button("Train classifier from this dataset", type="primary"):
        from src.classifier_training import train_classifier

        progress = st.progress(0, text="Preparing dataset and model...")
        status = st.empty()

        def update_progress(current: int, total: int, phase: str) -> None:
            progress.progress(min(current / total, 1.0), text=f"{phase}: epoch {current}/{total}")
            status.info("Training in progress. Keep this page open until training finishes.")

        try:
            metrics = train_classifier(epoch_callback=update_progress)
        except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Training failed: {error}")
            return
        get_models.clear()
        st.success(
            f"Training complete. Held-out Testing accuracy: {metrics['test_accuracy']:.1%} "
            f"on {metrics['test_images']} images."
        )
        st.rerun()


def main() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>NeuroVision</h1>
          <p>Brain MRI image classification, model evaluation, and transparent reporting</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="notice"><b>Research use only.</b> This prototype is not a medical '
        'device and does not provide a diagnosis. Never use its output to make clinical '
        'decisions. A qualified clinician must review the scan.</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    with st.sidebar:
        st.header("Analyze a scan")
        upload = st.file_uploader(
            "Upload one 2D MRI slice",
            type=["jpg", "jpeg", "png"],
            help="Single 2D image only; DICOM studies and 3D volumes are not supported.",
        )
        show_explanation = st.checkbox("Show occlusion explanation", value=True)

    try:
        classifier, segmenter = get_models()
    except RuntimeError as error:
        classifier, segmenter = None, None
        st.error(f"Could not load a saved model: {error}")
    evaluation = load_evaluation()

    if upload is None:
        if classifier is None:
            render_training_panel()
        else:
            st.subheader("Research workflow")
            st.write("The classifier is ready. Upload a 2D MRI slice to view its model output.")
            if evaluation:
                st.metric(
                    "Held-out Testing accuracy (dataset-level)",
                    f"{evaluation.get('test_accuracy', 0):.1%}",
                )
        with st.expander("Why is tumor segmentation not shown?"):
            st.write(
                "The supplied folders label complete images by category; they do not label "
                "tumor pixels. Segmentation requires expert-annotated MRI/mask pairs. "
                "This app will not draw a fabricated tumor boundary."
            )
        return

    try:
        image = Image.open(upload).convert("RGB")
        image.load()
    except (OSError, ValueError) as error:
        st.error(f"Could not read the uploaded image: {error}")
        return

    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.subheader("Uploaded MRI slice")
        st.image(image, use_container_width=True)
        st.caption(f"{upload.name} · {image.width} × {image.height} px · RGB preview")

    predicted_class = None
    model_score = None
    class_scores = None
    area_percent = None
    mask = None
    with right:
        st.subheader("Research output")
        if classifier is None:
            render_training_panel()
        else:
            try:
                predicted_class, model_score, class_scores = predict_class(classifier, image)
                st.metric("Predicted image category (not a diagnosis)", predicted_class)
                st.metric("Top-class softmax score (uncalibrated)", f"{model_score:.1%}")
                score_frame = {
                    "Class": list(class_scores.keys()),
                    "Uncalibrated softmax score": list(class_scores.values()),
                }
                st.bar_chart(
                    score_frame,
                    x="Class",
                    y="Uncalibrated softmax score",
                    horizontal=True,
                )
            except (ValueError, RuntimeError, OSError) as error:
                st.error(f"Classification failed: {error}")

        if segmenter is None:
            with st.expander("Why is tumor segmentation not shown?"):
                st.write(
                    "The available data labels whole images, not tumor pixels. A segmentation "
                    "model cannot be trained or verified without expert-annotated MRI/mask pairs."
                )
        else:
            try:
                mask = predict_mask(segmenter, image)
                area_percent = float(mask.mean() * 100)
                st.metric("Predicted mask area", f"{area_percent:.2f}% of 2D pixels")
                st.image(
                    make_overlay(image, mask),
                    caption="Model-generated mask overlay (not a verified contour)",
                    use_container_width=True,
                )
                st.caption("Pixel fraction only; not a physical volume or validated tumor burden.")
            except (ValueError, RuntimeError, OSError) as error:
                st.error(f"Segmentation failed: {error}")
                mask = None

    if predicted_class is not None and evaluation:
        with st.expander("Held-out Testing evaluation"):
            metric_columns = st.columns(3)
            metric_columns[0].metric("Test accuracy", f"{evaluation.get('test_accuracy', 0):.1%}")
            macro = evaluation.get("classification_report", {}).get("macro avg", {})
            metric_columns[1].metric("Macro F1", f"{macro.get('f1-score', 0):.1%}")
            metric_columns[2].metric("Test images", evaluation.get("test_images", "—"))
            class_metrics = evaluation.get("classification_report", {})
            class_rows = [
                {
                    "Class": name,
                    "Precision": class_metrics.get(name, {}).get("precision", 0),
                    "Recall": class_metrics.get(name, {}).get("recall", 0),
                    "F1": class_metrics.get(name, {}).get("f1-score", 0),
                    "Support": class_metrics.get(name, {}).get("support", 0),
                }
                for name in evaluation.get("class_names", [])
            ]
            if class_rows:
                st.dataframe(class_rows, hide_index=True, use_container_width=True)
            matrix = evaluation.get("confusion_matrix")
            class_names = evaluation.get("class_names", [])
            if matrix and class_names:
                st.caption("Confusion matrix: rows are actual classes; columns are predicted classes.")
                matrix_rows = [
                    {
                        "Actual class": class_names[index],
                        **{
                            name: value
                            for name, value in zip(class_names, row)
                        },
                    }
                    for index, row in enumerate(matrix)
                    if index < len(class_names)
                ]
                st.dataframe(matrix_rows, hide_index=True, use_container_width=True)
            st.caption(
                "Dataset-level results do not describe the accuracy of this scan. Patient-level "
                "separation cannot be verified because the dataset has no patient identifiers."
            )

    if classifier is not None and predicted_class is not None and show_explanation:
        with st.expander("Model explanation (occlusion sensitivity)"):
            try:
                explanation = compute_occlusion_map(classifier, image)
                figure, axis = plt.subplots(figsize=(6, 5))
                axis.imshow(image.resize((224, 224)))
                axis.imshow(explanation, cmap="magma", alpha=0.48)
                axis.axis("off")
                axis.set_title("Regions influencing the top-class score")
                st.pyplot(figure, clear_figure=True)
                plt.close(figure)
                st.caption(
                    "This approximates score sensitivity. Highlighted regions are not proof "
                    "of tumor location."
                )
            except (ValueError, RuntimeError, OSError) as error:
                st.error(f"Could not calculate the explanation: {error}")

    st.divider()
    st.subheader("Download assessment")
    if predicted_class is None or class_scores is None or model_score is None:
        st.info("A scan-specific report is available after the trained classifier produces an output.")
    else:
        overlay = make_overlay(image, mask) if mask is not None else None
        report = build_report(
            upload.name,
            predicted_class,
            model_score,
            class_scores,
            area_percent,
            evaluation,
            image,
            overlay,
        )
        st.download_button(
            "Download detailed research assessment (PDF)",
            data=report,
            file_name="brain_mri_research_assessment.pdf",
            mime="application/pdf",
        )

    with st.expander("Scope and limitations"):
        st.markdown(
            """
            - **Supported image labels:** glioma, meningioma, no tumor, and pituitary.
            - **Classification:** one label per uploaded 2D slice, not a whole-study diagnosis.
            - **Segmentation:** requires a separately trained model and expert pixel masks.
            - **Generalization:** scanner/site performance must be evaluated on independent,
              patient-separated external data.
            - **Privacy:** do not upload identifiable or sensitive scans to a public deployment.
            """
        )


if __name__ == "__main__":
    main()
