
"""
TASK 9: MODEL EVALUATION AND ERROR ANALYSIS UTILITIES
Hindi News Topic Classification
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    classification_report
)


def compute_classification_metrics(
    y_true,
    y_pred,
    y_proba=None,
    classes=None,
    training_seconds=np.nan,
    inference_seconds=np.nan
):

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),
        "training_seconds": float(training_seconds),
        "inference_seconds": float(inference_seconds)
    }

    if y_proba is not None:

        try:

            if classes is None:
                labels = np.unique(y_true)
            else:
                labels = np.arange(len(classes))

            metrics["roc_auc_macro_ovr"] = float(
                roc_auc_score(
                    y_true,
                    y_proba,
                    labels=labels,
                    multi_class="ovr",
                    average="macro"
                )
            )

        except (ValueError, IndexError):
            metrics["roc_auc_macro_ovr"] = np.nan

    else:
        metrics["roc_auc_macro_ovr"] = np.nan

    return metrics


def save_confusion_matrix_plot(
    y_true,
    y_pred,
    classes,
    title,
    output_path
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(classes))
    )

    fig, ax = plt.subplots(figsize=(13, 10))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        values_format="d"
    )

    ax.set_title(title)
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return cm


def build_error_analysis_dataframe(
    y_true,
    y_pred,
    classes,
    y_proba=None,
    texts=None
):

    rows = []

    for idx in range(len(y_true)):

        actual_id = int(y_true[idx])
        pred_id = int(y_pred[idx])

        if actual_id == pred_id:
            continue

        row = {
            "test_index": idx,
            "actual_label": str(classes[actual_id]),
            "predicted_label": str(classes[pred_id])
        }

        if y_proba is not None:
            row["predicted_confidence"] = float(y_proba[idx, pred_id])
            row["actual_class_probability"] = float(y_proba[idx, actual_id])

        if texts is not None:
            raw_text = str(texts[idx])
            row["text_length_chars"] = len(raw_text)
            row["text_length_words"] = len(raw_text.split())
            row["text_preview"] = raw_text[:220].replace("\n", " ")
            row["full_text"] = raw_text

        rows.append(row)

    df = pd.DataFrame(rows)

    if not df.empty and "predicted_confidence" in df.columns:
        df = df.sort_values(
            by="predicted_confidence",
            ascending=False
        ).reset_index(drop=True)

    return df


def format_classification_report(
    y_true,
    y_pred,
    classes
):

    return classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(classes)),
        target_names=classes,
        zero_division=0
    )
