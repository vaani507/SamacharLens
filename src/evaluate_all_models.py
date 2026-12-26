
"""
TASK 9: PERFORMANCE EVALUATION, COMPARATIVE ANALYSIS & ERROR ANALYSIS
Hindi News Topic Classification

Evaluates all Traditional ML models and Scratch NumPy DNN variants
on the exact same independent test dataset:
- Traditional ML (Task 4: KNN, Decision Tree, Random Forest, Naive Bayes)
- Additional ML Baselines (Logistic Regression, Linear/RBF SVM)
- DNN Optimizer Variants (Mini-Batch GD, Momentum, RMSProp, Adam)
- DNN Baseline (Task 5), Tuned (Task 7), and Regularized (Task 8)

Generates:
- Consolidated comparison tables (including Section 5 suggested format)
- Mandatory ML vs DNN performance comparison plots
- Confusion matrix, per-class F1, ROC-AUC, and training time plots
- Detailed error analysis with actual misclassified Hindi news articles
"""

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import f1_score

from src.dnn import NumpyDNN
from src.optimizers import (
    MiniBatchGD,
    Momentum,
    RMSProp,
    Adam
)
from src.evaluation import (
    compute_classification_metrics,
    save_confusion_matrix_plot,
    build_error_analysis_dataframe,
    format_classification_report
)

warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parent

FEATURE_DIR = ROOT / "notebook" / "data" / "features"
PROCESSED_DIR = ROOT / "data" / "processed"

ML_RESULT_DIR = ROOT / "results" / "traditional_ml"
DNN_RESULT_DIR = ROOT / "results" / "dnn"
TUNING_RESULT_DIR = ROOT / "results" / "hyperparameter_tuning"
REG_RESULT_DIR = ROOT / "results" / "regularization"

RESULT_DIR = ROOT / "results" / "comparative_analysis"
PLOT_DIR = RESULT_DIR / "plots"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def load_datasets():

    print("\nLoading feature matrices, labels, and test articles...")

    X_train = np.load(FEATURE_DIR / "X_train_svd.npy")
    X_val = np.load(FEATURE_DIR / "X_val_svd.npy")
    X_test = np.load(FEATURE_DIR / "X_test_svd.npy")

    y_train_str = pd.read_csv(
        FEATURE_DIR / "y_train.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    y_val_str = pd.read_csv(
        FEATURE_DIR / "y_val.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    y_test_str = pd.read_csv(
        FEATURE_DIR / "y_test.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    classes = np.unique(y_train_str)

    label_to_id = {
        label: index
        for index, label in enumerate(classes)
    }

    y_train = np.array([label_to_id[l] for l in y_train_str])
    y_val = np.array([label_to_id[l] for l in y_val_str])
    y_test = np.array([label_to_id[l] for l in y_test_str])

    test_clean_path = PROCESSED_DIR / "test_clean.csv"

    if not test_clean_path.exists():
        raise FileNotFoundError(
            f"Missing processed test dataset: {test_clean_path}"
        )

    test_df = pd.read_csv(test_clean_path)

    if len(test_df) != len(y_test_str) or not (
        test_df["category"].astype(str).to_numpy() == y_test_str
    ).all():
        raise ValueError(
            "test_clean.csv rows do not align with y_test.csv."
        )

    test_texts = test_df["text"].astype(str).to_numpy()
    print("Loaded aligned test_clean.csv for error analysis.")

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        classes,
        label_to_id,
        test_texts
    )


def one_hot_encode(y, number_of_classes):

    Y = np.zeros(
        (number_of_classes, len(y)),
        dtype=np.float64
    )

    Y[y, np.arange(len(y))] = 1

    return Y


def collect_task4_ml_results():

    csv_path = ML_RESULT_DIR / "traditional_ml_comparison.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing Task 4 comparison CSV: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    rows = []

    for model_name in [
        "KNN",
        "DecisionTree",
        "RandomForest",
        "NaiveBayes"
    ]:

        subset = df[df["model"] == model_name]

        if subset.empty:
            continue

        best_row = subset.sort_values(
            by="validation_macro_f1",
            ascending=False
        ).iloc[0]

        display_name = {
            "KNN": "KNN",
            "DecisionTree": "Decision Tree",
            "RandomForest": "Random Forest",
            "NaiveBayes": "Naive Bayes"
        }[model_name]

        rows.append({
            "model": f"{display_name} ({best_row['representation']})",
            "family": "Traditional ML",
            "features": best_row["representation"],
            "accuracy": float(best_row["test_accuracy"]),
            "precision_macro": float(best_row["test_precision_macro"]),
            "recall_macro": float(best_row["test_recall_macro"]),
            "f1_macro": float(best_row["test_macro_f1"]),
            "f1_weighted": float(best_row["test_weighted_f1"]),
            "roc_auc_macro_ovr": float(best_row["test_roc_auc_macro_ovr"]),
            "training_seconds": float(best_row["training_seconds"]),
            "inference_seconds": float(best_row["inference_seconds"])
        })

    return rows


def train_additional_ml_models(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    classes
):

    print("\n" + "=" * 65)
    print("TRAINING ADDITIONAL ML BASELINES (LOGISTIC REGRESSION & SVM)")
    print("=" * 65)

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED
    )

    specs = {
        "Logistic Regression (SVD)": (
            LogisticRegression(
                max_iter=1000,
                random_state=SEED
            ),
            {
                "C": [0.1, 1.0, 10.0],
                "class_weight": [None, "balanced"]
            }
        ),
        "SVM (SVD)": (
            SVC(
                probability=True,
                random_state=SEED
            ),
            {
                "C": [0.5, 1.0, 5.0],
                "kernel": ["linear", "rbf"],
                "class_weight": [None, "balanced"]
            }
        )
    }

    rows = []
    best_extra = None

    for name, (base_model, param_grid) in specs.items():

        print(f"\nTuning {name}...")

        grid = GridSearchCV(
            estimator=clone(base_model),
            param_grid=param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True
        )

        start_train = time.perf_counter()
        grid.fit(X_train, y_train)
        train_time = time.perf_counter() - start_train

        best_est = grid.best_estimator_

        val_pred = best_est.predict(X_val)
        val_f1 = f1_score(
            y_val,
            val_pred,
            average="macro",
            zero_division=0
        )

        start_inf = time.perf_counter()
        test_pred = best_est.predict(X_test)
        test_proba = best_est.predict_proba(X_test)
        inf_time = time.perf_counter() - start_inf

        metrics = compute_classification_metrics(
            y_true=y_test,
            y_pred=test_pred,
            y_proba=test_proba,
            classes=classes,
            training_seconds=train_time,
            inference_seconds=inf_time
        )

        print(
            f"  Best Params: {grid.best_params_} | "
            f"Val Macro-F1: {val_f1:.4f} | "
            f"Test Acc: {metrics['accuracy']:.4f} | "
            f"Test Macro-F1: {metrics['f1_macro']:.4f}"
        )

        row = {
            "model": name,
            "family": "Traditional ML",
            "features": "SVD-300",
            **metrics
        }
        rows.append(row)

        if best_extra is None or metrics["f1_macro"] > best_extra["f1_macro"]:
            best_extra = {
                "name": name,
                "f1_macro": metrics["f1_macro"],
                "y_pred": test_pred,
                "y_proba": test_proba
            }

    return rows, best_extra


def evaluate_task6_optimizers_on_test(
    X_train,
    Y_train,
    X_test,
    y_test,
    classes
):

    print("\n" + "=" * 65)
    print("EVALUATING TASK 6 DNN OPTIMIZERS ON TEST SET")
    print("=" * 65)

    X_train_T = X_train.T
    X_test_T = X_test.T

    number_of_features = X_train_T.shape[0]
    number_of_classes = len(classes)

    epochs = 30
    mini_batch_size = 32
    architecture = [number_of_features, 128, 64, number_of_classes]

    reference_model = NumpyDNN(
        layer_dims=architecture,
        activation="relu",
        initialization="he",
        learning_rate=0.01,
        seed=SEED
    )

    rng = np.random.default_rng(SEED)
    epoch_permutations = [
        rng.permutation(X_train_T.shape[1])
        for _ in range(epochs)
    ]

    configs = [
        ("DNN - Mini-Batch GD", MiniBatchGD, 0.01, mini_batch_size),
        ("DNN - Momentum", Momentum, 0.01, mini_batch_size),
        ("DNN - RMSProp", RMSProp, 0.001, mini_batch_size),
        ("DNN - Adam", Adam, 0.001, mini_batch_size)
    ]

    rows = []

    for label, opt_cls, lr, bs in configs:

        model = NumpyDNN(
            layer_dims=architecture,
            activation="relu",
            initialization="he",
            learning_rate=lr,
            seed=SEED
        )

        for l in range(1, model.L + 1):
            model.W[l] = reference_model.W[l].copy()
            model.b[l] = reference_model.b[l].copy()

        optimizer = opt_cls(learning_rate=lr)
        m = X_train_T.shape[1]
        update_count = 0

        start_train = time.perf_counter()

        for epoch in range(epochs):

            perm = epoch_permutations[epoch]
            X_ep = X_train_T[:, perm]
            Y_ep = Y_train[:, perm]

            for start in range(0, m, bs):

                end = min(start + bs, m)
                X_b = X_ep[:, start:end]
                Y_b = Y_ep[:, start:end]

                AL, cache = model.forward_propagation(
                    X_b,
                    training=False
                )
                grads = model.backward_propagation(
                    X_b,
                    Y_b,
                    AL,
                    cache
                )
                update_count += 1
                optimizer.update(model, grads, update_count)

        train_time = time.perf_counter() - start_train

        start_inf = time.perf_counter()
        test_proba_T = model.predict_proba(X_test_T)
        test_pred = np.argmax(test_proba_T, axis=0)
        inf_time = time.perf_counter() - start_inf

        metrics = compute_classification_metrics(
            y_true=y_test,
            y_pred=test_pred,
            y_proba=test_proba_T.T,
            classes=classes,
            training_seconds=train_time,
            inference_seconds=inf_time
        )

        print(
            f"  {label:20s} | Test Acc: {metrics['accuracy']:.4f} | "
            f"Macro-F1: {metrics['f1_macro']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc_macro_ovr']:.4f}"
        )

        rows.append({
            "model": label,
            "family": "Scratch DNN",
            "features": "SVD-300",
            **metrics
        })

    return rows


def load_and_evaluate_saved_dnn(
    label,
    params_path,
    meta_path,
    metrics_csv_path,
    X_test,
    y_test,
    classes
):

    if not params_path.exists():
        raise FileNotFoundError(f"Missing saved DNN parameters: {params_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing saved DNN metadata: {meta_path}")
    if not metrics_csv_path.exists():
        raise FileNotFoundError(f"Missing saved DNN metrics: {metrics_csv_path}")

    meta = joblib.load(meta_path)
    params = np.load(params_path)

    if "config" in meta:
        activation = meta["config"]["activation"]
        initialization = meta["config"]["initialization"]
        lr = meta["config"]["learning_rate"]
    elif "base_config" in meta:
        activation = meta["base_config"]["activation"]
        initialization = meta["base_config"]["initialization"]
        lr = meta["base_config"]["learning_rate"]
    else:
        activation = meta["activation"]
        initialization = meta["initialization"]
        lr = meta["learning_rate"]

    model = NumpyDNN(
        layer_dims=meta["layer_dims"],
        activation=activation,
        initialization=initialization,
        learning_rate=lr,
        seed=SEED
    )

    for l in range(1, model.L + 1):
        model.W[l] = params[f"W{l}"]
        model.b[l] = params[f"b{l}"]

    train_seconds = float(
        pd.read_csv(metrics_csv_path)["training_seconds"].iloc[0]
    )

    X_test_T = X_test.T

    start_inf = time.perf_counter()
    test_proba_T = model.predict_proba(X_test_T)
    test_pred = np.argmax(test_proba_T, axis=0)
    inf_time = time.perf_counter() - start_inf

    metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=test_pred,
        y_proba=test_proba_T.T,
        classes=classes,
        training_seconds=train_seconds,
        inference_seconds=inf_time
    )

    row = {
        "model": label,
        "family": "Scratch DNN",
        "features": "SVD-300",
        **metrics
    }

    return row, test_pred, test_proba_T.T


def plot_class_distribution(
    y_train,
    y_val,
    y_test,
    classes
):

    train_counts = np.bincount(y_train, minlength=len(classes))
    val_counts = np.bincount(y_val, minlength=len(classes))
    test_counts = np.bincount(y_test, minlength=len(classes))
    total_counts = train_counts + val_counts + test_counts

    order = np.argsort(-total_counts)
    ordered_classes = classes[order]

    x = np.arange(len(classes))

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.bar(
        x,
        train_counts[order],
        label="Train (2,939)"
    )
    ax.bar(
        x,
        val_counts[order],
        bottom=train_counts[order],
        label="Validation (519)"
    )
    ax.bar(
        x,
        test_counts[order],
        bottom=train_counts[order] + val_counts[order],
        label="Test (864)"
    )

    ax.set_title("Class Distribution Across Train / Validation / Test Splits")
    ax.set_xticks(x)
    ax.set_xticklabels(ordered_classes, rotation=35, ha="right")
    ax.set_ylabel("Number of Articles")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "class_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_ml_vs_dnn(comparison_df):

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    models = comparison_df["model"].tolist()
    x = np.arange(len(models))
    width = 0.27

    axes[0].bar(
        x - width,
        comparison_df["accuracy"],
        width=width,
        label="Accuracy"
    )
    axes[0].bar(
        x,
        comparison_df["f1_macro"],
        width=width,
        label="Macro F1"
    )
    axes[0].bar(
        x + width,
        comparison_df["f1_weighted"],
        width=width,
        label="Weighted F1"
    )
    axes[0].set_title("ML vs. DNN Performance Comparison (Independent Test Set)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=32, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Score")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    colors = [
        "#2b6cb0" if fam == "Traditional ML" else "#dd6b20"
        for fam in comparison_df["family"]
    ]

    axes[1].bar(
        x,
        comparison_df["training_seconds"],
        color=colors
    )
    axes[1].set_title("Training Time Comparison (Blue = ML, Orange = Scratch DNN)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=32, ha="right")
    axes[1].set_ylabel("Training Time (seconds)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "ml_vs_dnn_performance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_roc_auc_comparison(comparison_df):

    valid = comparison_df.dropna(subset=["roc_auc_macro_ovr"]).copy()

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = [
        "#2b6cb0" if fam == "Traditional ML" else "#dd6b20"
        for fam in valid["family"]
    ]

    ax.barh(
        valid["model"],
        valid["roc_auc_macro_ovr"],
        color=colors
    )
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Macro ROC-AUC (One-vs-Rest)")
    ax.set_title("ROC-AUC Comparison Across ML and DNN Models")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "roc_auc_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_per_class_f1(
    y_test,
    best_dnn_pred,
    best_ml_pred,
    best_dnn_name,
    best_ml_name,
    classes
):

    dnn_f1 = f1_score(
        y_test,
        best_dnn_pred,
        labels=np.arange(len(classes)),
        average=None,
        zero_division=0
    )

    ml_f1 = f1_score(
        y_test,
        best_ml_pred,
        labels=np.arange(len(classes)),
        average=None,
        zero_division=0
    )

    x = np.arange(len(classes))
    width = 0.38

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bar(
        x - width / 2,
        ml_f1,
        width=width,
        label=best_ml_name
    )
    ax.bar(
        x + width / 2,
        dnn_f1,
        width=width,
        label=best_dnn_name
    )

    ax.set_title("Per-Class F1-Score: Best ML vs. Best Scratch DNN (14 Categories)")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-Score")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "best_ml_vs_best_dnn_per_class_f1.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def run_evaluation():

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        classes,
        _,
        test_texts
    ) = load_datasets()

    number_of_classes = len(classes)
    Y_train = one_hot_encode(y_train, number_of_classes)

    # 1. Task 4 ML results
    task4_rows = collect_task4_ml_results()

    # 2. Additional ML baselines (Logistic Regression & SVM)
    extra_ml_rows, best_extra_ml = train_additional_ml_models(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        classes=classes
    )

    # 3. Task 6 DNN Optimizers on Test Set
    opt_rows = evaluate_task6_optimizers_on_test(
        X_train=X_train,
        Y_train=Y_train,
        X_test=X_test,
        y_test=y_test,
        classes=classes
    )

    # 4. Saved DNN models (Task 5 Baseline, Task 7 Tuned, Task 8 Regularized)
    print("\n" + "=" * 65)
    print("EVALUATING SAVED DNN MODELS ON TEST SET")
    print("=" * 65)

    baseline_row, baseline_pred, baseline_proba = load_and_evaluate_saved_dnn(
        label="DNN - Baseline (Task 5)",
        params_path=DNN_RESULT_DIR / "dnn_parameters.npz",
        meta_path=DNN_RESULT_DIR / "dnn_metadata.joblib",
        metrics_csv_path=DNN_RESULT_DIR / "dnn_metrics.csv",
        X_test=X_test,
        y_test=y_test,
        classes=classes
    )

    tuned_row, tuned_pred, tuned_proba = load_and_evaluate_saved_dnn(
        label="DNN - Best Tuned (Task 7)",
        params_path=TUNING_RESULT_DIR / "best_tuned_dnn_parameters.npz",
        meta_path=TUNING_RESULT_DIR / "best_tuned_dnn_metadata.joblib",
        metrics_csv_path=TUNING_RESULT_DIR / "best_tuned_dnn_metrics.csv",
        X_test=X_test,
        y_test=y_test,
        classes=classes
    )

    reg_row, reg_pred, reg_proba = load_and_evaluate_saved_dnn(
        label="DNN - Best Regularized (Task 8)",
        params_path=REG_RESULT_DIR / "best_regularized_dnn_parameters.npz",
        meta_path=REG_RESULT_DIR / "best_regularized_dnn_metadata.joblib",
        metrics_csv_path=REG_RESULT_DIR / "best_regularized_dnn_metrics.csv",
        X_test=X_test,
        y_test=y_test,
        classes=classes
    )

    all_rows = (
        task4_rows
        + extra_ml_rows
        + opt_rows
        + [baseline_row, tuned_row, reg_row]
    )

    comparison_df = pd.DataFrame(all_rows)
    comparison_df.to_csv(
        RESULT_DIR / "all_models_test_comparison.csv",
        index=False
    )

    # Suggested Section 5 reporting format table
    suggested_cols = [
        "model",
        "accuracy",
        "f1_macro",
        "training_seconds",
        "inference_seconds"
    ]
    suggested_df = comparison_df[suggested_cols].rename(
        columns={
            "model": "Model",
            "accuracy": "Accuracy",
            "f1_macro": "Macro F1",
            "training_seconds": "Training time (s)",
            "inference_seconds": "Inference time (s)"
        }
    )
    suggested_df.to_csv(
        RESULT_DIR / "suggested_format_comparison.csv",
        index=False
    )

    # Select best overall DNN on Test Macro-F1 for confusion matrix & error analysis
    dnn_candidates = [
        ("DNN - Best Tuned (Task 7)", tuned_row, tuned_pred, tuned_proba),
        ("DNN - Best Regularized (Task 8)", reg_row, reg_pred, reg_proba),
        ("DNN - Baseline (Task 5)", baseline_row, baseline_pred, baseline_proba)
    ]
    best_dnn_name, best_dnn_row, best_dnn_pred, best_dnn_proba = max(
        dnn_candidates,
        key=lambda item: (item[1]["f1_macro"], item[1]["accuracy"])
    )

    # Plots
    plot_class_distribution(y_train, y_val, y_test, classes)
    plot_ml_vs_dnn(comparison_df)
    plot_roc_auc_comparison(comparison_df)

    save_confusion_matrix_plot(
        y_true=y_test,
        y_pred=best_dnn_pred,
        classes=classes,
        title=f"Test Confusion Matrix - {best_dnn_name}",
        output_path=PLOT_DIR / "best_dnn_confusion_matrix.png"
    )

    if best_extra_ml is not None:
        plot_per_class_f1(
            y_test=y_test,
            best_dnn_pred=best_dnn_pred,
            best_ml_pred=best_extra_ml["y_pred"],
            best_dnn_name=best_dnn_name,
            best_ml_name=best_extra_ml["name"],
            classes=classes
        )

    # Classification reports
    report_dnn = format_classification_report(
        y_test,
        best_dnn_pred,
        classes
    )

    with open(
        RESULT_DIR / "best_dnn_classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(f"Model: {best_dnn_name}\n\n")
        file.write(report_dnn)

    # Detailed Error Analysis
    error_df = build_error_analysis_dataframe(
        y_true=y_test,
        y_pred=best_dnn_pred,
        classes=classes,
        y_proba=best_dnn_proba,
        texts=test_texts
    )

    error_df.to_csv(
        RESULT_DIR / "best_dnn_error_analysis.csv",
        index=False,
        encoding="utf-8-sig"
    )

    confusion_pairs = (
        error_df.groupby(["actual_label", "predicted_label"])
        .size()
        .reset_index(name="count")
        .sort_values(by="count", ascending=False)
        .reset_index(drop=True)
    )

    confusion_pairs.to_csv(
        RESULT_DIR / "confusion_pairs_summary.csv",
        index=False
    )

    total_test = len(y_test)
    total_errors = len(error_df)

    with open(
        RESULT_DIR / "error_analysis_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(f"ERROR ANALYSIS SUMMARY - {best_dnn_name}\n")
        file.write("=" * 65 + "\n")
        file.write(
            f"Total Test Samples: {total_test} | "
            f"Misclassified: {total_errors} "
            f"({100.0 * total_errors / total_test:.2f}%)\n\n"
        )
        file.write("Top 15 Misclassification Pairs (Actual -> Predicted):\n")
        file.write(confusion_pairs.head(15).to_string(index=False))
        file.write("\n\nSample High-Confidence Misclassified Articles:\n")

        for _, row in error_df.head(10).iterrows():
            file.write(
                f"\n[Index {row['test_index']}] "
                f"Actual: {row['actual_label']} | "
                f"Predicted: {row['predicted_label']} "
                f"(p={row.get('predicted_confidence', 0.0):.3f})\n"
                f"Text: {row.get('text_preview', '')}\n"
            )

    print("\n" + "=" * 65)
    print("TASK 9 COMPARATIVE EVALUATION & ERROR ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nAll Models Test Comparison:\n")
    print(suggested_df.to_string(index=False))

    print(
        f"\nError Analysis ({best_dnn_name}): "
        f"{total_errors}/{total_test} misclassified samples."
    )
    print("\nTop 10 Confusion Pairs:")
    print(confusion_pairs.head(10).to_string(index=False))

    print("\nResults saved in:", RESULT_DIR)
    print("Plots saved in:", PLOT_DIR)


if __name__ == "__main__":

    run_evaluation()
