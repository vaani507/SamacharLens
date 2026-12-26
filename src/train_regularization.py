
"""
TASK 8: REGULARIZATION AND GENERALIZATION FROM SCRATCH
Hindi News Topic Classification

Implements and investigates from scratch (pure NumPy):
1. L1 regularization
2. L2 regularization
3. Inverted dropout
4. Early stopping
5. Combined regularization
6. Overfitting vs. Good Fit vs. Underfitting analysis

Uses the best tuned DNN configuration from Task 7.
Selection: Best validation Macro-F1 (tie-broken by lowest validation loss).
Graphs saved directly without opening windows.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.dnn import NumpyDNN
from src.optimizers import (
    MiniBatchGD,
    Momentum,
    RMSProp,
    Adam
)


ROOT = Path(__file__).resolve().parent

FEATURE_DIR = ROOT / "notebook" / "data" / "features"
TUNING_DIR = ROOT / "results" / "hyperparameter_tuning"

RESULT_DIR = ROOT / "results" / "regularization"
PLOT_DIR = RESULT_DIR / "plots"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def load_data():

    print("\nLoading feature matrices and labels...")

    required_files = [
        "X_train_svd.npy",
        "X_val_svd.npy",
        "X_test_svd.npy",
        "y_train.csv",
        "y_val.csv",
        "y_test.csv"
    ]

    for filename in required_files:

        path = FEATURE_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing file: {path}"
            )

    X_train = np.load(FEATURE_DIR / "X_train_svd.npy")
    X_val = np.load(FEATURE_DIR / "X_val_svd.npy")
    X_test = np.load(FEATURE_DIR / "X_test_svd.npy")

    y_train = pd.read_csv(
        FEATURE_DIR / "y_train.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    y_val = pd.read_csv(
        FEATURE_DIR / "y_val.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    y_test = pd.read_csv(
        FEATURE_DIR / "y_test.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    assert X_train.shape[0] == len(y_train)
    assert X_val.shape[0] == len(y_val)
    assert X_test.shape[0] == len(y_test)

    classes = np.unique(y_train)

    label_to_id = {
        label: index
        for index, label in enumerate(classes)
    }

    unseen = (
        set(y_val) | set(y_test)
    ) - set(classes)

    if unseen:
        raise ValueError(
            f"Unseen classes found: {unseen}"
        )

    y_train_ids = np.array([
        label_to_id[label] for label in y_train
    ])

    y_val_ids = np.array([
        label_to_id[label] for label in y_val
    ])

    y_test_ids = np.array([
        label_to_id[label] for label in y_test
    ])

    # DNN convention: (features, examples)
    X_train = X_train.T
    X_val = X_val.T
    X_test = X_test.T

    print("\nDNN input shapes:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)
    print("Number of classes:", len(classes))

    return (
        X_train,
        X_val,
        X_test,
        y_train_ids,
        y_val_ids,
        y_test_ids,
        classes,
        label_to_id
    )


def one_hot_encode(y, number_of_classes):

    m = len(y)

    Y = np.zeros(
        (number_of_classes, m),
        dtype=np.float64
    )

    Y[y, np.arange(m)] = 1

    return Y


def load_base_config():

    config_path = TUNING_DIR / "best_hyperparameters.json"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing Task 7 configuration: {config_path}. "
            "Run train_hyperparameter_tuning.py first."
        )

    with open(config_path, "r", encoding="utf-8") as file:
        saved = json.load(file)

    return saved["config"]


def build_optimizer(
    optimizer_name,
    learning_rate,
    momentum_beta=0.9
):

    if optimizer_name == "Mini-Batch GD":

        return MiniBatchGD(
            learning_rate=learning_rate
        )

    elif optimizer_name == "Momentum":

        return Momentum(
            learning_rate=learning_rate,
            beta=momentum_beta
        )

    elif optimizer_name == "RMSProp":

        return RMSProp(
            learning_rate=learning_rate
        )

    elif optimizer_name == "Adam":

        return Adam(
            learning_rate=learning_rate
        )

    else:

        raise ValueError(
            f"Unsupported optimizer: {optimizer_name}"
        )


def evaluate_split(
    model,
    X,
    y_true,
    number_of_classes
):

    start_time = time.perf_counter()

    probabilities = model.predict_proba(X)
    predictions = np.argmax(
        probabilities,
        axis=0
    )

    inference_time = time.perf_counter() - start_time

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_true,
        predictions,
        average="weighted",
        zero_division=0
    )

    try:

        roc_auc = roc_auc_score(
            y_true,
            probabilities.T,
            labels=np.arange(number_of_classes),
            multi_class="ovr",
            average="macro"
        )

    except ValueError:

        roc_auc = np.nan

    return {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "roc_auc_macro_ovr": roc_auc,
        "inference_seconds": inference_time
    }


def train_regularized_model(
    name,
    base_config,
    X_train,
    Y_train,
    y_train,
    X_val,
    Y_val,
    y_val,
    X_test,
    y_test,
    number_of_classes,
    l1_lambda=0.0,
    l2_lambda=0.0,
    dropout_rate=0.0,
    early_stopping=False,
    patience=8,
    min_delta=1e-4,
    seed=SEED
):

    number_of_features = X_train.shape[0]

    hidden_layers = [
        base_config["neurons_per_layer"]
        for _ in range(base_config["num_hidden_layers"])
    ]

    layer_dims = (
        [number_of_features]
        + hidden_layers
        + [number_of_classes]
    )

    model = NumpyDNN(
        layer_dims=layer_dims,
        activation=base_config["activation"],
        initialization=base_config["initialization"],
        learning_rate=base_config["learning_rate"],
        l1_lambda=l1_lambda,
        l2_lambda=l2_lambda,
        dropout_rate=dropout_rate,
        seed=seed
    )

    optimizer = build_optimizer(
        optimizer_name=base_config["optimizer"],
        learning_rate=base_config["learning_rate"],
        momentum_beta=base_config.get("momentum_beta", 0.9)
    )

    print("\n" + "-" * 65)
    print(
        f"Experiment: {name} | "
        f"L1={l1_lambda}, L2={l2_lambda}, "
        f"Dropout={dropout_rate}, EarlyStopping={early_stopping}"
    )
    print("-" * 65)

    start_time = time.perf_counter()

    history = model.fit(
        X_train=X_train,
        Y_train=Y_train,
        X_val=X_val,
        Y_val=Y_val,
        epochs=base_config["epochs"],
        batch_size=base_config["batch_size"],
        shuffle=True,
        verbose=False,
        optimizer=optimizer,
        early_stopping=early_stopping,
        patience=patience,
        min_delta=min_delta,
        restore_best_weights=True
    )

    training_time = time.perf_counter() - start_time

    # Evaluate final / restored model on Train, Val, Test
    train_probs = model.predict_proba(X_train)
    val_probs = model.predict_proba(X_val)

    final_train_loss = model.compute_loss(
        train_probs,
        Y_train
    )
    final_val_loss = model.compute_loss(
        val_probs,
        Y_val
    )

    train_eval = evaluate_split(
        model,
        X_train,
        y_train,
        number_of_classes
    )
    val_eval = evaluate_split(
        model,
        X_val,
        y_val,
        number_of_classes
    )
    test_eval = evaluate_split(
        model,
        X_test,
        y_test,
        number_of_classes
    )

    best_epoch = model.best_epoch_ if early_stopping else len(history["val_loss"])
    stopped_epoch = model.stopped_epoch_ if early_stopping else len(history["val_loss"])

    if not early_stopping:
        best_epoch = int(np.argmin(history["val_loss"])) + 1

    generalization_gap_acc = (
        train_eval["accuracy"] - val_eval["accuracy"]
    )
    generalization_gap_loss = (
        final_val_loss - final_train_loss
    )

    metrics = {
        "experiment": name,
        "architecture": str(layer_dims),
        "l1_lambda": l1_lambda,
        "l2_lambda": l2_lambda,
        "dropout_rate": dropout_rate,
        "early_stopping": early_stopping,
        "patience": patience if early_stopping else 0,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "train_accuracy": train_eval["accuracy"],
        "val_accuracy": val_eval["accuracy"],
        "val_precision_macro": val_eval["precision_macro"],
        "val_recall_macro": val_eval["recall_macro"],
        "val_macro_f1": val_eval["f1_macro"],
        "val_weighted_f1": val_eval["f1_weighted"],
        "generalization_gap_acc": generalization_gap_acc,
        "generalization_gap_loss": generalization_gap_loss,
        "test_accuracy": test_eval["accuracy"],
        "test_precision_macro": test_eval["precision_macro"],
        "test_recall_macro": test_eval["recall_macro"],
        "test_macro_f1": test_eval["f1_macro"],
        "test_weighted_f1": test_eval["f1_weighted"],
        "test_roc_auc_macro_ovr": test_eval["roc_auc_macro_ovr"],
        "training_seconds": training_time,
        "inference_seconds": test_eval["inference_seconds"]
    }

    print(
        f"  Epochs Run: {len(history['val_loss'])} (Best: {best_epoch}) | "
        f"Train Loss: {final_train_loss:.4f} | Val Loss: {final_val_loss:.4f}"
    )
    print(
        f"  Train Acc: {train_eval['accuracy']:.4f} | "
        f"Val Acc: {val_eval['accuracy']:.4f} | Val Macro-F1: {val_eval['f1_macro']:.4f}"
    )
    print(
        f"  Test Acc: {test_eval['accuracy']:.4f} | "
        f"Test Macro-F1: {test_eval['f1_macro']:.4f} | "
        f"Acc Gap: {generalization_gap_acc:.4f} | Time: {training_time:.2f}s"
    )

    return metrics, history, model


def pick_best_from_group(records):

    return max(
        records,
        key=lambda r: (
            r["metrics"]["val_macro_f1"],
            -r["metrics"]["final_val_loss"]
        )
    )


def run_experiments():

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        classes,
        label_to_id
    ) = load_data()

    number_of_classes = len(classes)

    Y_train = one_hot_encode(
        y_train,
        number_of_classes
    )

    Y_val = one_hot_encode(
        y_val,
        number_of_classes
    )

    base_config = load_base_config()

    print("\nBase configuration (from Task 7):")
    print(base_config)

    all_sweep_rows = []
    histories = {}
    models = {}

    # ---------------------------------------------------------
    # 1. Baseline: No Regularization (Before Regularization)
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("BASELINE (NO REGULARIZATION)")
    print("=" * 65)

    no_reg_metrics, no_reg_hist, no_reg_model = train_regularized_model(
        name="No Regularization",
        base_config=base_config,
        X_train=X_train,
        Y_train=Y_train,
        y_train=y_train,
        X_val=X_val,
        Y_val=Y_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        number_of_classes=number_of_classes
    )

    all_sweep_rows.append(no_reg_metrics)
    histories["No Regularization"] = no_reg_hist
    models["No Regularization"] = no_reg_model

    # ---------------------------------------------------------
    # 2. L1 Regularization Sweep
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("L1 REGULARIZATION SWEEP")
    print("=" * 65)

    l1_records = []

    for lam in [0.001, 0.005, 0.01]:

        m, h, mdl = train_regularized_model(
            name=f"L1 (lambda={lam})",
            base_config=base_config,
            X_train=X_train,
            Y_train=Y_train,
            y_train=y_train,
            X_val=X_val,
            Y_val=Y_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            number_of_classes=number_of_classes,
            l1_lambda=lam
        )

        all_sweep_rows.append(m)
        l1_records.append({"metrics": m, "history": h, "model": mdl})

    best_l1 = pick_best_from_group(l1_records)
    best_l1_name = best_l1["metrics"]["experiment"]
    histories[best_l1_name] = best_l1["history"]
    models[best_l1_name] = best_l1["model"]

    # ---------------------------------------------------------
    # 3. L2 Regularization Sweep
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("L2 REGULARIZATION SWEEP")
    print("=" * 65)

    l2_records = []

    for lam in [0.01, 0.05, 0.1]:

        m, h, mdl = train_regularized_model(
            name=f"L2 (lambda={lam})",
            base_config=base_config,
            X_train=X_train,
            Y_train=Y_train,
            y_train=y_train,
            X_val=X_val,
            Y_val=Y_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            number_of_classes=number_of_classes,
            l2_lambda=lam
        )

        all_sweep_rows.append(m)
        l2_records.append({"metrics": m, "history": h, "model": mdl})

    best_l2 = pick_best_from_group(l2_records)
    best_l2_name = best_l2["metrics"]["experiment"]
    histories[best_l2_name] = best_l2["history"]
    models[best_l2_name] = best_l2["model"]

    # ---------------------------------------------------------
    # 4. Inverted Dropout Sweep
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("INVERTED DROPOUT SWEEP")
    print("=" * 65)

    drop_records = []

    for rate in [0.2, 0.3, 0.5]:

        m, h, mdl = train_regularized_model(
            name=f"Inverted Dropout (p={rate})",
            base_config=base_config,
            X_train=X_train,
            Y_train=Y_train,
            y_train=y_train,
            X_val=X_val,
            Y_val=Y_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            number_of_classes=number_of_classes,
            dropout_rate=rate
        )

        all_sweep_rows.append(m)
        drop_records.append({"metrics": m, "history": h, "model": mdl})

    best_drop = pick_best_from_group(drop_records)
    best_drop_name = best_drop["metrics"]["experiment"]
    histories[best_drop_name] = best_drop["history"]
    models[best_drop_name] = best_drop["model"]

    # ---------------------------------------------------------
    # 5. Early Stopping
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("EARLY STOPPING")
    print("=" * 65)

    es_metrics, es_hist, es_model = train_regularized_model(
        name="Early Stopping (patience=8)",
        base_config=base_config,
        X_train=X_train,
        Y_train=Y_train,
        y_train=y_train,
        X_val=X_val,
        Y_val=Y_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        number_of_classes=number_of_classes,
        early_stopping=True,
        patience=8,
        min_delta=1e-4
    )

    all_sweep_rows.append(es_metrics)
    histories["Early Stopping (patience=8)"] = es_hist
    models["Early Stopping (patience=8)"] = es_model

    # ---------------------------------------------------------
    # 6. Combined Regularization (Best L2 + Best Dropout + Early Stopping)
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("COMBINED REGULARIZATION (L2 + DROPOUT + EARLY STOPPING)")
    print("=" * 65)

    best_l2_lam = best_l2["metrics"]["l2_lambda"]
    best_drop_rate = best_drop["metrics"]["dropout_rate"]

    comb_metrics, comb_hist, comb_model = train_regularized_model(
        name="Combined (L2 + Dropout + EarlyStopping)",
        base_config=base_config,
        X_train=X_train,
        Y_train=Y_train,
        y_train=y_train,
        X_val=X_val,
        Y_val=Y_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        number_of_classes=number_of_classes,
        l2_lambda=best_l2_lam,
        dropout_rate=best_drop_rate,
        early_stopping=True,
        patience=8,
        min_delta=1e-4
    )

    all_sweep_rows.append(comb_metrics)
    histories["Combined (L2 + Dropout + EarlyStopping)"] = comb_hist
    models["Combined (L2 + Dropout + EarlyStopping)"] = comb_model

    # ---------------------------------------------------------
    # 7. Underfitting Case (Excessive Regularization)
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("EXCESSIVE REGULARIZATION (UNDERFITTING ANALYSIS)")
    print("=" * 65)

    underfit_metrics, underfit_hist, underfit_model = train_regularized_model(
        name="Heavy Reg (Underfitting)",
        base_config=base_config,
        X_train=X_train,
        Y_train=Y_train,
        y_train=y_train,
        X_val=X_val,
        Y_val=Y_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        number_of_classes=number_of_classes,
        l2_lambda=2.0,
        dropout_rate=0.75
    )

    all_sweep_rows.append(underfit_metrics)
    histories["Heavy Reg (Underfitting)"] = underfit_hist
    models["Heavy Reg (Underfitting)"] = underfit_model

    # ---------------------------------------------------------
    # Save Full Sweep & Focused Comparison CSVs
    # ---------------------------------------------------------
    sweep_df = pd.DataFrame(all_sweep_rows)
    sweep_df.to_csv(
        RESULT_DIR / "regularization_sweep.csv",
        index=False
    )

    comparison_rows = [
        no_reg_metrics,
        best_l1["metrics"],
        best_l2["metrics"],
        best_drop["metrics"],
        es_metrics,
        comb_metrics,
        underfit_metrics
    ]

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(
        RESULT_DIR / "regularization_comparison.csv",
        index=False
    )

    # Pick overall best regularized model (excluding No Reg and Heavy Reg)
    regularized_candidates = [
        best_l1,
        best_l2,
        best_drop,
        {"metrics": es_metrics, "history": es_hist, "model": es_model},
        {"metrics": comb_metrics, "history": comb_hist, "model": comb_model}
    ]

    best_overall = pick_best_from_group(regularized_candidates)
    best_overall_metrics = best_overall["metrics"]
    best_overall_history = best_overall["history"]
    best_overall_model = best_overall["model"]

    pd.DataFrame([best_overall_metrics]).to_csv(
        RESULT_DIR / "best_regularized_dnn_metrics.csv",
        index=False
    )

    pd.DataFrame(best_overall_history).to_csv(
        RESULT_DIR / "best_regularized_dnn_history.csv",
        index=False
    )

    save_data = {}
    for l in range(1, best_overall_model.L + 1):
        save_data[f"W{l}"] = best_overall_model.W[l]
        save_data[f"b{l}"] = best_overall_model.b[l]

    np.savez(
        RESULT_DIR / "best_regularized_dnn_parameters.npz",
        **save_data
    )

    joblib.dump(
        {
            "layer_dims": best_overall_model.layer_dims,
            "number_of_classes": number_of_classes,
            "classes": classes,
            "label_to_id": label_to_id,
            "base_config": base_config,
            "regularization": {
                "experiment": best_overall_metrics["experiment"],
                "l1_lambda": best_overall_metrics["l1_lambda"],
                "l2_lambda": best_overall_metrics["l2_lambda"],
                "dropout_rate": best_overall_metrics["dropout_rate"],
                "early_stopping": best_overall_metrics["early_stopping"],
                "best_epoch": best_overall_metrics["best_epoch"]
            }
        },
        RESULT_DIR / "best_regularized_dnn_metadata.joblib"
    )

    # ---------------------------------------------------------
    # Plot 1: Overfitting Analysis (Before vs After Regularization)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    epochs_no_reg = range(1, len(no_reg_hist["train_loss"]) + 1)
    epochs_best = range(1, len(best_overall_history["train_loss"]) + 1)

    axes[0, 0].plot(epochs_no_reg, no_reg_hist["train_loss"], label="Training Loss")
    axes[0, 0].plot(epochs_no_reg, no_reg_hist["val_loss"], label="Validation Loss")
    axes[0, 0].set_title("Before Regularization - Loss (Overfitting)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Categorical Cross-Entropy Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(epochs_best, best_overall_history["train_loss"], label="Training Loss")
    axes[0, 1].plot(epochs_best, best_overall_history["val_loss"], label="Validation Loss")
    axes[0, 1].set_title(
        f"After Regularization ({best_overall_metrics['experiment']}) - Loss"
    )
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Categorical Cross-Entropy Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(epochs_no_reg, no_reg_hist["train_accuracy"], label="Training Accuracy")
    axes[1, 0].plot(epochs_no_reg, no_reg_hist["val_accuracy"], label="Validation Accuracy")
    axes[1, 0].set_title("Before Regularization - Accuracy")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(epochs_best, best_overall_history["train_accuracy"], label="Training Accuracy")
    axes[1, 1].plot(epochs_best, best_overall_history["val_accuracy"], label="Validation Accuracy")
    axes[1, 1].set_title(
        f"After Regularization ({best_overall_metrics['experiment']}) - Accuracy"
    )
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Accuracy")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "overfitting_analysis_before_vs_after.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # Plot 2: Validation Loss Curves Across Techniques
    # ---------------------------------------------------------
    plt.figure(figsize=(11, 6))

    curve_names = [
        "No Regularization",
        best_l1_name,
        best_l2_name,
        best_drop_name,
        "Early Stopping (patience=8)",
        "Combined (L2 + Dropout + EarlyStopping)"
    ]

    for cname in curve_names:
        hist = histories[cname]
        plt.plot(
            range(1, len(hist["val_loss"]) + 1),
            hist["val_loss"],
            label=cname
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss")
    plt.title("Validation Loss Comparison Across Regularization Techniques")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "regularization_val_loss_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ---------------------------------------------------------
    # Plot 3: Regularization Comparison Bar Charts
    # ---------------------------------------------------------
    plot_df = comparison_df[
        comparison_df["experiment"] != "Heavy Reg (Underfitting)"
    ].copy()

    labels = plot_df["experiment"].tolist()
    x = np.arange(len(labels))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].bar(
        x - width,
        plot_df["val_accuracy"],
        width=width,
        label="Val Accuracy"
    )
    axes[0].bar(
        x,
        plot_df["test_accuracy"],
        width=width,
        label="Test Accuracy"
    )
    axes[0].bar(
        x + width,
        plot_df["test_macro_f1"],
        width=width,
        label="Test Macro-F1"
    )
    axes[0].set_title("Regularization Comparison - Generalization Metrics")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Score")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(
        x,
        plot_df["generalization_gap_acc"],
        color="coral"
    )
    axes[1].set_title("Generalization Gap (Train Accuracy - Val Accuracy)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right")
    axes[1].set_ylabel("Accuracy Gap (Lower = Less Overfitting)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "regularization_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # Plot 4: Overfitting vs Good Fit vs Underfitting Curves
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    regimes = [
        ("Overfitting (No Reg)", no_reg_hist),
        (f"Good Fit ({best_overall_metrics['experiment']})", best_overall_history),
        ("Underfitting (Heavy Reg)", underfit_hist)
    ]

    for ax, (title, hist) in zip(axes, regimes):

        ep = range(1, len(hist["train_loss"]) + 1)
        ax.plot(ep, hist["train_loss"], label="Train Loss")
        ax.plot(ep, hist["val_loss"], label="Val Loss")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "underfitting_overfitting_goodfit.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # Final Summary Print
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("TASK 8 REGULARIZATION EXPERIMENTS COMPLETED")
    print("=" * 65)

    summary_cols = [
        "experiment",
        "final_val_loss",
        "val_accuracy",
        "val_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "generalization_gap_acc"
    ]

    print("\nComparison Summary:\n")
    print(comparison_df[summary_cols].to_string(index=False))

    print("\nBest Regularized Configuration:", best_overall_metrics["experiment"])
    print(f"Val Accuracy  : {best_overall_metrics['val_accuracy']:.4f}")
    print(f"Val Macro-F1  : {best_overall_metrics['val_macro_f1']:.4f}")
    print(f"Test Accuracy : {best_overall_metrics['test_accuracy']:.4f}")
    print(f"Test Macro-F1 : {best_overall_metrics['test_macro_f1']:.4f}")
    print(f"Test ROC-AUC  : {best_overall_metrics['test_roc_auc_macro_ovr']:.4f}")
    print("\nResults saved in:", RESULT_DIR)
    print("Plots saved in:", PLOT_DIR)


if __name__ == "__main__":

    run_experiments()
