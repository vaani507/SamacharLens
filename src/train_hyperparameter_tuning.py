
"""
TASK 7: HYPERPARAMETER TUNING FOR NUMPY DNN
Hindi News Topic Classification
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
RESULT_DIR = ROOT / "results" / "hyperparameter_tuning"
PLOT_DIR = RESULT_DIR / "plots"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
CONTROLLED_EPOCHS = 35
RANDOM_SEARCH_TRIALS = 15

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

    y_train = pd.read_csv(FEATURE_DIR / "y_train.csv").iloc[:, 0].astype(str).to_numpy()
    y_val = pd.read_csv(FEATURE_DIR / "y_val.csv").iloc[:, 0].astype(str).to_numpy()
    y_test = pd.read_csv(FEATURE_DIR / "y_test.csv").iloc[:, 0].astype(str).to_numpy()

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

    y_train_ids = np.array([label_to_id[label] for label in y_train])
    y_val_ids = np.array([label_to_id[label] for label in y_val])
    y_test_ids = np.array([label_to_id[label] for label in y_test])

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
    Y = np.zeros((number_of_classes, m), dtype=np.float64)
    Y[y, np.arange(m)] = 1
    return Y

def build_optimizer(optimizer_name, learning_rate, momentum_beta=0.9):

    if optimizer_name == "Mini-Batch GD":
        return MiniBatchGD(learning_rate=learning_rate)

    elif optimizer_name == "Momentum":
        return Momentum(learning_rate=learning_rate,beta=momentum_beta)

    elif optimizer_name == "RMSProp":
        return RMSProp(learning_rate=learning_rate)

    elif optimizer_name == "Adam":
        return Adam(learning_rate=learning_rate)

    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

def train_configuration(
    config,
    X_train,
    Y_train,
    y_train,
    X_val,
    Y_val,
    y_val,
    number_of_classes,
    seed=SEED,
    verbose=False
):

    number_of_features = X_train.shape[0]

    hidden_layers = [
        config["neurons_per_layer"]
        for _ in range(config["num_hidden_layers"])
    ]

    layer_dims = (
        [number_of_features]
        + hidden_layers
        + [number_of_classes]
    )

    model = NumpyDNN(
        layer_dims=layer_dims,
        activation=config["activation"],
        initialization=config["initialization"],
        learning_rate=config["learning_rate"],
        seed=seed
    )

    optimizer = build_optimizer(
        optimizer_name=config["optimizer"],
        learning_rate=config["learning_rate"],
        momentum_beta=config["momentum_beta"]
    )

    rng = np.random.default_rng(seed)

    m = X_train.shape[1]
    batch_size = config["batch_size"]
    epochs = config["epochs"]

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    update_count = 0
    diverged = False

    start_time = time.perf_counter()

    for epoch in range(epochs):
        permutation = rng.permutation(m)

        X_epoch = X_train[:, permutation]
        Y_epoch = Y_train[:, permutation]

        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)

            X_batch = X_epoch[:, start:end]
            Y_batch = Y_epoch[:, start:end]

            AL, cache = model.forward_propagation(X_batch)

            gradients = model.backward_propagation(
                X_batch,
                Y_batch,
                AL,
                cache
            )

            optimizer.update(
                model,
                gradients,
                update_count + 1
            )

            update_count += 1

        train_probabilities, _ = (
            model.forward_propagation(X_train)
        )

        train_loss = model.compute_loss(
            train_probabilities,
            Y_train
        )

        train_accuracy = model.compute_accuracy(
            train_probabilities,
            Y_train
        )

        val_probabilities, _ = (
            model.forward_propagation(X_val)
        )

        val_loss = model.compute_loss(
            val_probabilities,
            Y_val
        )

        val_accuracy = model.compute_accuracy(
            val_probabilities,
            Y_val
        )

        if (
            not np.isfinite(train_loss)
            or not np.isfinite(val_loss)
        ):
            diverged = True
            break

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        if verbose and (
            (epoch + 1) % 10 == 0
            or epoch == 0
            or epoch + 1 == epochs
        ):
            print(
                f"  Epoch {epoch + 1:03d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Train Acc: {train_accuracy:.4f} | "
                f"Val Acc: {val_accuracy:.4f}"
            )

    training_time = time.perf_counter() - start_time

    if diverged or len(history["val_loss"]) == 0:

        metrics = {
            "architecture": str(layer_dims),
            "num_hidden_layers": config["num_hidden_layers"],
            "neurons_per_layer": config["neurons_per_layer"],
            "activation": config["activation"],
            "initialization": config["initialization"],
            "optimizer": config["optimizer"],
            "learning_rate": config["learning_rate"],
            "batch_size": config["batch_size"],
            "epochs": config["epochs"],
            "momentum_beta": config["momentum_beta"],
            "parameter_updates": update_count,
            "final_train_loss": np.nan,
            "final_val_loss": np.nan,
            "final_train_accuracy": 0.0,
            "final_val_accuracy": 0.0,
            "val_precision_macro": 0.0,
            "val_recall_macro": 0.0,
            "val_macro_f1": 0.0,
            "val_weighted_f1": 0.0,
            "training_seconds": training_time,
            "status": "diverged"
        }

        return metrics, history, model

    val_probabilities = model.predict_proba(X_val)
    val_predictions = np.argmax(
        val_probabilities,
        axis=0
    )

    val_accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    val_precision = precision_score(
        y_val,
        val_predictions,
        average="macro",
        zero_division=0
    )

    val_recall = recall_score(
        y_val,
        val_predictions,
        average="macro",
        zero_division=0
    )

    val_f1_macro = f1_score(
        y_val,
        val_predictions,
        average="macro",
        zero_division=0
    )

    val_f1_weighted = f1_score(
        y_val,
        val_predictions,
        average="weighted",
        zero_division=0
    )

    metrics = {
        "architecture": str(layer_dims),
        "num_hidden_layers": config["num_hidden_layers"],
        "neurons_per_layer": config["neurons_per_layer"],
        "activation": config["activation"],
        "initialization": config["initialization"],
        "optimizer": config["optimizer"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "epochs": config["epochs"],
        "momentum_beta": config["momentum_beta"],
        "parameter_updates": update_count,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_train_accuracy": history["train_accuracy"][-1],
        "final_val_accuracy": val_accuracy,
        "val_precision_macro": val_precision,
        "val_recall_macro": val_recall,
        "val_macro_f1": val_f1_macro,
        "val_weighted_f1": val_f1_weighted,
        "training_seconds": training_time,
        "status": "completed"
    }

    return metrics, history, model

def run_controlled_study(
    study_name,
    configs,
    label_key,
    X_train,
    Y_train,
    y_train,
    X_val,
    Y_val,
    y_val,
    number_of_classes
):

    print("\n" + "=" * 65)
    print(f"CONTROLLED STUDY: {study_name}")
    print("=" * 65)

    rows = []
    histories = {}

    for config in configs:
        label = str(config[label_key])

        print(f"\nRunning {label_key} = {label} ...")
        metrics, history, _ = train_configuration(
            config=config,
            X_train=X_train,
            Y_train=Y_train,
            y_train=y_train,
            X_val=X_val,
            Y_val=Y_val,
            y_val=y_val,
            number_of_classes=number_of_classes,
            seed=SEED,
            verbose=False
        )

        rows.append(metrics)
        histories[label] = history

        print(
            f"  Val Acc: {metrics['final_val_accuracy']:.4f} | "
            f"Val Macro-F1: {metrics['val_macro_f1']:.4f} | "
            f"Val Loss: {metrics['final_val_loss']:.4f} | "
            f"Time: {metrics['training_seconds']:.2f}s"
        )

    results_df = pd.DataFrame(rows)
    return results_df, histories

def plot_controlled_study(
    results_df,
    histories,
    label_col,
    title_prefix,
    filename
):

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 1. Validation Loss curves
    for label, history in histories.items():

        if len(history["epoch"]) > 0:
            axes[0].plot(
                history["epoch"],
                history["val_loss"],
                label=label
            )

    axes[0].set_title(f"{title_prefix} - Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # 2. Validation Accuracy curves
    for label, history in histories.items():

        if len(history["epoch"]) > 0:
            axes[1].plot(
                history["epoch"],
                history["val_accuracy"],
                label=label
            )

    axes[1].set_title(f"{title_prefix} - Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # 3. Final Validation Accuracy vs Macro-F1 bar chart
    labels = results_df[label_col].astype(str).tolist()
    x = np.arange(len(labels))
    width = 0.35

    axes[2].bar(
        x - width / 2,
        results_df["final_val_accuracy"],
        width=width,
        label="Val Accuracy"
    )

    axes[2].bar(
        x + width / 2,
        results_df["val_macro_f1"],
        width=width,
        label="Val Macro-F1"
    )

    axes[2].set_title(f"{title_prefix} - Final Validation Score")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=15)
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("Score")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def sample_random_configurations(n_trials, seed=SEED):

    rng = np.random.default_rng(seed + 100)

    search_space = {
        "num_hidden_layers": [1, 2, 3, 4],
        "neurons_per_layer": [16, 32, 64, 128],
        "learning_rate": [0.1, 0.01, 0.001, 0.0001],
        "batch_size": [16, 32, 64, 128],
        "epochs": [50, 100, 200],
        "activation": ["sigmoid", "tanh", "relu", "leaky_relu"],
        "initialization": ["random", "xavier", "he"],
        "optimizer": ["Mini-Batch GD", "Momentum", "RMSProp", "Adam"],
        "momentum_beta": [0.8, 0.9, 0.99]
    }

    configs = []
    seen_keys = set()

    while len(configs) < n_trials:

        optimizer_name = str(
            rng.choice(search_space["optimizer"])
        )

        momentum_beta = (
            float(rng.choice(search_space["momentum_beta"]))
            if optimizer_name == "Momentum"
            else 0.9
        )

        config = {
            "num_hidden_layers": int(
                rng.choice(search_space["num_hidden_layers"])
            ),
            "neurons_per_layer": int(
                rng.choice(search_space["neurons_per_layer"])
            ),
            "learning_rate": float(
                rng.choice(search_space["learning_rate"])
            ),
            "batch_size": int(
                rng.choice(search_space["batch_size"])
            ),
            "epochs": int(
                rng.choice(search_space["epochs"])
            ),
            "activation": str(
                rng.choice(search_space["activation"])
            ),
            "initialization": str(
                rng.choice(search_space["initialization"])
            ),
            "optimizer": optimizer_name,
            "momentum_beta": momentum_beta
        }

        key = tuple(config.items())

        if key not in seen_keys:
            seen_keys.add(key)
            configs.append(config)
    return configs

def evaluate_on_test(
    model,
    X_test,
    y_test,
    number_of_classes
):

    start_time = time.perf_counter()

    test_probabilities = model.predict_proba(X_test)
    test_predictions = np.argmax(
        test_probabilities,
        axis=0
    )

    inference_time = time.perf_counter() - start_time

    accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    precision = precision_score(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_test,
        test_predictions,
        average="weighted",
        zero_division=0
    )

    try:
        roc_auc = roc_auc_score(
            y_test,
            test_probabilities.T,
            labels=np.arange(number_of_classes),
            multi_class="ovr",
            average="macro"
        )

    except ValueError:
        roc_auc = np.nan

    return {
        "test_accuracy": accuracy,
        "test_precision_macro": precision,
        "test_recall_macro": recall,
        "test_macro_f1": f1_macro,
        "test_weighted_f1": f1_weighted,
        "test_roc_auc_macro_ovr": roc_auc,
        "inference_seconds": inference_time
    }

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

    base_config = {
        "num_hidden_layers": 2,
        "neurons_per_layer": 128,
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": CONTROLLED_EPOCHS,
        "activation": "relu",
        "initialization": "he",
        "optimizer": "Adam",
        "momentum_beta": 0.9
    }

    # 1. Activation Function Comparison
    activation_configs = []

    for act in ["sigmoid", "tanh", "relu", "leaky_relu"]:

        cfg = dict(base_config)
        cfg["activation"] = act
        cfg["initialization"] = (
            "xavier" if act in ("sigmoid", "tanh") else "he"
        )
        activation_configs.append(cfg)

    act_df, act_histories = run_controlled_study(
        study_name="Activation Functions",
        configs=activation_configs,
        label_key="activation",
        X_train=X_train,
        Y_train=Y_train,
        y_train=y_train,
        X_val=X_val,
        Y_val=Y_val,
        y_val=y_val,
        number_of_classes=number_of_classes
    )

    act_df.to_csv(
        RESULT_DIR / "activation_comparison.csv",
        index=False
    )

    plot_controlled_study(
        results_df=act_df,
        histories=act_histories,
        label_col="activation",
        title_prefix="Activation Function",
        filename="activation_function_comparison.png"
    )

    # 2. Weight Initialization Comparison
    init_configs = []

    for init_name in ["random", "xavier", "he"]:

        cfg = dict(base_config)
        cfg["initialization"] = init_name
        init_configs.append(cfg)

    init_df, init_histories = run_controlled_study(
        study_name="Weight Initializations",
        configs=init_configs,
        label_key="initialization",
        X_train=X_train,
        Y_train=Y_train,
        y_train=y_train,
        X_val=X_val,
        Y_val=Y_val,
        y_val=y_val,
        number_of_classes=number_of_classes
    )

    init_df.to_csv(
        RESULT_DIR / "initialization_comparison.csv",
        index=False
    )

    plot_controlled_study(
        results_df=init_df,
        histories=init_histories,
        label_col="initialization",
        title_prefix="Weight Initialization",
        filename="initialization_comparison.png"
    )

    # 3. Learning Rate Comparison
    lr_configs = []

    for lr in [0.1, 0.01, 0.001, 0.0001]:

        cfg = dict(base_config)
        cfg["learning_rate"] = lr
        lr_configs.append(cfg)

    lr_df, lr_histories = run_controlled_study(
        study_name="Learning Rates",
        configs=lr_configs,
        label_key="learning_rate",
        X_train=X_train,
        Y_train=Y_train,
        y_train=y_train,
        X_val=X_val,
        Y_val=Y_val,
        y_val=y_val,
        number_of_classes=number_of_classes
    )

    lr_df.to_csv(
        RESULT_DIR / "learning_rate_comparison.csv",
        index=False
    )

    plot_controlled_study(
        results_df=lr_df,
        histories=lr_histories,
        label_col="learning_rate",
        title_prefix="Learning Rate",
        filename="learning_rate_comparison.png"
    )

    # 4. Batch Size Comparison
    bs_configs = []

    for bs in [16, 32, 64, 128]:
        cfg = dict(base_config)
        cfg["batch_size"] = bs
        bs_configs.append(cfg)

    bs_df, bs_histories = run_controlled_study(
        study_name="Batch Sizes",
        configs=bs_configs,
        label_key="batch_size",
        X_train=X_train,
        Y_train=Y_train,
        y_train=y_train,
        X_val=X_val,
        Y_val=Y_val,
        y_val=y_val,
        number_of_classes=number_of_classes
    )

    bs_df.to_csv(
        RESULT_DIR / "batch_size_comparison.csv",
        index=False
    )

    plot_controlled_study(
        results_df=bs_df,
        histories=bs_histories,
        label_col="batch_size",
        title_prefix="Batch Size",
        filename="batch_size_comparison.png"
    )

    # 5. Custom Random Search
    print("\n" + "=" * 65)
    print(f"RANDOM SEARCH ({RANDOM_SEARCH_TRIALS} TRIALS)")
    print("=" * 65)

    random_configs = sample_random_configurations(
        n_trials=RANDOM_SEARCH_TRIALS,
        seed=SEED
    )

    search_rows = []
    best_score = (-1.0, -1.0)
    best_trial_id = None
    best_config = None
    best_metrics = None
    best_history = None
    best_model = None

    for trial_idx, cfg in enumerate(random_configs, start=1):
        print(
            f"\nTrial {trial_idx:02d}/{RANDOM_SEARCH_TRIALS} | "
            f"layers={cfg['num_hidden_layers']}x{cfg['neurons_per_layer']}, "
            f"act={cfg['activation']}, init={cfg['initialization']}, "
            f"opt={cfg['optimizer']}, lr={cfg['learning_rate']}, "
            f"bs={cfg['batch_size']}, epochs={cfg['epochs']}"
        )

        metrics, history, model = train_configuration(
            config=cfg,
            X_train=X_train,
            Y_train=Y_train,
            y_train=y_train,
            X_val=X_val,
            Y_val=Y_val,
            y_val=y_val,
            number_of_classes=number_of_classes,
            seed=SEED,
            verbose=False
        )

        metrics["trial"] = trial_idx
        search_rows.append(metrics)

        print(
            f"  Status: {metrics['status']} | "
            f"Val Acc: {metrics['final_val_accuracy']:.4f} | "
            f"Val Macro-F1: {metrics['val_macro_f1']:.4f} | "
            f"Val Loss: {metrics['final_val_loss']:.4f} | "
            f"Time: {metrics['training_seconds']:.2f}s"
        )

        score_tuple = (
            metrics["val_macro_f1"],
            metrics["final_val_accuracy"]
        )

        if (
            metrics["status"] == "completed"
            and score_tuple > best_score
        ):
            best_score = score_tuple
            best_trial_id = trial_idx
            best_config = cfg
            best_metrics = metrics
            best_history = history
            best_model = model

    search_df = pd.DataFrame(search_rows)

    search_df = search_df.sort_values(
        by=["val_macro_f1", "final_val_accuracy"],
        ascending=False
    )

    search_df.to_csv(
        RESULT_DIR / "random_search_results.csv",
        index=False
    )

    if best_model is None:
        raise RuntimeError(
            "All random search trials failed or diverged."
        )

    # Plot top random search trials
    top_df = search_df.head(8).copy()
    top_labels = [
        f"T{int(row['trial'])} ({row['optimizer']}, {row['activation']})"
        for _, row in top_df.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(top_labels))
    width = 0.35

    ax.bar(
        x - width / 2,
        top_df["final_val_accuracy"],
        width=width,
        label="Validation Accuracy"
    )

    ax.bar(
        x + width / 2,
        top_df["val_macro_f1"],
        width=width,
        label="Validation Macro-F1"
    )

    ax.set_title("Random Search - Top Hyperparameter Configurations")
    ax.set_xticks(x)
    ax.set_xticklabels(top_labels, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "random_search_top_trials.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 6. Evaluate Best Tuned Model on Independent Test Set
    test_metrics = evaluate_on_test(
        model=best_model,
        X_test=X_test,
        y_test=y_test,
        number_of_classes=number_of_classes
    )

    best_summary = dict(best_metrics)
    best_summary.update(test_metrics)

    pd.DataFrame([best_summary]).to_csv(
        RESULT_DIR / "best_tuned_dnn_metrics.csv",
        index=False
    )

    pd.DataFrame(best_history).to_csv(
        RESULT_DIR / "best_tuned_dnn_history.csv",
        index=False
    )

    with open(
        RESULT_DIR / "best_hyperparameters.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {
                "best_trial": best_trial_id,
                "config": best_config,
                "validation_accuracy": float(best_metrics["final_val_accuracy"]),
                "validation_macro_f1": float(best_metrics["val_macro_f1"]),
                "test_accuracy": float(test_metrics["test_accuracy"]),
                "test_macro_f1": float(test_metrics["test_macro_f1"]),
                "test_roc_auc_macro_ovr": (
                    None
                    if np.isnan(test_metrics["test_roc_auc_macro_ovr"])
                    else float(test_metrics["test_roc_auc_macro_ovr"])
                )
            },
            file,
            indent=2
        )

    # Save best model weights & metadata
    save_data = {}

    for l in range(1, best_model.L + 1):
        save_data[f"W{l}"] = best_model.W[l]
        save_data[f"b{l}"] = best_model.b[l]

    np.savez(
        RESULT_DIR / "best_tuned_dnn_parameters.npz",
        **save_data
    )

    joblib.dump(
        {
            "layer_dims": best_model.layer_dims,
            "number_of_classes": number_of_classes,
            "classes": classes,
            "label_to_id": label_to_id,
            "config": best_config
        },
        RESULT_DIR / "best_tuned_dnn_metadata.joblib"
    )

    # Plot best tuned model curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        best_history["epoch"],
        best_history["train_loss"],
        label="Training Loss"
    )
    axes[0].plot(
        best_history["epoch"],
        best_history["val_loss"],
        label="Validation Loss"
    )
    axes[0].set_title("Best Tuned DNN - Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        best_history["epoch"],
        best_history["train_accuracy"],
        label="Training Accuracy"
    )
    axes[1].plot(
        best_history["epoch"],
        best_history["val_accuracy"],
        label="Validation Accuracy"
    )
    axes[1].set_title("Best Tuned DNN - Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "best_tuned_dnn_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n" + "=" * 65)
    print("TASK 7 HYPERPARAMETER TUNING COMPLETED")
    print("=" * 65)

    print(f"\nBest Random Search Trial: #{best_trial_id}")
    print("Best Configuration:", best_config)
    print(f"Validation Accuracy : {best_metrics['final_val_accuracy']:.4f}")
    print(f"Validation Macro-F1 : {best_metrics['val_macro_f1']:.4f}")
    print(f"Test Accuracy       : {test_metrics['test_accuracy']:.4f}")
    print(f"Test Macro-F1       : {test_metrics['test_macro_f1']:.4f}")
    print(f"Test ROC-AUC (OvR)  : {test_metrics['test_roc_auc_macro_ovr']:.4f}")
    print("\nResults saved in:", RESULT_DIR)
    print("Plots saved in:", PLOT_DIR)

if __name__ == "__main__":

    run_experiments()
