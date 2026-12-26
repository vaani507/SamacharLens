# Hindi News Topic Classification

## Project Overview

This project implements an end-to-end NLP and Machine Learning pipeline for classifying Hindi news articles (`bbc-hindi-v0.1`) into 14 topic categories.

It covers data validation, exploratory data analysis, Hindi text preprocessing, feature extraction and dimensionality reduction, traditional machine learning models, a Deep Neural Network implemented from scratch using NumPy, optimization algorithm comparisons, hyperparameter tuning, regularization from scratch, and full comparative evaluation with error analysis.

## Project Layout

```text
convo_proj/
│
├── data/
│   ├── raw/                              # Original datasets (not tracked by Git)
│   ├── processed/                        # Cleaned and preprocessed datasets
│   └── stopwords_hi.txt                  # Hindi stopwords
│
├── notebook/
│   ├── data_explore.ipynb                # Exploratory data analysis
│   ├── feature_extraction.ipynb          # BoW, TF-IDF, Truncated SVD, Chi-square & splits
│   │
│   └── data/
│       └── features/
│           ├── X_train_svd.npy
│           ├── X_val_svd.npy
│           ├── X_test_svd.npy
│           ├── y_train.csv
│           ├── y_val.csv
│           └── y_test.csv
│
├── src/
│   ├── data_collection.py                # Dataset inspection & CSV/JSON consistency check
│   ├── data_validation.py                # Missing value validation
│   ├── check_consistency.py              # Category distribution comparison
│   ├── check_json.py                     # JSON empty-body validation
│   ├── preprocessing.py                  # Hindi Unicode normalization, tokenization, stopwords
│   ├── traditional_ml.py                 # Task 4: KNN, Decision Tree, Random Forest, Naive Bayes
│   ├── dnn.py                            # Task 5 & 8: NumPy-only DNN + L1/L2/Dropout/Early Stopping
│   ├── optimizers.py                     # Task 6: BGD, SGD, Mini-Batch GD, Momentum, RMSProp, Adam
│   └── evaluation.py                     # Task 9: Metrics, confusion matrices & error analysis helpers
│
├── results/
│   ├── traditional_ml/                   # Task 4 results, error CSVs & confusion matrices
│   ├── dnn/                              # Task 5 baseline NumPy DNN metrics, history & plots
│   ├── optimizer_comparison/             # Task 6 comparison CSV, histories & plots
│   ├── hyperparameter_tuning/            # Task 7 controlled studies, Random Search & plots
│   ├── regularization/                   # Task 8 L1/L2/Dropout/Early Stopping & overfitting plots
│   └── comparative_analysis/             # Task 9 ML vs. DNN tables, plots & Hindi error analysis
│
├── train_dnn.py                          # Task 5: Baseline NumPy DNN training & evaluation
├── train_optimizers.py                   # Task 6: Controlled comparison of 6 optimizers
├── train_hyperparameter_tuning.py        # Task 7: Single-factor studies & Random Search
├── train_regularization.py               # Task 8: Regularization & generalization analysis
├── evaluate_all_models.py                # Task 9: Unified test-set comparison & error analysis
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: Some locally generated binaries (such as `.npz`, `.joblib`, and `data/raw/`) are excluded from Git via `.gitignore`.*

## Setup

Use Python 3.12+ and run commands from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Input Data

Raw datasets are not tracked in Git. Obtain them from [BBC Hindi v0.1 – GitHub](https://github.com/NirantK/hindi2vec/releases/tag/bbc-hindi-v0.1) and place these files under `data/raw/`:

- `hindi-train.csv`
- `hindi-test.csv`
- `bbc-hindi-news.json` (used by the CSV/JSON comparison scripts)

Check the original dataset's license and terms before redistributing it.

## Workflow (Tasks 1–9)

Run commands from the repository root.

### 1. Validate and Inspect Data (Task 1)

```powershell
python src/data_validation.py
python src/check_consistency.py
python src/check_json.py
python src/data_collection.py
```

### 2. Explore and Clean (Task 2)

Run `notebook/data_explore.ipynb` to inspect missing values, remove duplicates (including cross-split duplicates), plot distributions, and generate:

- `data/processed/train_clean.csv`
- `data/processed/test_clean.csv`

### 3. Preprocess Text (Task 2)

```powershell
python src/preprocessing.py
```

Applies NFC Unicode normalization, removes URLs/HTML tags/punctuation, tokenizes with `indic-nlp-library`, and removes Hindi stopwords (`data/stopwords_hi.txt`) to generate:

- `data/processed/train_preprocessed.csv`
- `data/processed/test_preprocessed.csv`

### 4. Extract Features (Task 3)

Run `notebook/feature_extraction.ipynb` to create a stratified 85/15 train/validation split and generate BoW, TF-IDF, Chi-square (`k=3000`), and Truncated SVD (`n_components=300`) matrices under `notebook/data/features/`.

### 5. Traditional Machine Learning (Task 4)

```powershell
python src/traditional_ml.py
```

Tunes and evaluates **KNN**, **Decision Tree**, **Random Forest**, and **Multinomial Naive Bayes** across BoW, TF-IDF, and Chi-square features using `GridSearchCV` with stratified cross-validation. Results are saved in `results/traditional_ml/`.

### 6. Deep Neural Network from Scratch (Task 5)

```powershell
python train_dnn.py
```

Trains a configurable pure-NumPy DNN (`src/dnn.py`, no TensorFlow/PyTorch/Keras/JAX/`MLPClassifier`) with Random/Xavier/He initialization, Sigmoid/Tanh/ReLU/Leaky ReLU, Softmax output, Categorical Cross-Entropy loss, manual backpropagation, and mini-batch training. Outputs are saved in `results/dnn/`.

### 7. Optimization Algorithms Comparison (Task 6)

```powershell
python train_optimizers.py
```

Compares 6 scratch-implemented optimizers (`src/optimizers.py`) — **Batch GD, SGD, Mini-Batch GD, Momentum, RMSProp, Adam** — under identical architecture (`[300, 128, 64, 14]`), initial weights, split, and epoch permutations. Outputs are saved in `results/optimizer_comparison/`.

### 8. Hyperparameter Tuning (Task 7)

```powershell
python train_hyperparameter_tuning.py
```

Runs controlled single-factor experiments (activation functions, weight initializations, learning rates, batch sizes) and a custom Random Search over hidden layers (`1–4`), neurons (`16–128`), learning rates, batch sizes, epochs (`50–200`), activations, initializations, optimizers, and momentum coefficients. Outputs and plots are saved in `results/hyperparameter_tuning/`.

### 9. Regularization and Generalization (Task 8)

```powershell
python train_regularization.py
```

Investigates scratch-implemented **L1 regularization**, **L2 regularization**, **Inverted Dropout**, and **Early Stopping** (plus combined and heavy-regularization underfitting experiments) on the best tuned Task 7 architecture. Outputs and overfitting/underfitting plots are saved in `results/regularization/`.

### 10. Comparative Evaluation and Error Analysis (Task 9)

```powershell
python evaluate_all_models.py
```

Evaluates all ML baselines (including Logistic Regression and SVM on SVD-300 alongside Task 4's tuned models) and all DNN variants (optimizers, baseline, tuned, regularized) on the independent test set (`864` samples), generates ML vs. DNN, ROC-AUC, per-class F1, class distribution, and confusion matrix plots, and exports detailed error analysis with actual Hindi test articles under `results/comparative_analysis/`.

## Results Directories

| Directory | Contents |
|---|---|
| `results/traditional_ml/` | Task 4 ML model comparison, error CSVs, and confusion matrices |
| `results/dnn/` | Task 5 baseline DNN metrics, training history, weights, and plots |
| `results/optimizer_comparison/` | Task 6 optimizer histories, comparison CSV, and plots |
| `results/hyperparameter_tuning/` | Task 7 activation/init/LR/batch comparisons, Random Search results, and plots |
| `results/regularization/` | Task 8 L1/L2/Dropout/Early Stopping sweeps, comparison CSV, and plots |
| `results/comparative_analysis/` | Task 9 unified test comparison tables, ML vs. DNN plots, and Hindi error analysis |
