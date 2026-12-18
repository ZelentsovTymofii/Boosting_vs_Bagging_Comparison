# Bagging_vs_Boosting

Benchmark and compare **Bagging** and **Boosting** ensemble models with a single decision-tree baseline on a highly imbalanced credit card fraud detection dataset (`creditcard_df.arff`). The notebook evaluates each model in both its default (**baseline**) and tuned configuration.

## Project overview

This project was created using **Python** and **scikit-learn**. The dataset is the [Credit Card Fraud dataset from OpenML](https://www.openml.org/data/download/1673544/phpKo8OWT).

The main goal is to compare the performance of:

- **DecisionTreeClassifier** — single-tree baseline.
- **RandomForestClassifier** — Bagging ensemble.
- **AdaBoostClassifier** — Boosting ensemble based on shallow decision trees.
- **HistGradientBoostingClassifier** — histogram-based gradient boosting.

Each classifier is evaluated twice: with its default parameters (**baseline**) and with the best parameters found by `RandomizedSearchCV` (**tuned**).

## Dataset

The dataset contains **284,807 transactions** and **30 input features**. The target column is `Class`:

- `0` — legitimate transaction: 284,315 rows.
- `1` — fraudulent transaction: 492 rows.

Fraudulent transactions account for approximately **0.17%** of the dataset, which makes this a highly imbalanced binary classification task.

The notebook downloads `creditcard_df.arff` from OpenML using `requests` and saves it under `/data` with `pathlib`. It then decodes the binary `Class` labels (`b'0'` and `b'1'`) and converts them to integers (`0` and `1`).

## Main workflow

1. Import the required libraries and set a random seed for reproducibility.
2. Download and load the ARFF dataset.
3. Inspect the data, class distribution, feature distributions, data types, and missing values.
4. Separate the input features and target variable.
5. Split the data into training and test sets using an **80/20 stratified split**.
6. Set up **5-fold `StratifiedKFold` cross-validation** so that each fold preserves the class distribution.
7. Create a stratified subset containing **30% of the training data**. This subset is used only for hyperparameter tuning to reduce search time; the test set is not used during tuning.
8. Define the parameter distributions for all four classifiers and run `RandomizedSearchCV` with 10 sampled parameter combinations per model by default.
9. Track **Average Precision** (`pr_auc`) and **F1-score** (`f1`) during cross-validation. Use `refit="pr_auc"` so that the best estimator is selected by Average Precision.
10. Refit each tuned estimator on the full training set and evaluate both baseline and tuned models on the held-out test set.
11. Measure fitting, prediction, and hyperparameter-tuning times. Collect the metrics, timings, cross-validation scores, and best parameters in `final_df` and compare the models using plots.

## Evaluation metrics

The main metrics are:

- **PR-AUC / Average Precision (`pr_auc`)** — the primary metric used to select the best model during hyperparameter tuning. In this notebook, `pr_auc` is calculated with scikit-learn's `average_precision_score` (Average Precision, or AP).
- **F1-score (`f1`)** — the harmonic mean of precision and recall; used as a secondary tuning metric and reported for the test set.

The notebook also reports **precision**, **recall**, and **ROC-AUC**. Accuracy is not used as the main metric because the strong class imbalance can make it misleading: a classifier that predicts every transaction as legitimate would still achieve approximately 99.83% accuracy on this dataset.

> **Metric note:** Average Precision is used as the PR-curve summary in this project. It is not necessarily identical to the trapezoidal area under a precision-recall curve.

## Results

The notebook stores the held-out test metrics and runtime measurements in `final_df`. The table below is provided for recording the results after running the notebook. No metric values are pre-filled because they depend on the completed run and execution environment.

| Model | Version | Test PR-AUC (AP) | Test F1 | Fit time (s) | Prediction time (s) | Tuning time (s) |
|---|---|---:|---:|---:|---:|---:|
| DecisionTreeClassifier | Baseline | 0.6309 | 0.7940 | 34.8259 | 0.0204 | N/A |
| DecisionTreeClassifier | Tuned | 0.7297 | 0.8404 | 1.2364 | 0.0074 | 52.8072 |
| RandomForestClassifier | Baseline | 0.8925 | 0.9022 | 408.5342 | 0.8083 | N/A |
| RandomForestClassifier | Tuned | 0.8723 | 0.8515 | 204.6453 | 0.3065 | 777.8694 |
| AdaBoostClassifier | Baseline | 0.7812 | 0.7475 | 113.9735 | 0.2510 | N/A |
| AdaBoostClassifier | Tuned | 0.8775 | 0.8817 | 327.0995 | 0.2878 | 1929.8316 |
| HistGradientBoostingClassifier | Baseline | 0.5959 | 0.5935 | 1.8047 | 0.0509 | N/A |
| HistGradientBoostingClassifier | Tuned | 0.8493 | 0.8525 | 2.3809 | 0.1240 | 85.5758 |

For the tuned models, `final_df` also contains `cv_pr_auc`, `cv_f1`, and `best_params`. These cross-validation scores come from the tuning stage on the 30% stratified training subset, so they should be kept separate from the held-out test metrics in the table above.

## Interpretation

Because the dataset is highly imbalanced, **PR-AUC (Average Precision)** and **F1-score** provide a more informative view of fraud detection performance than accuracy alone.

- **Random Forest** uses an ensemble of trees to reduce variance through bagging. Its fitting and tuning time can be relatively high, especially when many trees and parameter combinations are evaluated.
- **AdaBoost** builds an ensemble sequentially and gives more attention to observations that previous weak learners misclassified. This can make it more sensitive to noisy observations and outliers.
- **HistGradientBoosting** uses histogram-based binning and sequentially builds trees to improve the model. Its runtime and predictive performance should be compared with the other models using the measured results from `final_df`.
- **Decision Tree** provides a useful single-model baseline for understanding whether the ensemble methods improve performance.

The final conclusion should be based on the measured test PR-AUC, F1-score, and runtime values rather than assuming that one ensemble method will always perform best.

## Llibraries and versions

- Python
- scikit-learn
- pandas
- NumPy
- SciPy
- requests
- matplotlib
- seaborn

`pathlib` and `time` are part of Python's standard library and do not need to be installed separately.

## Setup and execution

Install the required dependencies:

```bash
pip install scikit-learn pandas numpy scipy requests matplotlib seaborn jupyter
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and run its cells from top to bottom. The dataset is downloaded from OpenML by the notebook using `requests` and saved under `/data`. Make sure the environment has an internet connection and permission to create and write to that directory.

> [!Warning]
**Note:** `RandomizedSearchCV` can take a significant amount of time, particularly for `RandomForestClassifier`. The notebook runs hyperparameter tuning on a stratified 30% subset of the training data and constrains `max_depth` in the Random Forest search space to keep the benchmark more manageable. Actual runtimes depend on the machine and available CPU resources.
