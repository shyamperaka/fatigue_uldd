# 100% Leak-Free Strictly Nested 19-Driver Real-Only Tables (`adam` Solver)

All results below are evaluated strictly on the **19 real drivers (`N = 2,754` windows, 15 features)** with:
- `SimpleImputer(median)` + `StandardScaler()` inside an sklearn `Pipeline` for every inner `GroupKFold(6)` fold (no inner-fold preprocessing leakage).
- Independent `GridSearchCV` / `RandomizedSearchCV` (`GroupKFold(6)`) inside each of the 19 outer 18-driver LOSO training folds (no hyperparameter selection leakage).

**Table X. Hyperparameter search spaces and most frequently selected values across the 19 outer folds**

| Model | Parameter | Before optimisation (Default) | After optimisation (Nested `GroupKFold(6)` mode across 19 folds) |
| :--- | :--- | :--- | :--- |
| **ANN** | `hidden_layer_sizes` | `(100,)` | `(16,)` (15/19 folds; searched `{(16, 8), (16,)}`) |
| | `activation` | `relu` | `tanh` (11/19 folds; searched `{relu, tanh}`) |
| | `alpha` | `0.0001` | `1.0` (11/19 folds; searched `{1e-4, 0.01, 0.1, 1.0}`) |
| | `solver` / `max_iter` | `adam` / `200` | `adam` / `200` |
| **XGBoost** | `n_estimators` / `max_depth` | `100` / `6` | `200` (18/19) / `2` (17/19) |
| | `learning_rate` / `min_child_weight` | `0.3` / `1` | `0.05` (11/19) / `10` (8/19) |
| | `subsample` / `colsample_bytree` | `1.0` / `1.0` | `0.7` (7/19) / `0.8` (14/19) |
| | `reg_alpha` / `reg_lambda` | `0` / `1.0` | `1.0` (16/19) / `10.0` (13/19) |
| **Hybrid** | Stage-1 ANN (OOF `GroupKFold(6)`) | Default `MLPClassifier` | Nested-best `MLPClassifier` (`adam`, `max_iter=200`) |
| | Stage-2 XGBoost | Default `XGBClassifier` | `n_estimators=200` (16/19), `max_depth=2` (16/19), `lr=0.05` (11/19), `mcw=10` (10/19), `sub=0.8` (15/19), `col=0.8` (12/19), `reg_alpha=1.0` (16/19), `reg_lambda=10.0` (15/19) |

---

**Table Y. Classification performance before and after strictly nested optimisation (19 Real Drivers)**

| Model | Metric | Before optimisation | After optimisation |
| :--- | :--- | :---: | :---: |
| **ANN** (`thr=0.50`) | Accuracy (%) | 76.83 | 75.71 |
| | Precision (%) | 86.36 | 86.38 |
| | Recall (%) | 65.47 | 62.87 |
| | F1-score | 0.7448 | 0.7277 |
| | Specificity (%) | 88.96 | 89.41 |
| **XGBoost** (`thr=0.50`) | Accuracy (%) | 75.60 | **79.05** |
| | Precision (%) | 83.66 | **91.30** |
| | Recall (%) | 65.54 | 65.68 |
| | F1-score | 0.7350 | 0.7640 |
| | Specificity (%) | 86.34 | **93.32** |
| **Hybrid ANN–XGBoost** (`thr=0.45`) | Accuracy (%) | 74.26 | **78.98** |
| | Precision (%) | 82.09 | 88.92 |
| | Recall (%) | 64.14 | **67.72** |
| | F1-score | 0.7201 | **0.7689** |
| | Specificity (%) | 85.06 | 90.99 |

- **Significance (`Hybrid_After` vs. `Hybrid_Before`):** `p_McNemar = 1.02e-14`, `p_Wilcoxon = 0.0130`.
