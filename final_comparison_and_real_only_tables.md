# Leak-Free Real-Only (19 Drivers, Zero Synthetic Data) Hyperparameter & Performance Tables

All results below are evaluated strictly on the **19 real drivers (`N = 2,754` windows, 15 features, zero synthetic data)** with `SimpleImputer` and `StandardScaler` fit strictly inside each LOSO training fold, and **6-fold `GroupKFold` out-of-fold (OOF) Stage-1 predictions** for the Hybrid model to eliminate in-sample Stage-1 overfitting.

**Table X. Hyperparameter configurations before and after optimisation (Real-Only, Zero Synthetic Data)**

| Model | Hyperparameter | Before optimisation | After optimisation |
| :--- | :--- | :--- | :--- |
| **ANN** | Learning rate | `0.001` (`constant`, default) | `0.001` (`constant`, default) |
| | Hidden-layer configuration | `(100,)` (default) | `(16, 8)` |
| | Number of epochs | `200` (`max_iter=200`, default) | `200` (`max_iter=200`) |
| | Batch size | `auto` (`min(200, n_samples)`, default) | `auto` (`min(200, n_samples)`, default) |
| | Activation function | `relu` (default) | `relu` |
| | Optimiser | `adam` (default) | `adam` (default) |
| | Dropout rate | N/A (not supported in `MLPClassifier`) | N/A (not supported in `MLPClassifier`) |
| | Other relevant parameter | `alpha=0.0001`, `random_state=42` | `alpha=0.0001`, `random_state=42` |
| **XGBoost** | `n_estimators` | `100` (default) | `300` |
| | `max_depth` | `6` (default) | `3` |
| | `learning_rate` | `0.3` (default) | `0.05` |
| | `min_child_weight` | `1` (default) | `10` |
| | `subsample` | `1.0` (default) | `0.6` |
| | `colsample_bytree` | `1.0` (default) | `1.0` |
| | `reg_alpha` | `0` (default) | `0.5` |
| | `reg_lambda` | `1.0` (default) | `5.0` |
| **Hybrid** | ANN-related parameter | Stage-1 `MLP(16, 8)`, `relu`, `alpha=0.0001` (in-sample `ptr`) | Stage-1 `MLP(16, 8)`, `tanh`, `alpha=0.1` (**OOF `GroupKFold(6)` `ptr`**) |
| | XGBoost-related parameter | Stage-2 `XGB_P` (`depth=3`, `lr=0.05`, `mcw=10`, `rl=5.0`) | Stage-2 regularized XGBoost (`depth=2`, `lr=0.03`, `mcw=15`, `rl=10.0`, `sub=0.7`, `col=0.8`) |
| | Other hybrid parameter | `thr=0.45`, `15` features + 1 ANN prob, Real-Only | `thr=0.45`, `15` features + 1 OOF ANN prob, Real-Only |

---

**Table Y. Classification performance before and after optimisation (19 Real Drivers, Zero Synthetic Data)**

| Model | Metric (%) | Before optimisation | After optimisation |
| :--- | :--- | :---: | :---: |
| **ANN** | Accuracy | 76.83 | 77.92 |
| | Precision | 86.36 | 87.07 |
| | Recall | 65.47 | 67.23 |
| | F1-score | 0.7448 | 0.7587 |
| | Specificity | 88.96 | 89.34 |
| **XGBoost** | Accuracy | 75.60 | 77.71 |
| | Precision | 83.66 | 87.00 |
| | Recall | 65.54 | 66.81 |
| | F1-score | 0.7350 | 0.7558 |
| | Specificity | 86.34 | 89.34 |
| **Hybrid ANN–XGBoost** | Accuracy | 75.67 | 80.17 |
| | Precision | 81.49 | 89.89 |
| | Recall | 68.42 | 69.41 |
| | F1-score | 0.7439 | 0.7833 |
| | Specificity | 83.41 | 91.67 |

## Reproducible Script & Output
- Script: `run_real_only_hybrid_final.py`
- Results CSV: `frozen_revision_outputs/real_only_hybrid_final_table_y.csv`
- Significance JSON: `frozen_revision_outputs/real_only_hybrid_final_sig.json`
