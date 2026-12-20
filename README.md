# Reproducible 19-Driver Real-Only Package (`adam` Solver, 100% Leak-Free Nested LOSO)

This folder is a self-contained, reproducible package for the **19-driver Real-Only LOSO** evaluation (`N = 2,754` windows, 15 features).

## 1. Zero-Leakage Protocol
1. **Inner-fold preprocessing:** `SimpleImputer(median)` and `StandardScaler()` are wrapped inside an sklearn `Pipeline` passed to `GroupKFold(6)` CV and `cross_val_predict`, so every inner fold fits preprocessing strictly on its own inner training drivers.
2. **True nested hyperparameter optimisation:** `GridSearchCV` (ANN) and `RandomizedSearchCV` (XGBoost & Stage-2 Hybrid) run independently inside each of the 19 outer 18-driver LOSO training folds.

## 2. How to Run on Any PC
```bash
pip install numpy pandas scipy scikit-learn xgboost
cd reproducible_real_only_adam_package
python3 run_real_only_hybrid_final.py
```

## 3. Verified Output (`run_real_only_hybrid_final.py`, 19 Real Drivers, `adam` Solver)

| Model | Thr | Accuracy (%) [95% CI] | Bal. Acc (%) | Prec (%) | Rec (%) | Spec (%) | F1 | MCC | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid ANN–XGBoost (Nested OOF)** | 0.45 | 78.98 [71.86, 85.67] | 79.36 | 88.92 | **67.72** | 90.99 | **0.7689** | 0.6007 | **0.8399** |
| **Standalone XGBoost (Nested)** | 0.50 | **79.05** [71.42, 86.17] | **79.50** | **91.30** | 65.68 | **93.32** | 0.7640 | **0.6102** | 0.8377 |
| **Standalone ANN (Nested)** | 0.50 | 75.71 [67.95, 83.20] | 76.14 | 86.38 | 62.87 | 89.41 | 0.7277 | 0.5395 | 0.7816 |

- **Significance (`Hybrid_After` `78.98%` vs. `Hybrid_Before` `74.26%`):** `p_McNemar = 1.02e-14`, `p_Wilcoxon = 0.0130`.
