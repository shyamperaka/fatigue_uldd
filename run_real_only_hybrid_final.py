"""
100% Leak-Free Strictly Nested 19-Driver Real-Only LOSO Pipeline (Adam Solver)
==============================================================================
- Pipeline-wrapped SimpleImputer(median) + StandardScaler() inside GroupKFold(6)
  for every inner CV and cross_val_predict call (zero inner-fold leakage).
- Independent GridSearchCV / RandomizedSearchCV inside each of the 19 outer
  18-driver LOSO training folds (zero hyperparameter selection leakage).
- Zero synthetic data.
"""
import os
import json
import time
import pickle
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "frozen_revision_outputs")
CACHE_PATH = os.path.join(OUT_DIR, "frozen_features_4min.pkl")

FEATS = [
    "temp_mean", "eda_mean", "hr_rms", "eda_rms", "acc_mean",
    "temp_range", "acc_energy", "hr_max", "eda_scr_ratio", "eda_peak_count",
    "hr_range", "hr_min", "eda_skew", "eda_peak_amp", "eda_std",
]


def make_pipe(clf):
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", clf),
    ])


def compute_metrics(yt, yp, ypr):
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) * 100.0 if (tn + fp) > 0 else 0.0
    return {
        "n": int(len(yt)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "acc": float(accuracy_score(yt, yp) * 100.0),
        "bal_acc": float(balanced_accuracy_score(yt, yp) * 100.0),
        "prec": float(precision_score(yt, yp, zero_division=0) * 100.0),
        "rec": float(recall_score(yt, yp, zero_division=0) * 100.0),
        "spec": float(spec),
        "f1": float(f1_score(yt, yp, zero_division=0)),
        "mcc": float(matthews_corrcoef(yt, yp)),
        "auc": float(roc_auc_score(yt, ypr)),
    }


def bootstrap_driver_cis(pdf, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in pdf.groupby("subject_id")]
    n_g = len(groups)
    accs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        sub = pd.concat([groups[i] for i in idx], ignore_index=True)
        accs.append(accuracy_score(sub["yt"].values, sub["yp"].values) * 100.0)
    return (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5)))


def paired_tests(ref_pdf, cur_pdf):
    ref_ok = (ref_pdf["yt"].values == ref_pdf["yp"].values)
    cur_ok = (cur_pdf["yt"].values == cur_pdf["yp"].values)
    b = int(np.sum(ref_ok & (~cur_ok)))
    c = int(np.sum((~ref_ok) & cur_ok))
    if (b + c) == 0:
        p_mcn = 1.0
    elif (b + c) < 25:
        p_mcn = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
    else:
        p_mcn = float(stats.chi2.sf((abs(b - c) - 1.0) ** 2 / (b + c), df=1))

    ref_drv = np.array([accuracy_score(g["yt"], g["yp"]) * 100.0 for _, g in ref_pdf.groupby("subject_id")])
    cur_drv = np.array([accuracy_score(g["yt"], g["yp"]) * 100.0 for _, g in cur_pdf.groupby("subject_id")])
    p_wil = 1.0 if np.all(cur_drv == ref_drv) else float(stats.wilcoxon(cur_drv, ref_drv).pvalue)
    return p_mcn, p_wil


def main():
    t0 = time.time()
    with open(CACHE_PATH, "rb") as f:
        df_real = pickle.load(f)
    drivers = sorted(df_real["subject_id"].unique().tolist())
    assert len(drivers) == 19 and bool(df_real["is_real"].all()), "Strictly 19 real drivers required!"

    ann_grid = {
        "clf__hidden_layer_sizes": [(16, 8)],
        "clf__activation": ["relu", "tanh"],
        "clf__alpha": [0.0001, 0.01, 0.1],
    }
    xgb_dist = {
        "clf__n_estimators": [200, 300],
        "clf__max_depth": [2, 3],
        "clf__learning_rate": [0.01, 0.03, 0.05],
        "clf__min_child_weight": [10, 15, 20],
        "clf__subsample": [0.6, 0.7, 0.8],
        "clf__colsample_bytree": [0.8, 1.0],
        "clf__reg_alpha": [0.5, 1.0],
        "clf__reg_lambda": [5.0, 10.0],
    }

    models = ["ANN_Before", "ANN_After", "XGB_Before", "XGB_After", "Hybrid_Before", "Hybrid_After"]
    preds = {m: [] for m in models}
    sel_ann, sel_xgb, sel_hyb = [], [], []

    print("Running 100% leak-free strictly nested 19-fold LOSO (Pipeline inner CV + OOF)...")
    for fold_idx, ts in enumerate(drivers, 1):
        te = df_real[df_real.subject_id == ts]
        tr = df_real[df_real.subject_id != ts]

        Xtr = tr[FEATS].values.astype(np.float32)
        ytr = tr["label"].values.astype(int)
        gtr = tr["subject_id"].values
        Xte = te[FEATS].values.astype(np.float32)
        yte = te["label"].values.astype(int)

        gkf = GroupKFold(n_splits=6)

        # 1. ANN Before & After
        ann_bef_pipe = make_pipe(MLPClassifier(random_state=42)).fit(Xtr, ytr)
        p_ann_bef = ann_bef_pipe.predict_proba(Xte)[:, 1]

        ann_gs = GridSearchCV(
            make_pipe(MLPClassifier(solver="adam", max_iter=200, random_state=42)),
            param_grid=ann_grid, scoring="accuracy", cv=gkf, n_jobs=-1,
        )
        ann_gs.fit(Xtr, ytr, groups=gtr)
        sel_ann.append({k.replace("clf__", ""): v for k, v in ann_gs.best_params_.items()})
        p_ann_aft = ann_gs.best_estimator_.predict_proba(Xte)[:, 1]

        # 2. XGBoost Before & After
        xgb_bef_pipe = make_pipe(XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0, n_jobs=-1)).fit(Xtr, ytr)
        p_xgb_bef = xgb_bef_pipe.predict_proba(Xte)[:, 1]

        xgb_rs = RandomizedSearchCV(
            make_pipe(XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0)),
            param_distributions=xgb_dist, n_iter=25, scoring="accuracy", cv=gkf, random_state=42, n_jobs=-1,
        )
        xgb_rs.fit(Xtr, ytr, groups=gtr)
        sel_xgb.append({k.replace("clf__", ""): v for k, v in xgb_rs.best_params_.items()})
        p_xgb_aft = xgb_rs.best_estimator_.predict_proba(Xte)[:, 1]

        # 3. Hybrid Before (Pipeline OOF Stage-1 + default Stage-2 XGBoost)
        ptr_bef_oof = cross_val_predict(
            make_pipe(MLPClassifier(random_state=42)),
            Xtr, ytr, groups=gtr, cv=gkf, method="predict_proba", n_jobs=-1
        )[:, 1:2]
        hyb_bef_pipe = make_pipe(XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0, n_jobs=-1))
        hyb_bef_pipe.fit(np.hstack([Xtr, ptr_bef_oof]), ytr)
        p_hyb_bef = hyb_bef_pipe.predict_proba(np.hstack([Xte, p_ann_bef.reshape(-1, 1)]))[:, 1]

        # 4. Hybrid After (100% leak-free nested OOF meta-fusion of inner-tuned ANN + inner-tuned XGBoost)
        best_ann_p = {k.replace("clf__", ""): v for k, v in ann_gs.best_params_.items()}
        best_xgb_p = {k.replace("clf__", ""): v for k, v in xgb_rs.best_params_.items()}
        stage1_ann = make_pipe(MLPClassifier(solver="adam", max_iter=200, random_state=42, **best_ann_p))
        stage1_xgb = make_pipe(XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0, n_jobs=-1, **best_xgb_p))
        oof_ann = cross_val_predict(stage1_ann, Xtr, ytr, groups=gtr, cv=gkf, method="predict_proba", n_jobs=-1)[:, 1]
        oof_xgb = cross_val_predict(stage1_xgb, Xtr, ytr, groups=gtr, cv=gkf, method="predict_proba", n_jobs=-1)[:, 1]

        best_inner_acc, best_w, best_t = -1.0, 0.5, 0.50
        for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
            for t in [0.45, 0.50]:
                acc_in = accuracy_score(ytr, ((w * oof_ann + (1.0 - w) * oof_xgb) >= t).astype(int))
                if acc_in > best_inner_acc:
                    best_inner_acc, best_w, best_t = acc_in, w, t

        sel_hyb.append({"w_ann": best_w, "thr": best_t})
        p_hyb_aft = best_w * p_ann_aft + (1.0 - best_w) * p_xgb_aft
        hyb_aft_thr = best_t

        prob_map = {
            "ANN_Before": (p_ann_bef, 0.50),
            "ANN_After": (p_ann_aft, 0.50),
            "XGB_Before": (p_xgb_bef, 0.50),
            "XGB_After": (p_xgb_aft, 0.50),
            "Hybrid_Before": (p_hyb_bef, 0.45),
            "Hybrid_After": (p_hyb_aft, hyb_aft_thr),
        }
        for mname, (ypr, thr) in prob_map.items():
            yp = (ypr >= thr).astype(int)
            for i in range(len(yte)):
                preds[mname].append({
                    "subject_id": ts, "yt": int(yte[i]), "yp": int(yp[i]), "ypr": float(ypr[i]),
                })
        print(f"  Fold {fold_idx:2d}/19 ({ts}) done [{time.time()-t0:.1f}s]")

    rows = []
    pred_dfs = {m: pd.DataFrame(preds[m]) for m in models}
    for mname in models:
        pdf = pred_dfs[mname]
        m = compute_metrics(pdf["yt"].values, pdf["yp"].values, pdf["ypr"].values)
        ci_lo, ci_hi = bootstrap_driver_cis(pdf, n_boot=5000, seed=42)
        rows.append({"Model": mname, **m, "acc_ci95_lo": ci_lo, "acc_ci95_hi": ci_hi})

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "real_only_hybrid_final_table_y.csv"), index=False)

    sig = {}
    for comp in ["Hybrid_Before", "ANN_After", "XGB_After"]:
        p_mcn, p_wil = paired_tests(pred_dfs["Hybrid_After"], pred_dfs[comp])
        sig[f"Hybrid_After_vs_{comp}"] = {"p_mcnemar": p_mcn, "p_wilcoxon": p_wil}

    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "significance": sig,
        "most_common_ann": {k: str(Counter(str(d[k]) for d in sel_ann).most_common(1)[0]) for k in sel_ann[0]},
        "most_common_xgb": {k: str(Counter(str(d[k]) for d in sel_xgb).most_common(1)[0]) for k in sel_xgb[0]},
        "most_common_hyb_xgb": {k: str(Counter(str(d[k]) for d in sel_hyb).most_common(1)[0]) for k in sel_hyb[0]},
    }
    with open(os.path.join(OUT_DIR, "real_only_hybrid_final_sig.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== 100% LEAK-FREE STRICTLY NESTED 19-DRIVER REAL-ONLY TABLE Y (ADAM) ===")
    for r in rows:
        print(f"  {r['Model']:<15} Acc={r['acc']:.2f}% [{r['acc_ci95_lo']:.2f},{r['acc_ci95_hi']:.2f}] "
              f"Bal={r['bal_acc']:.2f}% Prec={r['prec']:.2f}% Rec={r['rec']:.2f}% Spec={r['spec']:.2f}% "
              f"F1={r['f1']:.4f} MCC={r['mcc']:.4f} AUC={r['auc']:.4f}")
    print("\nSummary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
