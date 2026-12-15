"""
Train + evaluate the three models and save everything the app needs.

    python train.py                          # churn task, SMOTE
    python train.py --task credit            # loan-default task
    python train.py --imbalance class_weight # use class weights instead of SMOTE
    python train.py --imbalance none         # no imbalance handling (to show why it's needed!)
    python train.py --tune                   # RandomizedSearchCV hyper-parameter tuning
    python train.py --data path/to/my.csv    # use your own CSV (columns must match src/config.py)

Outputs
    models/<task>/*.joblib            fitted pipelines (preprocessing + model)
    models/<task>/meta.json           metrics, confusion matrices, importances, reference values
    models/<task>/test_predictions.csv  true labels + predicted probabilities on the test set
    reports/<task>/*.png              figures for your practical report
"""
import argparse
import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split

from src.config import RANDOM_STATE, TASKS
from src.data import load_training_data, raw_columns
from src.explain import build_reference, global_importance
from src.pipeline import IMBALANCE_MODES, PARAM_GRIDS, get_models, make_pipeline


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def evaluate(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def save_report_figures(task, cfg, y_test, probas, results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    event = cfg["event"]

    # 1) ROC curves
    plt.figure(figsize=(6, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['metrics']['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random guess")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title(f"ROC curves - {cfg['title']}"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(f"{out_dir}/roc_curves.png", dpi=150); plt.close()

    # 2) Confusion matrices
    fig, axes = plt.subplots(1, len(results), figsize=(4.5 * len(results), 4))
    for ax, (name, r) in zip(np.atleast_1d(axes), results.items()):
        cm = np.array(r["metrics"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=14,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: No", f"Pred: {event}"]); ax.set_yticklabels(["Actual: No", f"Actual: {event}"])
        ax.set_title(name)
    plt.tight_layout(); plt.savefig(f"{out_dir}/confusion_matrices.png", dpi=150); plt.close()

    # 3) Metric comparison bars
    metrics = ["precision", "recall", "f1", "roc_auc"]
    df = pd.DataFrame({n: {m: r["metrics"][m] for m in metrics} for n, r in results.items()}).T
    df.plot(kind="bar", figsize=(8, 4.5), rot=0)
    plt.ylim(0, 1); plt.title("Model comparison"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(f"{out_dir}/model_comparison.png", dpi=150); plt.close()

    # 4) Top risk drivers per model
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 5))
    for ax, (name, r) in zip(np.atleast_1d(axes), results.items()):
        top = r["importance"][:10][::-1]
        ax.barh([t["feature"] for t in top], [t["importance"] for t in top], color="#d9534f")
        ax.set_title(f"Top drivers - {name}")
    plt.tight_layout(); plt.savefig(f"{out_dir}/risk_drivers.png", dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), default="churn")
    ap.add_argument("--data", default=None, help="CSV path (defaults to the task's data_path)")
    ap.add_argument("--imbalance", choices=IMBALANCE_MODES, default="smote")
    ap.add_argument("--tune", action="store_true", help="run RandomizedSearchCV for each model")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--no-cv", action="store_true", help="skip 5-fold cross-validation (faster)")
    args = ap.parse_args()

    cfg = TASKS[args.task]
    path = args.data or cfg["data_path"]
    if not os.path.exists(path):
        raise SystemExit(f"Data file '{path}' not found. Run `python generate_data.py` first "
                         f"or pass --data your_file.csv")

    # ---------------- load + clean + engineer ----------------
    X, y, df_clean = load_training_data(path, args.task)
    print(f"\n=== {cfg['title']} | {len(X)} rows after removing duplicates | imbalance={args.imbalance} ===")
    print(f"Class balance: {y.value_counts().to_dict()}  ({y.mean():.1%} positive)")

    # ---------------- stratified split (BEFORE any resampling) ----------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=RANDOM_STATE)

    out_dir = f"models/{args.task}"
    os.makedirs(out_dir, exist_ok=True)

    results, probas = {}, {}
    for name, model in get_models(args.imbalance).items():
        t0 = time.time()
        pipe = make_pipeline(X_train, model, args.imbalance)

        if args.tune:
            search = RandomizedSearchCV(pipe, PARAM_GRIDS[name], n_iter=8, scoring="roc_auc",
                                        cv=3, random_state=RANDOM_STATE, n_jobs=-1)
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        else:
            pipe.fit(X_train, y_train)
            best_params = {}

        proba = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, proba)

        cv_auc = None
        if not args.no_cv:
            cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
            cv_auc = float(cross_val_score(make_pipeline(X_train, model, args.imbalance), X_train, y_train,
                                           cv=cv, scoring="roc_auc", n_jobs=-1).mean())

        file = f"{slug(name)}.joblib"
        joblib.dump(pipe, f"{out_dir}/{file}")
        results[name] = {"file": file, "metrics": metrics, "cv_roc_auc": cv_auc,
                         "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()},
                         "importance": global_importance(pipe, 15)}
        probas[name] = proba
        print(f"  {name:20s} P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f} "
              f"AUC={metrics['roc_auc']:.3f}" + (f" CV-AUC={cv_auc:.3f}" if cv_auc else "")
              + f"  [{time.time() - t0:.1f}s]")

    best = max(results, key=lambda n: results[n]["metrics"]["roc_auc"])

    # ---------------- save everything the app needs ----------------
    meta = {
        "task": args.task, "target": cfg["target"], "imbalance": args.imbalance, "tuned": bool(args.tune),
        "n_rows": int(len(X)), "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "class_balance": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
        "best_model": best,
        "raw_columns": raw_columns(args.task),
        "reference": build_reference(df_clean, args.task),
        "models": results,
    }
    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=float)
    pd.DataFrame({"y_true": y_test.to_numpy(), **{n: p for n, p in probas.items()}}) \
        .to_csv(f"{out_dir}/test_predictions.csv", index=False)

    save_report_figures(args.task, cfg, y_test, probas, results, f"reports/{args.task}")

    print(f"\nBest model by ROC-AUC: {best}")
    print(f"Saved models -> {out_dir}/   |   report figures -> reports/{args.task}/")


if __name__ == "__main__":
    main()
