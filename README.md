# 🛡️ FinGuard AI - Customer Churn & Credit Risk Predictor

Supervised-learning project focused on **feature engineering, imbalanced classification and risk scoring**.
Analysts can upload a CSV of customers or test one account and get a **risk probability, a Low/Medium/High band, and the key risk drivers**.

Two tasks are included (pick one in the app sidebar, or use just one for your practical):

| Task | Target | Positive rate |
|---|---|---|
| `churn`  - will the customer leave? | `churn` | ~16% |
| `credit` - will the borrower default? | `default` | ~9% |

---

## 1. Setup (VS Code)

```bash
# open the finguard-ai folder in VS Code, then in the integrated terminal:
python -m venv .venv
.venv\Scripts\activate          # Windows      (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Select the `.venv` interpreter in VS Code (Ctrl+Shift+P → *Python: Select Interpreter*).

## 2. Run it

The folder already contains generated data and trained models, so you can launch the app immediately:

```bash
streamlit run app.py
```

To regenerate / retrain from scratch:

```bash
python generate_data.py                 # creates messy, imbalanced demo data in data/
python train.py --task churn            # trains 3 models, saves models/ and reports/
python train.py --task credit
```

> If you see a scikit-learn version warning when loading the models, just re-run the two `train.py` commands.

### Useful training options (great for experiments in your report)

```bash
python train.py --imbalance none          # NO imbalance handling -> watch recall collapse
python train.py --imbalance class_weight  # class weights instead of SMOTE
python train.py --imbalance smote         # default
python train.py --tune                    # RandomizedSearchCV hyper-parameter tuning
python train.py --data my_file.csv        # your own dataset (update src/config.py first)
```

---

## 2b. Login

The app opens on a **login screen**. On the first run a demo account is created automatically:

| Username | Password |
|---|---|
| `admin` | `admin123` |

New users can create an account on the **Register** tab. Accounts are stored in a small SQLite file (`data/finguard.db`, created automatically; SQLite comes with Python). Passwords are stored as **salted PBKDF2-SHA256 hashes**, never as plain text. Use **Log out** in the sidebar to sign out. To reset all accounts, delete `data/finguard.db`.

> Uploaded customer files are still processed in memory only and are not stored. Only user accounts are saved.

---

## 3. Project structure

```
finguard-ai/
├── app.py               Streamlit app (4 pages: EDA, Model comparison, Bulk scoring, Single customer)
├── train.py             Trains + evaluates Logistic Regression, Decision Tree, Gradient Boosting
├── generate_data.py     Creates the demo datasets (with missing values, outliers, duplicates)
├── requirements.txt
├── src/
│   ├── config.py        Column definitions per task + app form specs   <- edit to use your own data
│   ├── data.py          Data cleaning + feature engineering            <- edit to add features
│   ├── pipeline.py      Imputation, outlier capping, scaling, encoding, SMOTE, model definitions
│   ├── explain.py       Global feature importance + per-customer risk drivers
│   └── auth.py          Login / register (SQLite + hashed passwords)
├── data/                CSV files (training data + sample upload files) + finguard.db (user accounts, auto-created)
├── models/<task>/       Saved pipelines (.joblib), meta.json, test predictions
└── reports/<task>/      PNG figures ready to paste in your practical report
```

## 4. How each project requirement is met

| Requirement | Where |
|---|---|
| **Data cleaning** (text→numeric, negatives, whitespace, duplicates, missing values, outliers) | `src/data.py → clean_data`, `src/pipeline.py` (median/mode imputation, `Winsorizer`) |
| **Feature engineering** | `src/data.py` - activity change, debt-to-income, tenure group, warning flags, etc. |
| **Categorical encoding** | `OneHotEncoder` in `build_preprocessor` |
| **Feature scaling** | `StandardScaler` in `build_preprocessor` |
| **Imbalanced classification** | SMOTE (inside the pipeline, train folds only) or `class_weight` - switch with `--imbalance` |
| **3 models** | Logistic Regression, Decision Tree, Gradient Boosting (`get_models`) |
| **Metrics** | Precision, Recall, F1, ROC-AUC (+ PR-AUC, 5-fold CV AUC), Confusion Matrix |
| **Risk scoring** | `predict_proba` → probability → Low / Medium / High bands (sliders in sidebar) |
| **Key risk drivers** | Global: coefficients / feature importances. Per customer: what-if analysis in `explain.py` |
| **Upload + single test** | "Bulk scoring" and "Single customer" pages |
| **Login** | `src/auth.py` + login screen in `app.py` |

### Design choices worth mentioning in your viva

- **No data leakage:** the train/test split happens first (`stratify=y`); imputation values, outlier limits, scaler and encoder are all fitted on the training data only because they live inside one `Pipeline`. SMOTE is part of that pipeline, so it only ever touches training folds.
- **Same code for training and prediction:** `prepare()` is used for training, bulk upload and single-customer scoring, so there is no train/serve mismatch.
- **Robust to messy uploads:** missing columns, blanks, negatives and unseen categories are handled instead of crashing.
- **Per-customer drivers:** for each attribute we replace it with the typical (median / most common) value, re-score, and measure the probability change. Positive = pushes risk up. It works for any model and is similar in spirit to SHAP.

---

## 5. Results you should get (default settings)

| Task | Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Churn | Logistic Regression | 0.375 | 0.798 | 0.510 | 0.850 |
| Churn | Decision Tree | 0.357 | 0.590 | 0.445 | 0.764 |
| Churn | Gradient Boosting | 0.544 | 0.463 | 0.500 | 0.846 |
| Credit | Logistic Regression | 0.399 | 0.832 | 0.539 | 0.923 |
| Credit | Decision Tree | 0.563 | 0.626 | 0.593 | 0.876 |
| Credit | Gradient Boosting | 0.681 | 0.579 | 0.626 | 0.909 |

**How to read this:** Logistic Regression catches the most positives (highest recall) and has the best AUC; Gradient Boosting is more *precise* (fewer false alarms) and gets the best F1 on credit. Neither is "always best" - which one you choose depends on the business cost of a missed case vs. a false alarm. Use the threshold slider on the *Model comparison* page to demonstrate this trade-off.

Numbers will differ slightly if you regenerate data with another seed. That is normal; report what *your* run produces.

---

## 6. Using a real dataset (Kaggle / UCI)

1. Put the CSV in `data/`.
2. In `src/config.py`, change `data_path`, `target`, and list your columns under `numeric` / `categorical` (with form defaults).
3. In `src/data.py`, add a function for your task's engineered features and register it in `_ENGINEERS`.
4. `python train.py --task <yourtask>`.

Good options: *Telco Customer Churn* (Kaggle), *Bank Customer Churn* (Kaggle), *Give Me Some Credit* (Kaggle), *German Credit* (UCI).

> Note: the included data is **synthetic** (generated by `generate_data.py`). State this clearly in your report, or swap in a real dataset using the steps above.

---

## 7. Quick viva cheat-sheet

- **Why not accuracy?** With 15% churn, predicting "nobody churns" gives 85% accuracy but 0% recall.
- **Precision vs recall?** Precision = of flagged customers, how many were truly risky. Recall = of all risky customers, how many we caught. Lowering the threshold raises recall and lowers precision.
- **ROC-AUC?** Probability that a random positive is ranked above a random negative; threshold-independent.
- **Why scale features?** Needed for Logistic Regression (and distance-based models); trees don't need it but it does no harm.
- **Why one-hot encoding?** Categories have no order; label encoding would imply a fake ranking.
- **What is SMOTE?** Creates synthetic minority examples by interpolating between neighbours. Apply it to training data only.
- **Boosting vs bagging?** Boosting builds trees sequentially, each correcting the previous errors; bagging (random forest) builds independent trees and averages.
- **Overfitting signs?** Large gap between train and test / CV scores; a deep decision tree is the classic example.
