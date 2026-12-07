# 💳 Credit Risk Prediction — Loan Default Classification with HistGradientBoosting

![Python](https://img.shields.io/badge/Python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-orange)
![Model](https://img.shields.io/badge/Best%20Model-HistGradientBoosting-success)
![ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.951-brightgreen)
![Streamlit](https://img.shields.io/badge/App-Streamlit-ff4b4b)
![Status](https://img.shields.io/badge/Status-Complete-informational)

An end-to-end machine learning project that predicts whether a loan applicant will **default** (`loan_status = 1`) or **repay** (`loan_status = 0`). The project covers data cleaning, exploratory analysis, outlier and error handling, leakage-safe preprocessing, model comparison, model export, and a **Streamlit web app** for interactive predictions.

The final model is a **HistGradientBoostingClassifier** wrapped in a single scikit-learn `Pipeline`, reaching a **test ROC-AUC of 0.951** and a **default-class F1 of 0.82**.

<!--
OPTIONAL: add a screenshot of your app here, then remove the comment markers.
Save the image as assets/app_screenshot.png and uncomment the line below.

![Streamlit app screenshot](assets/app_screenshot.png)

Also optional: add your deployed link, e.g.
🔗 **Live demo:** https://your-app-name.streamlit.app
-->

---

## 📑 Table of Contents

1. [Business Problem](#-business-problem)
2. [Key Results](#-key-results)
3. [Dataset](#-dataset)
4. [Project Workflow](#-project-workflow)
5. [Exploratory Data Analysis](#-exploratory-data-analysis)
6. [Data Cleaning](#-data-cleaning)
7. [Preprocessing Pipeline](#-preprocessing-pipeline)
8. [Modeling & Comparison](#-modeling--comparison)
9. [Why HistGradientBoosting?](#-why-histgradientboosting)
10. [Feature Importance](#-feature-importance)
11. [Decision Threshold & Business Use](#-decision-threshold--business-use)
12. [Streamlit App](#-streamlit-app)
13. [Repository Structure](#-repository-structure)
14. [Installation & Running](#-installation--running)
15. [Limitations & Future Work](#-limitations--future-work)
16. [Tech Stack](#-tech-stack)
17. [License & Author](#-license--author)

---

## 🎯 Business Problem

Lenders lose money when borrowers default, but rejecting too many good applicants also costs revenue. The goal of this project is to build a classifier that:

- **Identifies high-risk applicants** before a loan is approved (high recall on defaulters).
- **Keeps false alarms low** so creditworthy applicants are not wrongly rejected (high precision).
- Is **reproducible and deployable**: preprocessing and model live in one serialized pipeline that accepts raw applicant data, and is exposed through a simple web interface.

The target is imbalanced (~22% defaults), so accuracy alone is misleading. Model selection focuses on **F1 for the default class** and **ROC-AUC**.

---

## 🏆 Key Results

All metrics are on a **held-out stratified test set (20%, 6,482 loans)**. Cross-validation (4-fold, stratified) was run on the training set only.

| Model | CV F1 (default class) | CV ROC-AUC | Test ROC-AUC | Test F1 (default) | Test Precision (default) | Test Recall (default) |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.632 ± 0.006 | 0.870 ± 0.005 | 0.872 | 0.63 | 0.52 | 0.80 |
| Random Forest | 0.775 ± 0.006 | 0.925 ± 0.003 | 0.929 | 0.78 | 0.79 | 0.77 |
| **HistGradientBoosting** ⭐ | **0.809 ± 0.005** | **0.943 ± 0.005** | **0.951** | **0.82** | **0.83** | **0.81** |

**Final model test performance (HistGradientBoosting):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 — Repaid | 0.95 | 0.95 | 0.95 | 5,064 |
| 1 — Default | 0.83 | 0.81 | 0.82 | 1,418 |
| **Accuracy** | | | **0.92** | 6,482 |
| Macro avg | 0.89 | 0.88 | 0.89 | 6,482 |

The small gap between cross-validation scores and test scores (CV ROC-AUC 0.943 vs. test 0.951) indicates the model generalizes well and is not overfitting to the training folds.

---

## 📊 Dataset

**File:** `credit_risk_dataset.csv` (the public *Credit Risk Dataset*, commonly found on Kaggle)

- **Raw size:** 32,581 rows × 12 columns
- **After cleaning:** 32,409 rows
- **Target:** `loan_status` — `0` = non-default, `1` = default
- **Class balance:** ~78.1% non-default / ~21.9% default

### Data Dictionary

| Column | Type | Description |
|---|---|---|
| `person_age` | numeric | Applicant age (years) |
| `person_income` | numeric | Annual income |
| `person_home_ownership` | categorical | `RENT`, `OWN`, `MORTGAGE`, `OTHER` |
| `person_emp_length` | numeric | Employment length (years) — *2.75% missing* |
| `loan_intent` | categorical | `EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION` |
| `loan_grade` | categorical | Lender-assigned grade, `A` (best) to `G` (worst) |
| `loan_amnt` | numeric | Loan amount requested |
| `loan_int_rate` | numeric | Interest rate — *9.56% missing* |
| `loan_percent_income` | numeric | Loan amount as a fraction of income |
| `cb_person_default_on_file` | categorical | Historical default on credit bureau file (`Y` / `N`) |
| `cb_person_cred_hist_length` | numeric | Length of credit history (years) |
| `loan_status` | **target** | `1` = default, `0` = repaid |

---

## 🔄 Project Workflow

```mermaid
flowchart LR
    A[Raw CSV<br/>32,581 rows] --> B[Remove duplicates<br/>-165 rows]
    B --> C[Profiling report<br/>ydata-profiling]
    C --> D[Outlier & error<br/>detection]
    D --> E[Remove impossible records<br/>-7 rows]
    E --> F[Stratified split<br/>80 / 20]
    F --> G[Preprocessing<br/>ColumnTransformer]
    G --> H[Logistic Regression<br/>Random Forest<br/>HistGradientBoosting]
    H --> I[4-Fold Stratified CV<br/>+ Test Evaluation]
    I --> J[Best model:<br/>HistGradientBoosting]
    J --> K[Permutation importance<br/>+ export MODEL.joblib]
    K --> L[Streamlit app<br/>app.py]
```

---

## 🔍 Exploratory Data Analysis

An automated profiling report (`ydata-profiling`) was generated to `credit_risk_profiling_report.html`, followed by manual analysis of the target against each feature (KDE plots for numeric features, percentage bar charts for categorical features).

**Main findings**

- **Class imbalance:** only ~22% of loans are defaults → stratified splitting and class weighting are required.
- **Missing values:** `loan_int_rate` (9.56%) and `person_emp_length` (2.75%).
- **Strong correlations between features:**
  - `cb_person_cred_hist_length` ↔ `person_age` (0.806)
  - `loan_amnt` ↔ `loan_percent_income` (0.654)
  - `cb_person_default_on_file` ↔ `loan_grade` (0.632) and `loan_int_rate` (0.585)
- **Data-quality issues:** impossible ages (123, 144) and an employment length of 123 years, plus extreme income values (up to 6,000,000).

---

## 🧹 Data Cleaning

| Step | Action | Rows affected |
|---|---|---|
| Duplicates | Dropped exact duplicate rows | 32,581 → 32,416 (**−165**) |
| Impossible values | Removed records with `person_age ≥ 123` or `person_emp_length == 123` | 32,416 → 32,409 (**−7**) |
| Missing values | **Not** dropped — imputed inside the pipeline (median) to avoid leakage | — |
| Credit history check | Verified no record has `cb_person_cred_hist_length > person_age` | 0 found |

**Design choice:** other IQR-flagged "outliers" (e.g., ages 80–94, very high incomes, long credit histories) are plausible real-world values and were **kept**. Tree-based models are robust to them, and the linear baseline uses a `RobustScaler` to limit their influence.

---

## ⚙️ Preprocessing Pipeline

All preprocessing is built with `ColumnTransformer` and is fitted **only on training data** inside each CV fold, which prevents data leakage.

| Feature group | Columns | Transformation |
|---|---|---|
| Numeric | `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length` | `SimpleImputer(median)` → `RobustScaler` |
| Binary (ordinal) | `cb_person_default_on_file` | `OrdinalEncoder` (`N`=0, `Y`=1) |
| Nominal categorical | `person_home_ownership`, `loan_intent`, `loan_grade` | `OneHotEncoder(handle_unknown="ignore")` |

**Train/test split:** 80/20, `stratify=y`, `random_state=42` → 25,927 training rows and 6,482 test rows, with the default rate preserved at ~21.9% in both.

The exported `MODEL.joblib` is this full pipeline (preprocessing + classifier), so it accepts **raw** applicant values with no manual encoding or scaling.

---

## 🤖 Modeling & Comparison

Three models were trained inside identical pipelines and evaluated using the same 4-fold stratified CV (`random_state=42`), then once on the test set.

### 1. Logistic Regression — baseline
```python
LogisticRegression(class_weight={0: 1, 1: 4}, max_iter=1000, random_state=42)
```
A transparent baseline. It achieves high recall (0.80) but low precision (0.52), meaning many good borrowers would be flagged as risky.

### 2. Random Forest
```python
RandomForestClassifier(
    n_estimators=200, max_depth=10, min_samples_leaf=5,
    class_weight="balanced", random_state=42, n_jobs=-1,
)
```
A large improvement over the baseline (test F1 0.78, ROC-AUC 0.929), showing that non-linear interactions matter in this problem.

### 3. HistGradientBoosting — final model ⭐
```python
HistGradientBoostingClassifier(
    learning_rate=0.1, max_iter=250, max_depth=9,
    min_samples_leaf=10, class_weight="balanced", random_state=42,
)
```
Best on every metric: test ROC-AUC **0.951**, default-class F1 **0.82**, accuracy **0.92**.

---

## 🥇 Why HistGradientBoosting?

- **Best performance:** highest CV and test scores on both F1 (default class) and ROC-AUC, with the best precision/recall balance (0.83 / 0.81).
- **Stable:** CV and test scores are closely aligned, with low variance across folds.
- **Fast on tabular data:** histogram-based binning makes training quick even with many boosting iterations.
- **Native missing-value support:** handles `NaN` natively, which suits the missing `loan_int_rate` and `person_emp_length` values (imputation is still applied in the shared preprocessing for a fair comparison across models).
- **Handles class imbalance:** `class_weight="balanced"` improves detection of the minority (default) class without resampling.
- **Captures non-linear effects and interactions** (e.g., loan burden vs. income vs. loan grade) that the linear baseline cannot.

---

## 📈 Feature Importance

Computed with **permutation importance** on the test set (scoring = ROC-AUC, 10 repeats). Higher values mean a larger drop in ROC-AUC when the feature is shuffled.

| Rank | Feature | Importance (mean) | Std |
|---|---|---|---|
| 1 | `loan_percent_income` | 0.1053 | 0.0028 |
| 2 | `person_income` | 0.0906 | 0.0019 |
| 3 | `person_home_ownership` | 0.0891 | 0.0039 |
| 4 | `loan_intent` | 0.0440 | 0.0026 |
| 5 | `loan_grade` | 0.0381 | 0.0016 |
| 6 | `loan_int_rate` | 0.0329 | 0.0017 |
| 7 | `person_age` | 0.0080 | 0.0007 |
| 8 | `person_emp_length` | 0.0065 | 0.0007 |
| 9 | `loan_amnt` | 0.0052 | 0.0009 |
| 10 | `cb_person_cred_hist_length` | 0.0002 | 0.0003 |

**Takeaways:** affordability (how large the loan is relative to income), income, and housing situation are the strongest drivers of default risk. Credit history length adds almost nothing once the other features are known — it is largely explained by age.

---

## 🎚️ Decision Threshold & Business Use

The classifier outputs a default probability. The final model's class prediction uses the standard **0.5 cutoff**, which gives the balanced results shown above. In a real lending setting the threshold should be tuned to the lender's risk appetite:

- **Lower threshold** → catches more potential defaulters (higher recall) but rejects more good applicants (lower precision).
- **Higher threshold** → approves more applicants but lets more defaults through.

This trade-off was demonstrated on the baseline model in the notebook (threshold 0.45 raised recall from 0.80 to 0.82 while precision fell from 0.52 to 0.49). The same approach applies to the final model: weigh the cost of a missed default against the cost of a rejected good customer.

---

## 🖥️ Streamlit App

The trained pipeline is served through a lightweight **Streamlit** web app (`app.py`). A user enters applicant and loan details in a form and instantly receives a default-risk prediction.

**How it works**

1. `app.py` loads the saved pipeline from `code/MODEL.joblib`.
2. The form collects the 11 model features and builds a one-row DataFrame.
3. The pipeline handles imputation, scaling, and encoding internally, then returns the predicted class and the default probability.
4. The result is displayed as:
   - 🔴 **High Default Risk (Class 1)** with the default probability, or
   - 🟢 **Low Default Risk (Class 0)** with the default probability.

**Form inputs**

| Input | Widget | Allowed values / range |
|---|---|---|
| `person_age` | Number | 18 – 100 |
| `person_income` | Number | ≥ 0 |
| `person_home_ownership` | Dropdown | `RENT`, `MORTGAGE`, `OWN`, `OTHER` |
| `person_emp_length` | Number | 0 – 60 years |
| `loan_intent` | Dropdown | `PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION` |
| `loan_grade` | Dropdown | `A` – `G` |
| `loan_amnt` | Number | ≥ 0 |
| `loan_int_rate` | Number | 0 – 50 (%) |
| `loan_percent_income` | Number | 0 – 1.5 |
| `cb_person_default_on_file` | Dropdown | `N`, `Y` |
| `cb_person_cred_hist_length` | Number | 0 – 50 years |

> **Tip:** `loan_percent_income` is `loan_amnt ÷ person_income` (for example, a 10,000 loan on a 50,000 income is `0.20`). Keep it consistent with the other two fields for the most meaningful prediction.

---

## 📁 Repository Structure

```
credit-risk-prediction/
│
├── app.py                              # Streamlit web app
├── requirements.txt                    # Python dependencies
├── README.md
│
├── code/
│   ├── Credit_Risk.ipynb               # full analysis & modeling
│   └── MODEL.joblib                    # trained HistGradientBoosting pipeline (loaded by app.py)
│
└── Data/
    └── credit_risk_dataset.csv         # raw dataset (notebook reads ../Data/)
```

> `app.py` loads the model from the relative path `code/MODEL.joblib`, so always launch the app **from the repository root**.

---

## 🛠️ Installation & Running

### 1. Clone and set up the environment

```bash
git clone https://github.com/<your-username>/credit-risk-prediction.git
cd credit-risk-prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

**`requirements.txt`**

```text
streamlit
pandas
numpy
scikit-learn==1.9.0
joblib
```

For re-running the notebook (EDA and training) you also need:

```text
seaborn
matplotlib
ydata-profiling
numpy<2.4
jupyter
```

> **Important:** `MODEL.joblib` was trained with **scikit-learn 1.9.0**. Install the same version, because joblib pickles are not guaranteed to load correctly (or give identical results) across scikit-learn versions. The `numpy<2.4` pin is only needed for `ydata-profiling`.

### 2. Run the Streamlit app

From the repository root:

```bash
streamlit run app.py
```

Streamlit opens the app in your browser (by default at `http://localhost:8501`). Fill in the form and click **Predict**.

### 3. (Optional) Reproduce the analysis

1. Place `credit_risk_dataset.csv` in the `Data/` folder.
2. Open `code/Credit_Risk.ipynb` in Jupyter and run all cells. This regenerates the profiling report and `MODEL.joblib`.

---

## ⚠️ Limitations & Future Work

**Limitations**

- **Hyperparameters were set manually** — no systematic search (grid, random, or Bayesian) has been run yet, so there may be further headroom.
- **No probability calibration** — predicted probabilities are shifted by `class_weight="balanced"` and should be treated as risk scores, not literal default probabilities, unless calibrated.
- **Fixed decision threshold in the app** — the app uses the model's default 0.5 cutoff for the High/Low label rather than a lender-specific threshold.
- **Manual `loan_percent_income` entry** — the app asks the user to type this value, so it can be inconsistent with the loan amount and income entered.
- **Static snapshot** — there is no time dimension, so the model cannot account for economic cycles or population drift.
- **Fairness and compliance** — features such as `person_age` and `person_home_ownership` may be restricted or require fairness auditing in real lending contexts. This project is for educational/portfolio purposes and is not production-ready credit-decision software.
- **Lender-assigned features** — `loan_grade` and `loan_int_rate` already encode the lender's own risk assessment, which partly explains the strong performance.

**Future work**

- Hyperparameter tuning with `RandomizedSearchCV` / Optuna.
- Compare against XGBoost, LightGBM, and CatBoost.
- Probability calibration (Platt scaling / isotonic regression) and cost-based threshold optimization.
- Add an adjustable risk-threshold slider to the app, and auto-calculate `loan_percent_income` from loan amount and income.
- Model explainability with SHAP (global and per-applicant explanations shown in the app).
- Fairness analysis across age and housing groups.
- Deploy the app (Streamlit Community Cloud), and add unit tests and CI.

---

## 🧰 Tech Stack

- **Language:** Python 3.13
- **Data:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, ydata-profiling
- **Modeling:** scikit-learn (`Pipeline`, `ColumnTransformer`, `HistGradientBoostingClassifier`, `RandomForestClassifier`, `LogisticRegression`)
- **Evaluation:** Stratified K-Fold CV, ROC-AUC, classification report, permutation importance
- **App / Deployment:** Streamlit
- **Persistence:** joblib

---
