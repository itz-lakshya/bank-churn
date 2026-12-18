# Bank Customer Churn Prediction

An end-to-end supervised machine learning project that predicts whether a retail bank customer will close their account (`Exited = 1`) or remain active (`Exited = 0`), combining leak-proof Scikit-learn pipelines, cross-validated ensemble modeling, and a local Streamlit web app.

![Python](https://img.shields.io/badge/Python-3.13.2-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Pipeline%20%26%20CV-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189AB4)
![Streamlit](https://img.shields.io/badge/Streamlit-Local%20App-FF4B4B?logo=streamlit&logoColor=white)

---

## Overview

Customer churn (attrition) occurs when an existing customer stops doing business with a company. In retail banking, retaining an existing account holder is generally far less expensive than acquiring a replacement customer.

This project frames churn prediction as a **binary classification** problem: given a customer's demographic and account snapshot, estimate churn risk (`0` = Stayed, `1` = Left). The goal is to rank and flag likely churners accurately enough to help retention teams prioritize outreach—balancing **Recall** (catching customers who actually leave) against **Precision** (keeping false alarms manageable).

> **Note:** This is a portfolio and learning project trained on historical snapshot data. It is **not** production-ready and should not be used for automated financial or customer decisions.

---

## Demo / Application Preview

The project includes a two-tab local **Streamlit** dashboard (`app/streamlit_app.py`) named **Bank Churn Predictor**:

- **Prediction Tab:** Accepts 10 customer attributes inside a form, feeds them through the saved `churn_pipeline.joblib` pipeline, and outputs the predicted class (`Likely to Leave` / `Likely to Stay`), churn score, gauge bar, and an explicit disclaimer that predictions are statistical estimates rather than guarantees.
- **Model Comparison & Evaluation Tab:** Reads exported metrics from `models/metrics.json` to display the validation comparison table/chart across Decision Tree, Random Forest, and XGBoost alongside the final untouched test confusion matrix and feature-importance plot.

*(No screenshots are committed yet—after launching the app locally, save captures inside an `assets/` folder and embed them here.)*

---

## Dataset

- **Source:** [Kaggle — Churn Modelling CSV](https://www.kaggle.com/aakash50897/churn-modellingcsv)
- **Size:** `10,000` observations across `14` raw columns (`10` features used for modeling, `1` target, `3` dropped identifiers)
- **Target Variable:** `Exited` (`0` = Stayed, `1` = Left)
- **Class Distribution (from stratified Validation + Test splits):** ~79.6% Stayed (`2,389 / 3,000`) and ~20.4% Left (`611 / 3,000`) — moderately imbalanced

### Features Used (`10` Raw Columns → `13` After One-Hot Encoding)

| Column | Type | Description |
| :--- | :--- | :--- |
| `CreditScore` | Numerical | Customer credit score |
| `Geography` | Categorical | Country (`France`, `Germany`, `Spain`) — one-hot encoded |
| `Gender` | Categorical | Customer gender (`Female`, `Male`) — one-hot encoded |
| `Age` | Numerical | Customer age in years |
| `Tenure` | Numerical | Years as a bank customer |
| `Balance` | Numerical | Current account balance |
| `NumOfProducts` | Numerical | Number of bank products held |
| `HasCrCard` | Binary (`0`/`1`) | Whether the customer holds a credit card |
| `IsActiveMember` | Binary (`0`/`1`) | Whether the customer is marked active |
| `EstimatedSalary` | Numerical | Estimated annual salary |

### Dropped Columns & Preprocessing

- **Dropped non-predictive identifiers:** `RowNumber`, `CustomerId`, and `Surname` (removed to prevent trees from memorizing arbitrary IDs instead of generalizable behavior).
- **Numerical branch:** `SimpleImputer(strategy="median")` inside a `Pipeline`.
- **Categorical branch:** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **No feature scaling:** Intentionally omitted because Decision Trees, Random Forests, and XGBoost split on monotonic feature thresholds rather than distances or gradient-descent step geometry.
- **Leakage prevention:** All preprocessing steps sit inside a `ColumnTransformer` + Scikit-learn `Pipeline`, fitted strictly on training data (and inside each cross-validation fold).

---

## Tech Stack

- **Language & Environment:** Python 3.13.2, Jupyter Notebook, VS Code
- **Data Analysis & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `DecisionTreeClassifier`, `RandomForestClassifier`, `StratifiedKFold`, `GridSearchCV`, `RandomizedSearchCV`), XGBoost (`XGBClassifier`)
- **Model Persistence & UI:** Joblib, Streamlit

---

## Machine Learning Workflow

```mermaid
flowchart LR
    A[Load Churn_Modelling.csv<br/>10,000 rows, 14 cols] --> B[EDA & Data Checks<br/>Distributions, Churn Rates]
    B --> C[Drop IDs & Split<br/>Stratified 70 / 15 / 15]
    C --> D[Build Preprocessing Pipeline<br/>Imputer + OneHotEncoder]
    D --> E[Baseline Models<br/>DT, RF, XGBoost]
    E --> F[5-Fold Stratified CV Tuning<br/>Optimize Churn F1]
    F --> G[Validation Comparison<br/>Select Final Model]
    G --> H[Refit on Train + Val<br/>8,500 rows]
    H --> I[One-Time Test Evaluation<br/>1,500 untouched rows]
    I --> J[Save Joblib Pipeline<br/>& Streamlit App]
```

1. **Data Loading & EDA:** Inspected shape, types, target imbalance, numerical distributions, categorical churn rates across `Geography` and `Gender`, behavioral views (`Age`, `Balance`, `NumOfProducts`, `IsActiveMember`), and linear correlations.
2. **Stratified Splitting (`random_state=42`):** Partitioned data into **70% Train (`7,000`)**, **15% Validation (`1,500`)**, and **15% Test (`1,500`)** preserving the ~80/20 class split across every partition.
3. **Baseline Modeling:** Trained an unconstrained Entropy Decision Tree, a pruned Decision Tree, a default Random Forest, and a baseline XGBoost classifier using identical splits and preprocessing.
4. **Hyperparameter Tuning (`X_train` only):** Used **5-fold Stratified Cross-Validation** optimizing Churn F1 (`GridSearchCV` for Decision Tree; `RandomizedSearchCV` for Random Forest and XGBoost) including class-imbalance weighting (`class_weight` / `scale_pos_weight`).
5. **Model Selection (`X_val`):** Selected **Random Forest (CV-Tuned)** based on validation F1 and balanced Precision/Recall, before inspecting `X_test`.
6. **Final Evaluation & Packaging:** Cloned and refitted the chosen pipeline on combined **Train + Validation (`8,500` rows)**, evaluated once on the untouched **Test set (`1,500` rows)**, and saved `models/churn_pipeline.joblib` + `models/metrics.json` for Streamlit.

---

## Models Implemented

| Model | How It Works | Why Considered |
| :--- | :--- | :--- |
| **Decision Tree (`criterion="entropy"`)** | Recursively splits data using threshold questions that maximize Information Gain (Entropy reduction). | Fast, transparent baseline matching Andrew Ng's DeepLearning.AI curriculum; clearly exposes single-tree overfitting and variance. |
| **Random Forest** | Parallel bagging ensemble training many trees on bootstrap samples with random feature subsets at each split, averaging predicted probabilities. | Directly targets the high variance of individual Decision Trees while capturing non-linear interactions cleanly. |
| **XGBoost (`XGBClassifier`)** | Sequential gradient boosting ensemble where each shallow regularized tree learns to correct leftover log-loss errors from prior trees. | Industry-standard tabular learner that reduces bias iteratively and typically rivals or outperforms Random Forest after tuning. |

---

## Model Evaluation

### Why Accuracy Alone Misleads

Because roughly 79.6% of customers stay, a trivial classifier predicting *"every customer stays"* scores ~79.6% accuracy (`max_depth=1` in our sweep demonstrated this directly: `0.7960` Validation Accuracy with `0.0000` Precision, Recall, and F1) while missing every churner. Evaluation therefore focuses on:

- **Precision (Churn):** Share of customers flagged as leaving who actually left (limits wasted retention offers).
- **Recall (Churn):** Share of actual churners caught by the model (limits silent customer loss).
- **F1-Score (Churn):** Harmonic mean of Precision and Recall (primary CV optimization and selection metric).
- **ROC-AUC:** Threshold-independent ranking separation between churners and stayers.

### Validation Set Comparison (`n = 1,500`)

All modeling and hyperparameter decisions were made exclusively using `X_train` and `X_val`.

| Model | Train F1 | Val Accuracy | Val Precision | Val Recall | Val F1 | Val ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (Baseline, uncapped) | 1.000 | 0.781 | 0.465 | 0.484 | 0.474 | 0.6706 |
| Decision Tree (Pruned, `max_depth=5`, `leaf=20`) | 0.5773 | 0.859 | 0.7056 | 0.5327 | 0.6071 | 0.8666 |
| Decision Tree (CV-Tuned) | — | 0.759 | 0.451 | — | 0.588 | 0.863 |
| Random Forest (Baseline, 100 trees, uncapped) | 0.9996 | 0.865 | 0.7814 | 0.4673 | 0.5849 | 0.8712 |
| Random Forest (Reg., 300 trees, `d=10`, `leaf=5`) | 0.6224 | — | 0.8291 | 0.4281 | 0.5647 | 0.8867 |
| Random Forest (Reg. + Balanced, 300 trees, `d=10`, `leaf=5`) | 0.7260 | 0.835 | 0.5751 | 0.7386 | 0.6466 | 0.8843 |
| XGBoost (Baseline, `n=100`, `lr=0.1`, `d=4`) | 0.625 | 0.863 | 0.773 | 0.467 | 0.582 | — |
| XGBoost (CV-Tuned) | — | 0.854 | 0.645 | 0.634 | 0.639 | 0.887 |
| **Random Forest (CV-Tuned — Selected)** | — | **0.861** | **0.663** | **0.644** | **0.653** | **0.881** |

*Cells marked `—` were not captured in the exported figures used to compile this README; check `notebooks/01_bank_churn.ipynb` Cells 29 and 34 for the exact values.*

<details>
<summary><strong>Decision Tree Depth Sweep &amp; Random Forest Threshold Experiment (Validation)</strong></summary>

#### Baseline Random Forest Probability Threshold Sweep (`predict_proba >= t`)
Lowering the cutoff from `0.50` increased Recall substantially with no retraining (*slight difference vs. `.predict()` at `0.50` reflects `>= 0.50` vs. `> 0.50` tie handling*):

| Threshold | Val Precision | Val Recall | Val F1 |
| :---: | :---: | :---: | :---: |
| 0.50 | 0.7660 | 0.4706 | 0.5830 |
| 0.45 | 0.7524 | 0.5163 | 0.6124 |
| 0.40 | 0.6815 | 0.5523 | 0.6101 |
| 0.35 | 0.6458 | 0.6078 | 0.6263 |
| 0.30 | 0.5956 | 0.7026 | 0.6447 |

#### Entropy Decision Tree `max_depth` Sweep (Selected Rows)
- `max_depth = 1`: Train F1 `0.0000`, Val F1 `0.0000`, Val Accuracy `0.7960` (majority-class baseline collapse)
- `max_depth = 5`: Train F1 `0.5779`, Val F1 `0.6041`, Val Precision `0.7093`, Val Recall `0.5261`, Val Accuracy `0.8593`
- `max_depth = 10`: Train F1 `0.7229`, Val F1 `0.5385`, Val Accuracy `0.8320`
- `max_depth = 15`: Train F1 `0.9176`, Val F1 `0.4642`, Val Accuracy `0.7953` (variance overfitting)

</details>

### Final Model Selection & Untouched Test Evaluation (`n = 1,500`)

**Selected Model:** **Random Forest (CV-Tuned)** (`n_estimators=350`, full winning hyperparameter dict printed in `notebooks/01_bank_churn.ipynb`). It achieved the highest Validation F1 (`0.653`), highest tuned Accuracy (`0.861`), and strongest Precision-Recall balance (`0.663` / `0.644`) among the tuned candidates. **XGBoost (CV-Tuned)** finished close behind on F1 (`0.639`) with the highest Validation ROC-AUC (`0.887`).

After locking all decisions, the winning pipeline was refitted on combined `Train + Validation` (`8,500` rows, `10` input features) and evaluated once on the untouched Test set (`1,500` rows: `1,195` Stayed, `305` Left):

| Metric | Validation (CV-Tuned RF) | Final Test (Refit on Train+Val) |
| :--- | :---: | :---: |
| **Accuracy** | 0.861 | **0.8553** |
| **Precision (Churn)** | 0.663 | **0.6410** |
| **Recall (Churn)** | 0.644 | **0.6557** |
| **F1-Score (Churn)** | 0.653 | **0.6483** |
| **ROC-AUC** | 0.881 | **0.8697** |

#### Final Test Confusion Matrix (`n = 1,500`)

| Actual \ Predicted | Predicted Stayed (`0`) | Predicted Left (`1`) | Row Recall |
| :--- | :---: | :---: | :---: |
| **Actual Stayed (`0`)** (`1,195`) | **1,083** (TN — `90.63%`) | **112** (FP — `9.37%`) | `90.63%` |
| **Actual Left (`1`)** (`305`) | **105** (FN — `34.43%`) | **200** (TP — `65.57%`) | `65.57%` |

<details>
<summary><strong>Full Final Test Classification Report</strong></summary>

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Stayed (`0`) | 0.9116 | 0.9063 | 0.9089 | 1,195 |
| Left (`1`) | 0.6410 | 0.6557 | 0.6483 | 305 |
| **Accuracy** | — | — | **0.8553** | 1,500 |
| Macro Avg | 0.7763 | 0.7810 | 0.7786 | 1,500 |
| Weighted Avg | 0.8566 | 0.8553 | 0.8559 | 1,500 |

</details>

### Key Feature Importance (Final Random Forest — Entropy Reduction)

Ranked from highest to lowest normalized impurity reduction across the 13 encoded features:

1. `Age` (~0.26+)
2. `NumOfProducts` (~0.16)
3. `Balance` (~0.15)
4. `EstimatedSalary` (~0.12)
5. `CreditScore` (~0.11)
6. `Tenure` (~0.06)
7. `IsActiveMember` (~0.045)
8. `Geography_Germany` (~0.03)
9. `Gender_Female` / `Gender_Male` / `HasCrCard` / `Geography_France` / `Geography_Spain` (~0.01–0.015 each)

*Caveat:* Impurity-based tree importance favors high-cardinality continuous features (`EstimatedSalary`, `CreditScore`) over binary flags (`IsActiveMember`, `HasCrCard`). Permutation importance or SHAP values would give a less biased attribution check.

---

## Streamlit Application

`app/streamlit_app.py` decouples inference from notebook training:

- **Inputs:** Age, Geography, Gender, Credit Score, Tenure, Account Balance, Number of Bank Products (`1–4`), Credit Card Ownership, Active Member Status, and Estimated Annual Salary.
- **Outputs:** Predicted class (`Likely to Leave` vs. `Likely to Stay`), predicted churn score from the saved pipeline, visual progress gauge, and a model disclaimer noting that outputs are uncalibrated risk estimates rather than certainties.
- **Evaluation View:** Live rendering of the validation comparison table/chart, final test confusion matrix, and feature importance directly from `models/metrics.json` and `models/churn_pipeline.joblib`.

---

## Project Structure

```text
bank-churn-ml/
├── app/
│   └── streamlit_app.py          # Local Streamlit dashboard (inference + evaluation)
├── data/
│   └── Churn_Modelling.csv       # Raw Kaggle dataset (kept unmodified)
├── models/
│   ├── churn_pipeline.joblib     # Generated by notebook Cell 37 (preprocessor + final RF)
│   └── metrics.json              # Generated by notebook Cell 37 (exported metrics)
├── notebooks/
│   └── 01_bank_churn.ipynb       # EDA, splitting, modeling, CV tuning, final evaluation
└── README.md
```

*`.venv/` is kept local and should be listed in `.gitignore` alongside generated large artifacts if not tracking models in Git.*

---

## How to Run Locally

There is currently no `requirements.txt` committed in the repository root, so install dependencies directly inside a Python virtual environment (optionally run `pip freeze` afterward to create one).

1. **Navigate to the project directory and create/activate a virtual environment:**
   ```bash
   cd bank-churn-ml
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   *(On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.)*

2. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib jupyter ipykernel streamlit
   ```
   *(On macOS, if `import xgboost` fails with `libomp.dylib` missing, install OpenMP via `brew install libomp` and restart the Jupyter kernel.)*

3. **Add the dataset:**
   Download `Churn_Modelling.csv` from [Kaggle](https://www.kaggle.com/aakash50897/churn-modellingcsv) and save it at `data/Churn_Modelling.csv`.

4. **Train and export the model artifacts:**
   Open `notebooks/01_bank_churn.ipynb` with the `.venv` kernel and run all cells to generate `models/churn_pipeline.joblib` and `models/metrics.json`.

5. **Run the Streamlit app:**
   ```bash
   streamlit run app/streamlit_app.py
   ```
   The dashboard opens locally at `http://localhost:8501`.

6. *(Recommended before pushing to GitHub)* **Pin dependencies:**
   ```bash
   pip list --format=freeze | grep -iE "^(pandas|numpy|matplotlib|seaborn|scikit-learn|xgboost|joblib|jupyter|ipykernel|streamlit)==" > requirements.txt
   ```

---

## Key Learnings

- **Stratified splits and leakage control:** Wrapping imputers and `OneHotEncoder` inside a Scikit-learn `Pipeline` ensures preprocessing statistics are learned strictly on training data (and per CV fold), producing consistent validation-to-test transfer (`0.653` Val F1 vs. `0.6483` Test F1).
- **Diagnosing overfitting via Train vs. Validation gaps:** An uncapped Entropy Decision Tree hit `1.000` Train F1 while collapsing to `0.474` on Validation; capping depth at `5` eliminated memorization and jumped Validation F1 to `0.604–0.607`.
- **Bagging vs. Boosting in practice:** Parallel averaging in Random Forest smoothed noisy full-depth trees, while sequential boosting in XGBoost kept Train–Val gaps narrow right from baseline settings and reached the top Validation ROC-AUC (`0.887`) once tuned.
- **Handling imbalanced classification beyond accuracy:** Default `0.50` thresholds underperformed on minority recall for unweighted Random Forest and XGBoost (`0.467`); tuning `class_weight`, `scale_pos_weight`, and decision thresholds raised Recall into the `0.64–0.74` range.
- **Protecting the test set:** Separating model selection (`X_val`) from a single final test check (`X_test`) avoids optimistically biasing reported performance through human cherry-picking.
- **Packaging models for inference:** Serializing the full `Pipeline` with Joblib eliminates duplicated preprocessing logic between training notebooks and the Streamlit frontend.

---

## Limitations and Future Improvements

### Current Limitations
- **Static snapshot, no behavioral history:** Lacks time-series signals that drive real bank churn (balance drawdowns, transaction frequency drops, support tickets, or missed deposits).
- **Small, single-source dataset:** `10,000` rows across three European markets without timestamps limits generalization across banks, regions, and macroeconomic shifts.
- **Uncalibrated probabilities:** Class weighting raises minority Recall at the `0.50` cutoff while pushing raw `predict_proba` outputs upward relative to true event odds.
- **Residual misses and fairness:** The final model still misses `105` of `305` test churners (`34.43%`) and includes demographic columns (`Age`, `Gender`) that would require formal fairness and regulatory auditing in banking.
- **Risk prediction is not uplift:** Predicting who might leave does not identify which customers will actually change their mind when offered a retention incentive.

### Planned Improvements (Not Yet Implemented)
- Run **probability calibration** (e.g., Platt scaling or isotonic regression) and pick a **cost-sensitive threshold** based on retention offer cost vs. customer lifetime value.
- Evaluate **SHAP** or **permutation importance** to double-check feature rankings without impurity bias.
- Test **XGBoost threshold tuning** alongside Random Forest inside cross-validation, and explore richer feature engineering (e.g., balance-to-salary ratio, products-per-tenure).
- Add a pinned `requirements.txt`, `.gitignore`, automated input-validation tests, and Streamlit preview screenshots in `assets/`.
- Explore **uplift modeling** to distinguish persuadable churners from customers who would stay or leave regardless of outreach.

---

## Acknowledgements / Dataset Attribution

- Dataset provided on Kaggle: [Churn Modelling CSV (`aakash50897/churn-modellingcsv`)](https://www.kaggle.com/aakash50897/churn-modellingcsv).
- Decision Tree Entropy / Information Gain and bias–variance workflow structured alongside Andrew Ng's DeepLearning.AI *Supervised Machine Learning* and *Advanced Learning Algorithms* courses.