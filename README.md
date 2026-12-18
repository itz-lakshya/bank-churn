<div align="center">

# Bank Customer Churn Prediction

**End-to-end supervised machine learning project predicting retail bank customer attrition, comparing Decision Tree, Random Forest, and XGBoost inside leak-free Scikit-learn pipelines.**

**[Live Demo](https://bank-churn.vercel.app)** · **[Dataset](https://www.kaggle.com/aakash50897/churn-modellingcsv)** · **[Notebook](notebooks/01_bank_churn.ipynb)**

![Live Demo](https://img.shields.io/badge/Live%20Demo-bank--churn.vercel.app-000000?logo=vercel&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.13.2-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Pipeline%20%26%20CV-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189AB4)
![Streamlit](https://img.shields.io/badge/Streamlit-Local%20App-FF4B4B?logo=streamlit&logoColor=white)

</div>

---

## Overview

Customer churn (attrition) happens when an existing customer closes their account or stops doing business with a bank. Retaining current account holders is generally far less expensive than acquiring replacements, making early churn detection a practical retention priority.

This project frames churn prediction as a **binary classification** problem: given a customer's demographic and account snapshot, predict whether the customer will leave (`Exited = 1`) or stay (`Exited = 0`). Model selection focuses on balancing **Recall** (catching customers who actually leave) with **Precision** (keeping false alarms manageable for retention outreach), rather than optimizing raw accuracy on an imbalanced dataset.

> **Disclaimer:** This is an educational and portfolio project built on historical snapshot data. It is **not** production-ready and should not drive automated financial or customer decisions.

---

## Live Demo

- **Deployed App:** [https://bank-churn.vercel.app](https://bank-churn.vercel.app)
- **Local Dashboard:** `app/streamlit_app.py` (Streamlit)

The application separates inference from training by loading the exported model artifacts (`models/churn_pipeline.joblib` and `models/metrics.json`) directly:

- **Prediction Interface:** Accepts 10 customer attributes (`CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`) and returns the predicted class (`Likely to Leave` / `Likely to Stay`), churn score, visual gauge, and an explicit note that the output is a statistical estimate rather than a certainty.
- **Model Evaluation View:** Displays the validation comparison across Decision Tree, Random Forest, and XGBoost alongside the final untouched test confusion matrix and feature-importance chart.

---

## Dataset

- **Source:** [Kaggle — Churn Modelling CSV](https://www.kaggle.com/aakash50897/churn-modellingcsv)
- **Size:** `10,000` observations across `14` raw columns (`10` modeling features, `1` target, `3` dropped identifiers)
- **Target Variable:** `Exited` (`0` = Stayed, `1` = Left)
- **Class Balance (stratified Validation + Test splits):** ~79.6% Stayed (`2,389 / 3,000`) vs. ~20.4% Left (`611 / 3,000`)

### Features Used (`10` Raw Columns → `13` After One-Hot Encoding)

| Feature | Type | Description |
| :--- | :--- | :--- |
| `CreditScore` | Numerical | Customer credit score |
| `Geography` | Categorical | Country (`France`, `Germany`, `Spain`) — one-hot encoded |
| `Gender` | Categorical | Customer gender (`Female`, `Male`) — one-hot encoded |
| `Age` | Numerical | Customer age in years |
| `Tenure` | Numerical | Years with the bank |
| `Balance` | Numerical | Current account balance |
| `NumOfProducts` | Numerical | Number of bank products held |
| `HasCrCard` | Binary (`0`/`1`) | Whether the customer holds a credit card |
| `IsActiveMember` | Binary (`0`/`1`) | Whether the customer is marked active |
| `EstimatedSalary` | Numerical | Estimated annual salary |

### Dropped Columns & Preprocessing

- **Removed identifiers:** `RowNumber`, `CustomerId`, and `Surname` (non-generalizable IDs that allow tree models to memorize individual rows).
- **Numerical pipeline:** `SimpleImputer(strategy="median")`
- **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- **No feature scaling:** Omitted intentionally because Decision Trees, Random Forests, and XGBoost split on rank thresholds rather than distances.
- **Leakage prevention:** All transforms sit inside a Scikit-learn `ColumnTransformer` + `Pipeline`, fitted strictly on training data (and inside each cross-validation fold).

---

## Tech Stack

| Category | Tools |
| :--- | :--- |
| **Language & Environment** | Python 3.13.2, Jupyter Notebook, VS Code |
| **Data & Visualization** | Pandas, NumPy, Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `DecisionTreeClassifier`, `RandomForestClassifier`, `StratifiedKFold`, `GridSearchCV`, `RandomizedSearchCV`), XGBoost (`XGBClassifier`) |
| **Persistence & Deployment** | Joblib, Streamlit, Vercel ([bank-churn.vercel.app](https://bank-churn.vercel.app)) |

---

## Machine Learning Workflow

```mermaid
flowchart LR
    A[Load Churn_Modelling.csv<br/>10,000 rows, 14 cols] --> B[EDA & Data Checks<br/>Distributions, Churn Rates]
    B --> C[Drop IDs & Split<br/>Stratified 70 / 15 / 15]
    C --> D[Preprocessing Pipeline<br/>Imputer + OneHotEncoder]
    D --> E[Baseline Models<br/>DT, RF, XGBoost]
    E --> F[5-Fold Stratified CV<br/>Optimize Churn F1]
    F --> G[Validation Comparison<br/>Select Final Model]
    G --> H[Refit on Train + Val<br/>8,500 rows]
    H --> I[One-Time Test Check<br/>1,500 untouched rows]
    I --> J[Export Joblib Pipeline<br/>& Web App]
```

1. **Data Exploration (EDA):** Audited missing values, duplicates, target imbalance, numeric histograms, churn counts vs. churn rates across `Geography` and `Gender`, behavioral splits (`Age`, `Balance`, `NumOfProducts`, `IsActiveMember`), and linear correlations.
2. **Stratified Splitting (`random_state=42`):** Partitioned data into **70% Train (`7,000`)**, **15% Validation (`1,500`)**, and **15% Test (`1,500`)** preserving the ~80/20 class ratio across every split.
3. **Baseline Modeling:** Evaluated an uncapped Entropy Decision Tree, a pruned Decision Tree, a default Random Forest, and a baseline XGBoost classifier on identical splits and preprocessing.
4. **Hyperparameter Tuning (`X_train` only):** Ran **5-fold Stratified Cross-Validation** optimizing Churn F1 (`GridSearchCV` for Decision Tree; `RandomizedSearchCV` for Random Forest and XGBoost), including class-imbalance weighting (`class_weight` / `scale_pos_weight`).
5. **Model Selection (`X_val`):** Locked **Random Forest (CV-Tuned)** as the final model based on validation F1 and balanced Precision/Recall before inspecting `X_test`.
6. **Final Evaluation & Export:** Cloned and refitted the chosen pipeline on combined **Train + Validation (`8,500` rows)**, evaluated once on the untouched **Test set (`1,500` rows)**, and saved `models/churn_pipeline.joblib` and `models/metrics.json`.

---

## Models Implemented

| Model | Approach | Purpose in Comparison |
| :--- | :--- | :--- |
| **Decision Tree (`criterion="entropy"`)** | Recursive threshold splits maximizing Information Gain (Entropy reduction). | Interpretable single-tree baseline exposing high-variance overfitting when unconstrained. |
| **Random Forest** | Parallel bagging ensemble training bootstrap trees with random feature subsets at each split and averaging probabilities. | Reduces single-tree variance while capturing non-linear customer interactions. |
| **XGBoost (`XGBClassifier`)** | Sequential gradient boosting where shallow regularized trees iteratively fit leftover log-loss errors. | Strong tabular benchmark targeting bias reduction across boosting rounds. |

---

## Model Evaluation

### Why Accuracy Alone Misleads

With roughly 79.6% of customers staying, predicting *"no one leaves"* yields ~79.6% accuracy with `0.00` churn recall—demonstrated directly in the depth sweep below (`max_depth=1` scored `0.7960` Validation Accuracy with `0.0000` Precision, Recall, and F1). Models are therefore compared on:

- **Precision (Churn):** Share of flagged customers who actually left (limits wasted outreach).
- **Recall (Churn):** Share of actual churners caught (limits undetected attrition).
- **F1-Score (Churn):** Harmonic mean of Precision and Recall (primary CV optimization and selection metric).
- **ROC-AUC:** Threshold-independent separation between churners and stayers.

### Validation Set Comparison (`n = 1,500`)

All hyperparameter tuning and model selection used `X_train` and `X_val` only.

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

*Entries marked `—` can be read directly from `notebooks/01_bank_churn.ipynb` (Cells 26, 29, and 34).*

<details>
<summary><strong>Decision Tree Depth Sweep &amp; Random Forest Threshold Experiment (Validation)</strong></summary>

#### Entropy Decision Tree `max_depth` Sweep (Selected Depths)

| `max_depth` | Train F1 | Val F1 | Val Precision | Val Recall | Val Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7960 |
| 2 | 0.5012 | 0.5338 | 0.6283 | 0.4641 | 0.8347 |
| 3 | 0.3920 | 0.3731 | 0.9000 | 0.2353 | 0.8387 |
| 5 | 0.5779 | 0.6041 | 0.7093 | 0.5261 | 0.8593 |
| 8 | 0.6485 | 0.5752 | 0.6895 | 0.4935 | 0.8513 |
| 10 | 0.7229 | 0.5385 | 0.6125 | 0.4804 | 0.8320 |
| 15 | 0.9176 | 0.4642 | 0.4981 | 0.4346 | 0.7953 |

#### Baseline Random Forest Threshold Sweep (`predict_proba >= t`)

Lowering the probability cutoff lifted minority recall substantially without retraining (*minor offset vs. `.predict()` at `0.50` is due to `>= 0.50` vs. `> 0.50` tie handling*):

| Threshold | Val Precision | Val Recall | Val F1 |
| :---: | :---: | :---: | :---: |
| 0.50 | 0.7660 | 0.4706 | 0.5830 |
| 0.45 | 0.7524 | 0.5163 | 0.6124 |
| 0.40 | 0.6815 | 0.5523 | 0.6101 |
| 0.35 | 0.6458 | 0.6078 | 0.6263 |
| 0.30 | 0.5956 | 0.7026 | 0.6447 |

</details>

### Final Model Selection & Untouched Test Set Evaluation (`n = 1,500`)

**Selected Model:** **Random Forest (CV-Tuned)** (`n_estimators=350`, full parameter dictionary logged in `notebooks/01_bank_churn.ipynb`). It recorded the top Validation F1 (`0.653`), highest tuned Accuracy (`0.861`), and strongest Precision/Recall balance (`0.663` / `0.644`) among the tuned candidates. **XGBoost (CV-Tuned)** trailed closely on F1 (`0.639`) and led on Validation ROC-AUC (`0.887`).

Refitted on combined `Train + Validation` (`8,500` rows, `10` input features) and evaluated once on the untouched Test set (`1,500` rows: `1,195` Stayed, `305` Left):

| Metric | Validation (CV-Tuned RF) | Final Test (Refit on Train + Val) |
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

### Feature Importance (Final Random Forest — Entropy Reduction)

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

*Note:* Impurity-based tree importance favors high-cardinality continuous features (`EstimatedSalary`, `CreditScore`) over binary flags (`IsActiveMember`, `HasCrCard`). Permutation importance or SHAP would give a less biased attribution check.

---

## Project Structure

```text
bank-churn-ml/
├── app/
│   └── streamlit_app.py          # Local Streamlit dashboard (inference + evaluation)
├── data/                         # Local dataset directory (CSV gitignored)
│   └── Churn_Modelling.csv       # Download from Kaggle (see setup below)
├── models/
│   ├── churn_pipeline.joblib     # Serialized preprocessor + tuned Random Forest pipeline
│   └── metrics.json              # Exported validation & final test evaluation metrics
├── notebooks/
│   └── 01_bank_churn.ipynb       # EDA, splitting, training, CV tuning, final evaluation
├── .gitignore
├── requirements.txt
└── README.md
```

---

## How to Run Locally

1. **Clone the repository and enter the directory:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/bank-churn-ml.git
   cd bank-churn-ml
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   *(Windows PowerShell: `.venv\Scripts\Activate.ps1`)*

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(If `import xgboost` fails on macOS with missing `libomp.dylib`, run `brew install libomp` and restart the Jupyter kernel.)*

4. **Launch the local Streamlit app immediately** *(uses committed `models/` artifacts)*:
   ```bash
   streamlit run app/streamlit_app.py
   ```
   Opens locally at `http://localhost:8501`.

5. **To re-run training from scratch:** Download `Churn_Modelling.csv` from [Kaggle](https://www.kaggle.com/aakash50897/churn-modellingcsv), save it at `data/Churn_Modelling.csv`, open `notebooks/01_bank_churn.ipynb` with the `.venv` kernel, and execute all cells to regenerate `models/churn_pipeline.joblib` and `models/metrics.json`.

---

## Key Learnings

- **Leak-free preprocessing pipelines:** Keeping imputers and `OneHotEncoder` inside a Scikit-learn `Pipeline` ensures statistics are fitted strictly inside training folds, yielding closely aligned Validation (`0.653`) and Test (`0.6483`) F1 scores.
- **Diagnosing variance through Train vs. Validation gaps:** An uncapped Entropy Decision Tree hit `1.000` Train F1 while dropping to `0.474` on Validation; capping depth at `5` curbed memorization and lifted Validation F1 to `0.604–0.607`.
- **Bagging vs. Boosting:** Random Forest stabilized noisy deep trees through parallel averaging, whereas XGBoost kept the Train–Validation gap narrow from baseline (`0.625` vs. `0.582`) and reached the top Validation ROC-AUC (`0.887`) after tuning.
- **Imbalanced classification beyond accuracy:** Unweighted Random Forest and XGBoost stayed conservative at `0.50` (`0.467` Recall); class weighting and threshold adjustment moved Recall into the `0.64–0.74` range.
- **Single-use test evaluation:** Keeping model selection strictly on `X_val` avoids optimistically biasing final test scores through repeated tweaking.
- **Inference packaging:** Exporting the full preprocessing + estimator `Pipeline` via Joblib avoids duplicating transformation logic between notebooks and the serving UI.

---

## Limitations & Future Improvements

### Limitations
- **Static snapshot, no temporal behavior:** Real banking churn is heavily signaled by trends over time (balance drawdowns, declining transaction activity, support tickets), which are absent here.
- **Narrow dataset & drift risk:** `10,000` rows across three European markets without timestamps limit generalization across banks, regions, and macroeconomic shifts.
- **Uncalibrated scores:** Class balancing boosts Recall at the `0.50` cutoff while pushing raw probability outputs upward relative to true event odds.
- **Residual misses & fairness:** The final model misses `105` of `305` test churners (`34.43%`) and uses demographic columns (`Age`, `Gender`) that would require formal fairness and regulatory auditing in banking.
- **Risk prediction ≠ uplift:** Predicting likely churners does not tell you which customers would respond positively to a retention offer.

### Future Improvements (Not Yet Implemented)
- Apply **probability calibration** (Platt scaling / isotonic regression) and set a **cost-sensitive threshold** based on retention offer cost vs. customer lifetime value.
- Run **SHAP** or **permutation importance** to verify feature rankings without impurity bias.
- Test **threshold-tuned XGBoost** alongside engineered ratios (e.g., balance-to-salary, products-per-tenure) and controlled A/B uplift experiments.
- Add UI preview screenshots in `assets/` and automated input-validation checks around inference.

---

## Acknowledgements

- Dataset: [Churn Modelling CSV (`aakash50897/churn-modellingcsv`)](https://www.kaggle.com/aakash50897/churn-modellingcsv) on Kaggle.
- Core concepts (Entropy/Information Gain trees, bias–variance diagnostics) align with Andrew Ng's DeepLearning.AI *Supervised Machine Learning* and *Advanced Learning Algorithms* courses.