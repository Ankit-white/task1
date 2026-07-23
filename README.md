# Task 1: Data Cleaning & Preprocessing

**Internship:** AI & ML Internship – Elevate Labs
**Objective:** Learn how to clean and prepare raw data for Machine Learning.
**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
**Dataset:** [Titanic Dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset) (`Titanic-Dataset.csv`)

## Files in this repo

| File | Description |
|---|---|
| `Titanic-Dataset.csv` | Original raw dataset |
| `titanic_preprocessing.py` | Python script performing all preprocessing steps |
| `Titanic-Dataset-Cleaned.csv` | Final cleaned & preprocessed dataset (output) |
| `boxplots_before_outlier_removal.png` | Boxplots of numeric features before outlier removal |
| `boxplots_after_outlier_removal.png` | Boxplots of numeric features after outlier removal |
| `README.md` | This file |

## What was done

1. **Explored the dataset** — checked shape, data types, and missing values with
   `.info()`, `.describe()`, and `.isnull().sum()`.
2. **Handled missing values**:
   - `Age` (177 missing) → filled with the **median** (robust to skew/outliers).
   - `Embarked` (2 missing) → filled with the **mode** (most frequent port).
   - `Cabin` (687 missing, ~77% of the column) → **dropped**, too sparse to impute reliably.
   - `PassengerId`, `Name`, `Ticket` → dropped as identifier/free-text columns with
     no direct predictive value for a basic pipeline.
3. **Encoded categorical features**:
   - `Sex` → **label encoded** (male = 0, female = 1) since it's binary.
   - `Embarked` → **one-hot encoded** (`Embarked_Q`, `Embarked_S`, with `drop_first=True`
     to avoid the dummy variable trap) since it has no ordinal relationship.
4. **Visualized outliers** using boxplots for `Age`, `Fare`, `SibSp`, `Parch`
   before and after cleaning.
5. **Removed outliers** from `Age` and `Fare` using the **IQR method**
   (values outside `Q1 - 1.5*IQR` to `Q3 + 1.5*IQR` were dropped). 891 → 718 rows.
6. **Standardized numeric features** (`Age`, `Fare`, `SibSp`, `Parch`) using
   `StandardScaler` (mean = 0, std = 1) so all features are on a comparable scale.
7. Saved the final cleaned dataset as `Titanic-Dataset-Cleaned.csv`.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python titanic_preprocessing.py
```

## Interview Questions & Answers

**1. What are the different types of missing data?**
- **MCAR (Missing Completely at Random):** Missingness has no relationship to any
  variable, observed or unobserved (e.g., a sensor randomly fails).
- **MAR (Missing at Random):** Missingness is related to other *observed* variables
  but not the missing value itself (e.g., older passengers less likely to report age,
  but this can be explained by another recorded feature like class).
- **MNAR (Missing Not at Random):** Missingness depends on the *unobserved* value
  itself (e.g., people with very high income refusing to disclose it).

**2. How do you handle categorical variables?**
Convert them into a numeric form models can use:
- **Label Encoding** — assign each category an integer. Best for ordinal data or
  binary categories.
- **One-Hot Encoding** — create a binary column per category. Best for nominal
  (unordered) data with a small number of categories.
- Other approaches: **ordinal encoding** (manual order), **target/mean encoding**,
  and **frequency encoding** for high-cardinality columns.

**3. What is the difference between normalization and standardization?**
- **Normalization (Min-Max Scaling):** Rescales data to a fixed range, usually [0, 1].
  Sensitive to outliers.
- **Standardization (Z-score Scaling):** Rescales data to have mean = 0 and
  std = 1. Less sensitive to outliers and generally preferred for algorithms
  that assume normally distributed data (e.g., logistic regression, SVM, PCA).

**4. How do you detect outliers?**
- **Visual methods:** boxplots, scatter plots, histograms.
- **Statistical methods:** IQR method (points beyond `Q1 - 1.5*IQR` /
  `Q3 + 1.5*IQR`), Z-score method (points with |z| > 3), domain-specific
  thresholds.

**5. Why is preprocessing important in ML?**
Raw data is often messy — missing values, inconsistent scales, categorical text,
and outliers — all of which can bias or break many ML algorithms. Preprocessing
ensures the data is complete, consistent, and in a numeric format the model can
learn from, which directly improves model accuracy, stability, and training speed.

**6. What is one-hot encoding vs label encoding?**
- **One-hot encoding** creates a separate binary (0/1) column for each category,
  avoiding any implied order — ideal for nominal categories like `Embarked`.
- **Label encoding** assigns each category a single integer (0, 1, 2, ...) —
  compact but implies an order/magnitude between categories, so it's best used
  for ordinal data or binary categories like `Sex`.

**7. How do you handle data imbalance?**
- **Resampling:** oversample the minority class (e.g., SMOTE) or undersample
  the majority class.
- **Class weighting:** penalize misclassifying the minority class more heavily
  during training (e.g., `class_weight='balanced'`).
- **Better evaluation metrics:** use precision, recall, F1-score, or ROC-AUC
  instead of accuracy, which can be misleading on imbalanced data.
- **Algorithmic approaches:** ensemble methods like balanced random forests,
  or anomaly-detection framing for extreme imbalance.

**8. Can preprocessing affect model accuracy?**
Yes, significantly. Poor handling of missing values, unscaled features, or
uncleaned outliers can bias a model or make it converge poorly (especially for
distance-based or gradient-based algorithms). Good preprocessing improves data
quality and comparability across features, generally leading to more accurate,
stable, and generalizable models.
