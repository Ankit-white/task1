
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

sns.set_style("whitegrid")

# ---------------------------------------------------------------
# STEP 1: Import the dataset and explore basic info
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 1: Explore basic info")
print("=" * 60)

df = pd.read_csv("Titanic-Dataset.csv")

print(f"\nShape of dataset: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nInfo:")
df.info()

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())

# ---------------------------------------------------------------
# STEP 2: Handle missing values
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: Handle missing values")
print("=" * 60)

# Age has 177 missing values (numeric, slightly skewed) -> impute with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Embarked has 2 missing values (categorical) -> impute with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Cabin has 687 missing values out of 891 (~77%) -> too sparse to impute
# meaningfully, so we drop the column instead of introducing noise.
df = df.drop(columns=["Cabin"])

# PassengerId, Name, Ticket are identifiers/free text that don't carry
# direct predictive signal for a basic ML pipeline -> drop them too.
df = df.drop(columns=["PassengerId", "Name", "Ticket"])

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# ---------------------------------------------------------------
# STEP 3: Convert categorical features into numerical using encoding
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3: Encode categorical features")
print("=" * 60)

# Sex has only 2 categories -> label encoding (0/1) is sufficient
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# Embarked has 3 categories (S, C, Q), no ordinal relationship -> one-hot encoding
df = pd.get_dummies(df, columns=["Embarked"], prefix="Embarked", drop_first=True)

# Convert any resulting boolean columns to int (0/1) for consistency
bool_cols = df.select_dtypes(include="bool").columns
df[bool_cols] = df[bool_cols].astype(int)

print("\nColumns after encoding:")
print(df.columns.tolist())
print(df.head())

# ---------------------------------------------------------------
# STEP 4: Visualize outliers using boxplots (before removal)
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4: Visualize outliers (before removal)")
print("=" * 60)

numeric_cols = ["Age", "Fare", "SibSp", "Parch"]

fig, axes = plt.subplots(1, len(numeric_cols), figsize=(16, 5))
for i, col in enumerate(numeric_cols):
    sns.boxplot(y=df[col], ax=axes[i], color="skyblue")
    axes[i].set_title(f"{col} (before)")
plt.tight_layout()
plt.savefig("boxplots_before_outlier_removal.png", dpi=150)
plt.close()
print("Saved: boxplots_before_outlier_removal.png")

# ---------------------------------------------------------------
# STEP 5: Remove outliers using IQR method
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5: Remove outliers (IQR method)")
print("=" * 60)

def remove_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return data[(data[column] >= lower_bound) & (data[column] <= upper_bound)]

rows_before = df.shape[0]

# Apply outlier removal to Age and Fare (the two continuous numeric columns
# most prone to extreme values). SibSp/Parch are small discrete counts
# where "outliers" are legitimate large families, so we leave them as-is.
for col in ["Age", "Fare"]:
    df = remove_outliers_iqr(df, col)

rows_after = df.shape[0]
print(f"Rows before outlier removal: {rows_before}")
print(f"Rows after outlier removal: {rows_after}")
print(f"Rows removed: {rows_before - rows_after}")

# Boxplots after outlier removal
fig, axes = plt.subplots(1, len(numeric_cols), figsize=(16, 5))
for i, col in enumerate(numeric_cols):
    sns.boxplot(y=df[col], ax=axes[i], color="lightgreen")
    axes[i].set_title(f"{col} (after)")
plt.tight_layout()
plt.savefig("boxplots_after_outlier_removal.png", dpi=150)
plt.close()
print("Saved: boxplots_after_outlier_removal.png")

# ---------------------------------------------------------------
# STEP 6: Normalize / standardize the numerical features
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 6: Standardize numerical features")
print("=" * 60)

scaler = StandardScaler()
cols_to_scale = ["Age", "Fare", "SibSp", "Parch"]
df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

print("\nScaled columns preview:")
print(df[cols_to_scale].head())
print("\nMean after scaling (should be ~0):")
print(df[cols_to_scale].mean())
print("\nStd after scaling (should be ~1):")
print(df[cols_to_scale].std())

# ---------------------------------------------------------------
# STEP 7: Save the cleaned dataset
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 7: Save cleaned dataset")
print("=" * 60)

df.to_csv("Titanic-Dataset-Cleaned.csv", index=False)
print("Saved: Titanic-Dataset-Cleaned.csv")
print(f"\nFinal cleaned dataset shape: {df.shape}")
print("\nFinal columns:", df.columns.tolist())
print("\nDone!")
