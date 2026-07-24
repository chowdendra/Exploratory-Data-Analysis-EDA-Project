"""
Exploratory Data Analysis (EDA) Project
------------------------------------------
Dataset : Breast Cancer Wisconsin (Diagnostic) Dataset (scikit-learn)
Goal    : Analyze the dataset to uncover patterns, trends, and correlations
Outputs : Statistical summaries, distribution plots, correlation heatmap,
          boxplots, and a structured insights report
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer

sns.set_style("whitegrid")

# ---------------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------------
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["diagnosis"] = np.where(data.target == 0, "Malignant", "Benign")

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())

# ---------------------------------------------------------
# 2. Basic Info & Missing Values
# ---------------------------------------------------------
print("\nMissing values per column:\n", df.isnull().sum().sum(), "total missing values")
print("\nData types:\n", df.dtypes.value_counts())

# ---------------------------------------------------------
# 3. Statistical Summary
# ---------------------------------------------------------
summary = df.describe().T
summary.to_csv("/mnt/user-data/outputs/statistical_summary.csv")
print("\nStatistical summary saved.")

# Class distribution
class_counts = df["diagnosis"].value_counts()
print("\nClass distribution:\n", class_counts)

# ---------------------------------------------------------
# 4. Class Distribution Plot
# ---------------------------------------------------------
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="diagnosis", hue="diagnosis",
              palette={"Malignant": "#dc2626", "Benign": "#16a34a"}, legend=False)
plt.title("Class Distribution: Malignant vs Benign")
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/class_distribution.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 5. Distribution of Key Features (Histograms)
# ---------------------------------------------------------
key_features = ["mean radius", "mean texture", "mean perimeter",
                 "mean area", "mean smoothness", "mean concavity"]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, feature in zip(axes.flatten(), key_features):
    sns.histplot(data=df, x=feature, hue="diagnosis", kde=True, ax=ax,
                 palette={"Malignant": "#dc2626", "Benign": "#16a34a"}, alpha=0.6)
    ax.set_title(feature)
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/feature_distributions.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 6. Boxplots to Compare Classes
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, feature in zip(axes.flatten(), key_features):
    sns.boxplot(data=df, x="diagnosis", y=feature, hue="diagnosis", ax=ax,
                palette={"Malignant": "#dc2626", "Benign": "#16a34a"}, legend=False)
    ax.set_title(feature)
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/boxplots_by_class.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 7. Correlation Heatmap
# ---------------------------------------------------------
corr = df.drop(columns=["diagnosis"]).corr()

plt.figure(figsize=(14, 12))
sns.heatmap(corr, cmap="coolwarm", center=0, square=True, linewidths=0.3,
            cbar_kws={"shrink": 0.7})
plt.title("Correlation Heatmap of All Features")
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/correlation_heatmap.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 8. Top Correlated Features with Target
# ---------------------------------------------------------
df_numeric = df.copy()
df_numeric["target"] = data.target  # 0 = malignant, 1 = benign
target_corr = df_numeric.drop(columns=["diagnosis"]).corr()["target"].drop("target")
target_corr_sorted = target_corr.abs().sort_values(ascending=False)

print("\nTop 10 features most correlated with diagnosis (target):")
print(target_corr_sorted.head(10))

top10 = target_corr_sorted.head(10)
plt.figure(figsize=(8, 6))
sns.barplot(x=top10.values, y=top10.index, hue=top10.index,
            palette="viridis", legend=False)
plt.title("Top 10 Features Correlated with Diagnosis")
plt.xlabel("Absolute Correlation with Target")
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/top_correlated_features.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 9. Save Key Insights as Text Report
# ---------------------------------------------------------
insights = f"""
EDA INSIGHTS SUMMARY
=====================
Dataset size: {df.shape[0]} rows, {df.shape[1]-1} features
Missing values: {df.isnull().sum().sum()} (none found)

Class balance:
- Benign: {class_counts.get('Benign', 0)} samples ({class_counts.get('Benign', 0)/len(df)*100:.1f}%)
- Malignant: {class_counts.get('Malignant', 0)} samples ({class_counts.get('Malignant', 0)/len(df)*100:.1f}%)
-> Dataset is moderately imbalanced (more benign cases).

Top 5 features most correlated with diagnosis:
{target_corr_sorted.head(5).to_string()}

Key observation:
- Features like 'mean concave points', 'mean perimeter', and 'mean radius'
  show strong correlation with diagnosis, meaning larger and more irregular
  cell shapes are strong indicators of malignancy.
- Malignant tumors consistently show higher values for size-related and
  concavity-related features compared to benign tumors (seen clearly in boxplots).
- No missing data was found, so no imputation was required.
"""

with open("/mnt/user-data/outputs/eda_insights_summary.txt", "w") as f:
    f.write(insights)

print(insights)
print("\nAll EDA outputs saved to /mnt/user-data/outputs/")
