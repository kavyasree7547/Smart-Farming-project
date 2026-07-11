"""
eda.py
-------
Exploratory Data Analysis for the Smart Farming dataset.
Follows the same analysis method as the original research notebook:
cleaning (mean/mode imputation, duplicate removal), summary statistics,
distribution plots, categorical breakdowns, relationship plots, a
box plot across features, an average-value trend, and a correlation
heatmap.

Plots are saved to the eda_outputs/ folder (instead of interactive
plt.show(), since this runs outside a notebook).

Run:
    python eda.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend — saves files instead of displaying
import matplotlib.pyplot as plt

DATA_PATH = "Smart_Farming_Realistic_1020.xlsx"
OUTPUT_DIR = "eda_outputs"

NUMERIC_FEATURES = ["Nitrogen", "Phosphorus", "Potassium", "Temperature", "Humidity", "pH", "Rainfall"]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("SMART FARMING PROJECT — EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    df = pd.read_excel(DATA_PATH)
    print("\nDataset Loaded Successfully.")

    print("\nFirst 5 Records")
    print(df.head())

    print("\nLast 5 Records")
    print(df.tail())

    print("\nDataset Shape")
    print(df.shape)

    print("\nDataset Information")
    df.info()

    print("\nMissing Values Before Cleaning")
    print(df.isnull().sum())

    # Mean-impute numeric columns, mode-impute categorical columns
    numeric_columns = df.select_dtypes(include=np.number).columns
    for col in numeric_columns:
        df[col] = df[col].fillna(df[col].mean())

    categorical_columns = df.select_dtypes(include=["object", "string"]).columns
    for col in categorical_columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    print("\nMissing Values After Cleaning")
    print(df.isnull().sum())

    print("\nDuplicate Records Before Cleaning")
    print(df.duplicated().sum())

    df = df.drop_duplicates()

    print("\nDuplicate Records After Cleaning")
    print(df.duplicated().sum())

    print("\nNew Dataset Shape")
    print(df.shape)

    print("\nStatistical Summary")
    print(df.describe())

    print("\nCrop Distribution")
    print(df["Crop"].value_counts())

    # ---- Distribution histograms for each numeric feature ----
    for col in NUMERIC_FEATURES:
        plt.figure(figsize=(8, 5))
        plt.hist(df[col], bins=15)
        plt.title(f"{col} Distribution")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.grid(True)
        plt.savefig(f"{OUTPUT_DIR}/hist_{col.lower()}.png", dpi=120, bbox_inches="tight")
        plt.close()

    # ---- Crop distribution: bar + pie ----
    crop_count = df["Crop"].value_counts()

    plt.figure(figsize=(10, 6))
    plt.bar(crop_count.index, crop_count.values)
    plt.title("Crop Distribution")
    plt.xlabel("Crop")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.savefig(f"{OUTPUT_DIR}/crop_distribution_bar.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 8))
    plt.pie(crop_count.values, labels=crop_count.index, autopct="%1.1f%%", startangle=90)
    plt.title("Crop Distribution")
    plt.savefig(f"{OUTPUT_DIR}/crop_distribution_pie.png", dpi=120, bbox_inches="tight")
    plt.close()

    # ---- Fertilizer distribution: bar + pie ----
    fert_count = df["Fertilizer"].value_counts()

    plt.figure(figsize=(10, 6))
    plt.bar(fert_count.index, fert_count.values)
    plt.title("Fertilizer Distribution")
    plt.xlabel("Fertilizer")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.savefig(f"{OUTPUT_DIR}/fertilizer_distribution_bar.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 8))
    plt.pie(fert_count.values, labels=fert_count.index, autopct="%1.1f%%", startangle=90)
    plt.title("Fertilizer Distribution")
    plt.savefig(f"{OUTPUT_DIR}/fertilizer_distribution_pie.png", dpi=120, bbox_inches="tight")
    plt.close()

    # ---- Relationship scatter plots ----
    plt.figure(figsize=(8, 5))
    plt.scatter(df["Nitrogen"], df["Rainfall"])
    plt.title("Nitrogen vs Rainfall")
    plt.xlabel("Nitrogen")
    plt.ylabel("Rainfall")
    plt.grid(True)
    plt.savefig(f"{OUTPUT_DIR}/scatter_nitrogen_rainfall.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(df["Temperature"], df["Humidity"])
    plt.title("Temperature vs Humidity")
    plt.xlabel("Temperature")
    plt.ylabel("Humidity")
    plt.grid(True)
    plt.savefig(f"{OUTPUT_DIR}/scatter_temperature_humidity.png", dpi=120, bbox_inches="tight")
    plt.close()

    # ---- Box plot across all numeric features ----
    plt.figure(figsize=(12, 6))
    plt.boxplot([df[col] for col in NUMERIC_FEATURES])
    plt.xticks(range(1, len(NUMERIC_FEATURES) + 1), NUMERIC_FEATURES, rotation=30)
    plt.title("Box Plot of Agricultural Features")
    plt.savefig(f"{OUTPUT_DIR}/boxplot_features.png", dpi=120, bbox_inches="tight")
    plt.close()

    # ---- Average value trend across features ----
    average_values = [df[col].mean() for col in NUMERIC_FEATURES]

    plt.figure(figsize=(10, 5))
    plt.plot(NUMERIC_FEATURES, average_values, marker="o")
    plt.title("Average Values of Agricultural Features")
    plt.xlabel("Features")
    plt.ylabel("Average Value")
    plt.grid(True)
    plt.savefig(f"{OUTPUT_DIR}/average_values.png", dpi=120, bbox_inches="tight")
    plt.close()

    # ---- Correlation heatmap ----
    correlation = df.select_dtypes(include="number").corr()

    plt.figure(figsize=(8, 6))
    plt.imshow(correlation, cmap="coolwarm")
    plt.colorbar()
    plt.xticks(range(len(correlation.columns)), correlation.columns, rotation=45)
    plt.yticks(range(len(correlation.columns)), correlation.columns)
    plt.title("Correlation Heatmap")
    for i in range(len(correlation.columns)):
        for j in range(len(correlation.columns)):
            plt.text(j, i, round(correlation.iloc[i, j], 2), ha="center", va="center", color="black")
    plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close()

    print(f"\nAll EDA plots saved to the '{OUTPUT_DIR}/' folder.")


if __name__ == "__main__":
    main()
