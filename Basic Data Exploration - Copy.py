# -*- coding: utf-8 -*-
"""
Created on Sat Dec  5 14:43:16 2026

@author: arman
"""

# COMP237 - NLP Group Project
# Basic Data Exploration

import pandas as pd

# Load the YouTube comments dataset
df = pd.read_csv("Youtube03-LMFAO.csv")

# Display the first five rows
print(df.head().to_string())

# Display dataset dimensions
print("\nDataset dimensions:")
print(df.shape)

# Display column names
print("\nColumn names:")
print(df.columns.tolist())

# Display data types
print("\nData types:")
print(df.dtypes)

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Count spam and non-spam comments
print("\nClass distribution:")
print(df["CLASS"].value_counts().sort_index())

# Calculate class percentages
print("\nClass percentages:")
print(df["CLASS"].value_counts(normalize=True).sort_index() * 100)

import matplotlib.pyplot as plt

# Plot class distribution
class_counts = df["CLASS"].value_counts().sort_index()

class_counts.plot(kind="bar", title="Spam vs Non-Spam Comments")

plt.xlabel("Comment Classification")
plt.ylabel("Number of Comments")
plt.xticks([0, 1], ["Non-Spam", "Spam"], rotation=0)
plt.tight_layout()
plt.show()

# Display sample non-spam comments
print("\nSample non-spam comments:")
print(df[df["CLASS"] == 0]["CONTENT"].head())

# Display sample spam comments
print("\nSample spam comments:")
print(df[df["CLASS"] == 1]["CONTENT"].head())