# Assignment: Data Loading, Analysis, and Visualization using Pandas and Matplotlib

# ---------------------------------------
# Task 1: Load and Explore the Dataset
# ---------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load the Iris dataset
try:
    iris = load_iris(as_frame=True)
    df = iris.frame
    df['species'] = df['target'].apply(lambda x: iris.target_names[x])
    print("Dataset loaded successfully!\n")
except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print(f"An error occurred: {e}")

# Display first few rows
print("First 5 rows of dataset:")
display(df.head())

# Check structure
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Clean dataset (no missing values here, but for demonstration let's fill if any)
df = df.fillna(df.mean(numeric_only=True))

# ---------------------------------------
# Task 2: Basic Data Analysis
# ---------------------------------------

# Basic statistics
print("\nStatistical summary:")
display(df.describe())

# Grouping: Mean of features per species
grouped = df.groupby("species").mean()
print("\nMean values per species:")
display(grouped)

# Observations
print("\nObservations:")
print("- Setosa tends to have smaller petal length & width compared to Versicolor and Virginica.")
print("- Virginica has the largest sepal and petal dimensions.")
print("- Sepal length is less discriminative between species compared to petal length/width.")

# Task 3: Data Visualization
plt.figure(figsize=(12, 10))

# Line Chart: Just as example, cumulative sepal length by index
plt.subplot(2, 2, 1)
df['sepal length (cm)'].cumsum().plot(kind='line')
plt.title("Line Chart: Cumulative Sepal Length")
plt.xlabel("Index")
plt.ylabel("Cumulative Sepal Length (cm)")

# Bar Chart: Average petal length per species
plt.subplot(2, 2, 2)
sns.barplot(x="species", y="petal length (cm)", data=df, estimator="mean")
plt.title("Bar Chart: Avg Petal Length per Species")

# Histogram: Distribution of sepal width
plt.subplot(2, 2, 3)
plt.hist(df['sepal width (cm)'], bins=15, edgecolor='black')
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")

# Scatter Plot: Sepal length vs Petal length
plt.subplot(2, 2, 4)
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Scatter Plot: Sepal vs Petal Length")

plt.tight_layout()
plt.show()
