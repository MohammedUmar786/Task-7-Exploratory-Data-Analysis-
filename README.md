# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv('/mnt/data/Automobile_data.csv')

# Display basic info
print("Shape:", df.shape)
print(df.head())
print(df.info())
print(df.describe())

# -------------------------------
# Data Cleaning (Basic for EDA)
# -------------------------------
# Replace '?' with NaN
df.replace('?', np.nan, inplace=True)

# Convert columns to numeric where needed
for col in df.columns:
    try:
        df[col] = pd.to_numeric(df[col])
    except:
        pass

# Check missing values
print(df.isnull().sum())

# Fill missing values (simple strategy)
df.fillna(df.median(numeric_only=True), inplace=True)

# -------------------------------
# 1. Univariate Analysis
# -------------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['price'], kde=True)
plt.title("Price Distribution")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['horsepower'], kde=True)
plt.title("Horsepower Distribution")
plt.show()

# Boxplot (Outliers)
plt.figure(figsize=(8,5))
sns.boxplot(x=df['price'])
plt.title("Price Outliers")
plt.show()

# -------------------------------
# 2. Bivariate Analysis
# -------------------------------
plt.figure(figsize=(8,5))
sns.scatterplot(x='horsepower', y='price', data=df)
plt.title("Horsepower vs Price")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x='fuel-type', y='price', data=df)
plt.title("Fuel Type vs Price")
plt.show()

plt.figure(figsize=(8,5))
sns.barplot(x='body-style', y='price', data=df)
plt.title("Body Style vs Price")
plt.xticks(rotation=45)
plt.show()

# -------------------------------
# 3. Multivariate Analysis
# -------------------------------
plt.figure(figsize=(8,5))
sns.scatterplot(x='engine-size', y='price', hue='fuel-type', data=df)
plt.title("Engine Size vs Price (Fuel Type)")
plt.show()

# Pairplot
sns.pairplot(df[['price', 'horsepower', 'engine-size', 'curb-weight']])
plt.show()

# -------------------------------
# 4. Correlation Heatmap
# -------------------------------
plt.figure(figsize=(10,8))
corr = df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# -------------------------------
# 5. Additional Insights
# -------------------------------
# Top expensive cars by make
print(df.groupby('make')['price'].mean().sort_values(ascending=False).head())

# Fuel type distribution
print(df['fuel-type'].value_counts())# Task-7-Exploratory-Data-Analysis-
