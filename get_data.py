import pandas as pd
from sklearn.datasets import fetch_california_housing
import os

# Create the data directory if it doesn't exist
os.makedirs("data/raw", exist_ok=True)

# Fetch the dataset
housing = fetch_california_housing()

# Create a DataFrame
df = pd.DataFrame(data=housing.data, columns=housing.feature_names)
df['MedHouseVal'] = housing.target

# Save to a CSV file in the raw data directory
df.to_csv("data/raw/housing.csv", index=False)

print("Raw data saved to data/raw/housing.csv")