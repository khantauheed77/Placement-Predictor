import pandas as pd

# Load the training dataset from CSV into a pandas DataFrame
df = pd.read_csv('train.csv')

# Print the first 5 rows to get a quick look at the data
print(df.head())

# Print column names, data types, and count of non-null values
# Useful for spotting missing values or wrong data types
print(df.info())
