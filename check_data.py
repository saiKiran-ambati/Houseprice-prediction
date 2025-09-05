import pandas as pd

# Load data
df = pd.read_csv('data/AmesHousing.csv')

print("Dataset shape:", df.shape)
print("\nColumns:")
for i, col in enumerate(df.columns):
    print(f"{i+1}. {col}")

print("\nFirst few rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

# Look for price-related columns
price_columns = [col for col in df.columns if 'price' in col.lower() or 'sale' in col.lower()]
print(f"\nPotential price columns: {price_columns}") 