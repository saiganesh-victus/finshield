import pandas as pd

df = pd.read_csv("data/credit_card_fraud_2026.csv")

print("Shape (rows, columns):", df.shape)
print("\nColumn names & types:")
print(df.dtypes)

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nFirst 3 rows:")
print(df.head(3).T)

# Automatically check likely target/label columns
for col in df.columns:
    if any(word in col.lower() for word in ["fraud", "label", "target", "class"]):
        print(f"\nValue counts for '{col}':")
        print(df[col].value_counts(dropna=False))
        print(df[col].value_counts(normalize=True, dropna=False) * 100)