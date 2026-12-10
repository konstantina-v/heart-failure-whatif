import pandas as pd
from ucimlrepo import fetch_ucirepo

# Download dataset 519 (Heart Failure Clinical Records) from UCI
heart = fetch_ucirepo(id=519)

# ucimlrepo gives the inputs (features) and the outcome (target) separately
X = heart.data.features
y = heart.data.targets

# Put them side by side in one table so we can explore everything together
df = pd.concat([X, y], axis=1)

print("Shape (rows, columns):", df.shape)
print()
print(df.head())
print()
print(df.columns.tolist())



print()
print("Outcome counts:")
print(df["death_event"].value_counts())
print()
print("Outcome proportions:")
print(df["death_event"].value_counts(normalize=True).round(3))

print()
print("Missing values per column:")
print(df.isna().sum())


pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print()
print("Summary statistics:")
print(df.describe().round(2).T)
print()
print("Average per outcome group (0 = survived, 1 = died):")
print(df.groupby("death_event").mean().round(2).T)

print()
print("Median per outcome group (better for skewed columns like CPK):")
print(df.groupby("death_event").median().round(2).T)
