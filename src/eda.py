import pandas as pd
from src.data_loader import load_data

X, y = load_data()

df = pd.concat([X, y], axis=1)

print(df.head())
print(df.shape)

print(df.isna().sum())

print(df.duplicated().sum())


print(df.dtypes)

print(df['Churn'].value_counts())

feature_columns = df.drop(columns=['Churn']).columns.tolist()

conflicts = df.groupby(
    feature_columns,
    dropna=False
)['Churn'].nunique()


print('conflicting customer profilies:', (conflicts > 1).sum())

print(
    df.groupby('Complains')['Churn'].mean()
)

print(
    df.groupby('Status')['Churn'].mean()
)

columns = [
    "Call  Failure",
    "Seconds of Use",
    "Subscription  Length",
    "Customer Value"
]

print(df.groupby('Churn')[columns].mean().round(2))