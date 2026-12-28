import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from src.data_loader import load_data

X, y = load_data()

df = pd.concat([X, y], axis=1)

X = df.drop(columns=['Churn'])
y = df['Churn']


def split_data(X, y):
    groups_po_hescham = pd.util.hash_pandas_object(
        X.drop(columns=["Status"]),
        index=False
    )

    splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
    )

    train_idx, test_idx = next(
    splitter.split(X, y, groups=groups_po_hescham)
    )


    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    return X_train, X_test, y_train, y_test

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = split_data(X, y)

    print('train:', X_train.shape)
    print('test:', X_test.shape)

    print('train churn:')
    print(y_train.value_counts(normalize=True) *100)

    print('Test churn:')
    print(y_test.value_counts(normalize=True) * 100)

