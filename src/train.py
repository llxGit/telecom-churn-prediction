from src.data_loader import load_data
from src.preprocess import split_data

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

X, y = load_data()


X_train, X_test, y_train, y_test = split_data(
    X,
    y["Churn"]
)


variants = {
    'without status': [
        col for col in X_train.columns if col !='status'
    ],
    'with status': X_train.columns.tolist()
}


for name, columns in variants.items():
    model = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(
        max_iter=1000,
        class_weight='balanced'
    ))
])

model.fit(X_train[columns], y_train)

y_pred = model.predict(X_test[columns])

print(f'\n{name}')
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall: {recall_score(y_test, y_pred):.4f}")
print(f"F1: {f1_score(y_test, y_pred):.4f}")


cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print('confudion matrix:')

print(cm)
