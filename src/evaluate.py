from pathlib import Path

import joblib

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.data_loader import load_data
from src.preprocess import split_data


X, y = load_data()
y = y['Churn']


X_train, X_test, y_train, y_test = split_data(X, y)

model = ExtraTreesClassifier(
    n_estimators=100,
    min_samples_split=5,
    min_samples_leaf=1,
    max_features=None,
    max_depth=20,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print('\nFINAL TEST RESUlTS')

print(f'accuracy: {accuracy_score(y_test, y_pred):.4f}')
print(f'Precision: {precision_score(y_test, y_pred):.4f}')
print(f'recall: {recall_score(y_test, y_pred):.4f}')
print(f'F1: {f1_score(y_test, y_pred):.4f}')

print('\nConfusion matrix:')
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print('\nClassification report:')
print(classification_report(y_test, y_pred, digits=4))

Path('models').mkdir(exist_ok=True)

model_path = 'models/best_model.joblib'
joblib.dump(model, model_path)

print(f'model saved to: {model_path}')

