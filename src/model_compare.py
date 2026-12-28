import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier

from src.data_loader import load_data
from src.preprocess import split_data

X, y = load_data()

y = y['Churn']

X_train, X_test, y_train, y_test= split_data(X, y)

X_cv = X_train.drop(columns=['Status'])

groups = pd.util.hash_pandas_object(
    X_cv,
    index=False
)

models = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(
            max_iter=1000,
            class_weight='balanced'
        ))
    ]),

    'Random Forest': RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42
    ),

    'Gradient Boosting': GradientBoostingClassifier(
        random_state=42
    ),

    'Extra Trees': ExtraTreesClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42    
    ),

    'HistGradientBoosting': HistGradientBoostingClassifier(random_state=42),

    'SVM (RBF)': Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', SVC(
            kernel='rbf',
            class_weight='balanced',
            random_state=42
        ))
    ]),

    'KNN': Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', KNeighborsClassifier(
            n_neighbors=7
        ))
    ])

    
}

cv = GroupKFold(n_splits=5)

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        groups=groups,
        cv=cv,
        scoring={
            'precision': 'precision',
            'recall': 'recall',
            'f1': 'f1'
        },

        n_jobs=-1
     )

    print(f'\n{name}')
    print(f"Precision: {scores['test_precision'].mean():.4f}")
    print(f"Recall: {scores['test_recall'].mean():.4f}")
    print(f"f1: {scores['test_f1'].mean():.4f}")



