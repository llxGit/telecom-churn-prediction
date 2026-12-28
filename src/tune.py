import pandas as pd 

from sklearn.ensemble import(
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)

from sklearn.model_selection import(
    GroupKFold,
    RandomizedSearchCV
)

from src.data_loader import load_data
from src.preprocess import split_data

X, y = load_data()
y = y['Churn']

X_train, X_test, y_train, y_test = split_data(
    X,
    y
)

X_cv = X_train.drop(columns=['Status'])

groups = pd.util.hash_pandas_object(
    X_cv,
    index=False
)

models = {
    'HistGradientBoosting': (
        HistGradientBoostingClassifier(random_state=42),
        {
            'max_iter': [100, 200, 300],
            'learning_rate': [0.03, 0.05, 0.1],
            'max_leaf_nodes': [15, 31, 63],
            'max_depth': [None, 5, 10],
            'l2_regularization': [0.0, 0.1, 1.0]
        }
    ),

    'Extra Trees': (
        ExtraTreesClassifier(
            class_weight='balanced',
            random_state=42
        ),
        {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 0.7, None]
        }
    ),

    'Random Forest': (
        RandomForestClassifier(
            class_weight='balanced',
            random_state=42
        ),
        {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 0.7, None]
        }
    )
}

cv = GroupKFold(n_splits=5)

results = {}

for name, (model, params) in models.items():

    print(f'\ntuning {name}..')

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=params,
        n_iter=12,
        scoring='f1',
        cv=cv,
        n_jobs=-1,
        random_state=42,
        verbose=1
    )

    search.fit(
        X_train, 
        y_train,
        groups=groups
    )

    results[name] = search.best_score_

    print(f'\n{name}')
    print('best parameters:', search.best_params_)
    print(f'best cv F1: {search.best_score_:.4f}')

print('\nFInAL RANKING')

for name, score in sorted(
    results.items(),
    key=lambda item: item[1],
    reverse=True
):
    print(f'{name}: {score:.4f}')