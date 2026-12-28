
# Telecom Customer Churn Prediction

Machine learning project for predicting customer churn using the Iranian Churn Dataset from the UCI Machine Learning Repository.

## Project Overview

The goal is to predict whether a telecom customer will leave the company (Churn = 1) or remain (Churn = 0).

The project includes:
- Exploratory Data Analysis (EDA)
- Group-aware Train/Test splitting
- Comparison of 7 classification algorithms
- 5-fold Group Cross-Validation
- Hyperparameter tuning with RandomizedSearchCV
- Final evaluation on a held-out test set
- Model serialization and customer predictions

## Dataset

Source: [UCI Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)

- 3,150 observations
- 13 input features
- Binary target: Churn
- Class imbalance
- Repeated customer feature profiles

Identical feature profiles are grouped during splitting to reduce overlap between training and test data.

## Model Comparison

Mean scores from 5-fold GroupKFold cross-validation:

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.5271 | 0.8824 | 0.6591 |
| Random Forest | 0.8962 | 0.8230 | 0.8578 |
| Gradient Boosting | 0.8523 | 0.7726 | 0.8099 |
| Extra Trees | 0.8888 | 0.8452 | 0.8661 |
| HistGradientBoosting | 0.9085 | 0.8462 | 0.8753 |
| SVM (RBF) | 0.5623 | 0.9320 | 0.7002 |
| KNN | 0.8546 | 0.8035 | 0.8271 |

## Hyperparameter Tuning

Three leading models were tuned using RandomizedSearchCV with GroupKFold.

| Model | Best CV F1 |
|---|---:|
| Extra Trees | 0.8877 |
| HistGradientBoosting | 0.8805 |
| Random Forest | 0.8693 |

Selected model: ExtraTreesClassifier.

## Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 0.9591 |
| Precision | 0.8556 |
| Recall | 0.8556 |
| F1 | 0.8556 |

Confusion matrix:

```text
[[533, 13],
 [ 13, 77]]
```

The final test set contains 636 observations.

## Installation

```bash
git clone https://github.com/llxGit/telecom-churn-prediction.git
cd telecom-churn-prediction
python -m pip install -r requirements.txt
```

## Usage

Run exploratory analysis:

```bash
python -m src.eda
```

Compare models:

```bash
python -m src.model_compare
```

Tune hyperparameters:

```bash
python -m src.tune
```

Train, evaluate, and save the selected model:

```bash
python -m src.evaluate
```

Load the saved model and generate example predictions:

```bash
python -m src.predict
```

The trained model is saved locally to `models/best_model.joblib`.

## Limitations

- The dataset is relatively small.
- Class imbalance affects classification metrics.
- The `Status` feature is closely related to customer activity and should be validated for availability and potential target leakage in real-world deployment.
- Predicted probabilities have not been calibrated.
- Example predictions from the dataset are demonstrations, not an independent validation.

---

# Прогнозирование оттока клиентов

Проект машинного обучения для прогнозирования ухода клиентов телекоммуникационной компании.

## Описание

Цель проекта — определить, уйдёт клиент (`Churn = 1`) или останется (`Churn = 0`).

Реализованы:
- Разведочный анализ данных (EDA)
- Разделение Train/Test с учётом одинаковых профилей
- Сравнение семи алгоритмов классификации
- Пятикратная групповая кросс-валидация
- Подбор гиперпараметров
- Финальная оценка на тестовой выборке
- Сохранение и загрузка обученной модели

## Результаты

Лучшая модель после настройки — **Extra Trees**.

- F1 при подборе через CV: **0.8877**
- Accuracy на тестовой выборке: **0.9591**
- Precision: **0.8556**
- Recall: **0.8556**
- F1: **0.8556**

Из 90 действительно ушедших клиентов модель правильно определила 77.

## Запуск

Установка зависимостей:

```bash
python -m pip install -r requirements.txt
```

Сравнение алгоритмов:

```bash
python -m src.model_compare
```

Подбор параметров:

```bash
python -m src.tune
```

Финальное обучение, оценка и сохранение модели:

```bash
python -m src.evaluate
```

Прогнозирование:

```bash
python -m src.predict
```

## Ограничения

Признак `Status` тесно связан с активностью клиента, поэтому для реального применения необходимо проверить, доступен ли он на момент прогнозирования и не создаёт ли утечку информации.

Оценки вероятностей не проходили отдельную калибровку. Результаты получены на относительно небольшом датасете и не гарантируют аналогичного качества на новых данных.
