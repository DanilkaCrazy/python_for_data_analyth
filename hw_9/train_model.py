import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle
import zipfile
import os

# Распаковка, если файл ещё не распакован
if not os.path.exists('train.csv'):
    with zipfile.ZipFile('train_data.zip', 'r') as zip_ref:
        zip_ref.extractall('.')

# Загрузка данных
df = pd.read_csv('train.csv')

# Выбираем признаки (числовые и категориальные)
numeric_features = ['total_square', 'rooms', 'floor', 'postcode']
categorical_features = ['city', 'district', 'source']  # можно добавить 'settlement' при желании

features = numeric_features + categorical_features
target = 'price'

# Удаляем строки, где цена неизвестна
df = df.dropna(subset=[target])

X = df[features]
y = df[target]

# Предобработка числовых: заполнение медианой + стандартизация
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Предобработка категориальных: заполнение самой частой категорией + one-hot
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Модель (линейная регрессия)
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Обучение
model.fit(X, y)

# Сохраняем модель и вспомогательные данные для интерфейса
# min/max для числовых признаков
min_vals = X[numeric_features].min().to_dict()
max_vals = X[numeric_features].max().to_dict()

# Уникальные значения для категориальных признаков (из всей выборки)
cat_values = {col: X[col].dropna().unique().tolist() for col in categorical_features}

with open('model.pkl', 'wb') as f:
    pickle.dump({
        'model': model,
        'features': features,
        'numeric_features': numeric_features,
        'categorical_features': categorical_features,
        'min_vals': min_vals,
        'max_vals': max_vals,
        'cat_values': cat_values
    }, f)

print("Модель обучена и сохранена как model.pkl")
print(f"Признаки: {features}")
print(f"Числовые: {numeric_features}")
print(f"Категориальные: {categorical_features}")