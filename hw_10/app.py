import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Загрузка модели (кэшируем)
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        data = pickle.load(f)
    return (data['model'], data['features'], data['numeric_features'],
            data['categorical_features'], data['min_vals'], data['max_vals'],
            data['cat_values'])

(model, features, num_features, cat_features,
 min_vals, max_vals, cat_values) = load_model()

st.set_page_config(page_title="Калькулятор стоимости недвижимости")
st.title("Прогноз стоимости недвижимости")
st.markdown("Введите характеристики объекта:")

input_data = {}

# --- Числовые поля ---
for col in num_features:
    min_val = float(min_vals[col])
    max_val = float(max_vals[col])
    
    # Определяем тип и шаг в зависимости от признака
    if col == 'rooms':
        min_val = int(min_val)
        max_val = int(max_val)
        value = st.number_input(
            f"{col} (количество комнат)",
            min_value=min_val,
            max_value=max_val,
            value=int((min_val + max_val) // 2),
            step=1,
            format="%d"
        )
    elif col == 'postcode':
        # Почтовый индекс – целое, но может быть большим
        min_val = int(min_val)
        max_val = int(max_val)
        value = st.number_input(
            f"{col} (почтовый индекс)",
            min_value=min_val,
            max_value=max_val,
            value=int((min_val + max_val) // 2),
            step=1,
            format="%d"
        )
    elif col == 'floor':
        # Этаж – целое
        min_val = int(min_val)
        max_val = int(max_val)
        value = st.number_input(
            f"{col} (этаж)",
            min_value=min_val,
            max_value=max_val,
            value=int((min_val + max_val) // 2),
            step=1,
            format="%d"
        )
    else:
        # total_square – вещественное
        value = st.number_input(
            f"{col} (кв. м)",
            min_value=min_val,
            max_value=max_val,
            value=(min_val + max_val) / 2.0,
            step=0.5,
            format="%.2f"
        )
    input_data[col] = value

# --- Категориальные поля ---
for col in cat_features:
    options = cat_values[col]
    # Если вариантов много, можно использовать selectbox
    selected = st.selectbox(
        f"{col}",
        options,
        index=0
    )
    input_data[col] = selected

# Кнопка для расчёта
if st.button("Рассчитать стоимость"):
    # Создаём DataFrame с колонками в нужном порядке
    df_input = pd.DataFrame([input_data])[features]
    
    # Предсказание
    prediction = model.predict(df_input)[0]
    
    # Форматируем результат (например, в миллионах для наглядности)
    if prediction >= 1e6:
        st.success(f"Прогнозируемая стоимость: {prediction/1e6:.2f} млн руб.")
    else:
        st.success(f"Прогнозируемая стоимость: {prediction:,.0f} руб.")