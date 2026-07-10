import pickle
import pandas as pd
from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import uvicorn

with open('model.pkl', 'rb') as f:
    data = pickle.load(f)

model = data['model']
features = data['features']
numeric_features = data['numeric_features']
categorical_features = data['categorical_features']
cat_values = data['cat_values']  


app = FastAPI(
    title="Real Estate Price Prediction API",
    description="API для прогнозирования стоимости недвижимости",
    version="1.0"
)


class PredictionInput(BaseModel):
    total_square: float
    rooms: int
    floor: int
    postcode: int
    city: str
    district: str
    source: str


@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.get("/predict_get")
async def predict_get(
    total_square: float = Query(..., description="Общая площадь, кв. м"),
    rooms: int = Query(..., description="Количество комнат"),
    floor: int = Query(..., description="Этаж"),
    postcode: int = Query(..., description="Почтовый индекс"),
    city: str = Query(..., description="Город"),
    district: str = Query(..., description="Район"),
    source: str = Query(..., description="Источник объявления")
):
    # Собираем данные в DataFrame
    input_dict = {
        "total_square": total_square,
        "rooms": rooms,
        "floor": floor,
        "postcode": postcode,
        "city": city,
        "district": district,
        "source": source
    }
    df_input = pd.DataFrame([input_dict])[features]
    
    try:
        prediction = model.predict(df_input)[0]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка предсказания: {str(e)}")
    
    return {
        "prediction": prediction,
        "prediction_millions": round(prediction / 1e6, 2)
    }

@app.post("/predict_post")
async def predict_post(input_data: PredictionInput):
    # Преобразуем Pydantic модель в словарь
    input_dict = input_data.dict()
    df_input = pd.DataFrame([input_dict])[features]
    
    try:
        prediction = model.predict(df_input)[0]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка предсказания: {str(e)}")
    
    return {
        "prediction": prediction,
        "prediction_millions": round(prediction / 1e6, 2)
    }

if __name__ == "__main__":
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)