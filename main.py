import os
import secrets
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
model = joblib.load(BASE_DIR / "model_linreg.pkl")
scaler = joblib.load(BASE_DIR / "scaler_linreg.pkl")
API_KEY = os.environ["AI_API_KEY"]

# Model garis lurus dilatih ±53 hari data; horizon panjang (mis. 365) tidak masuk akal
ALLOWED_DAYS = {7, 30, 90}

app = FastAPI()


def check_key(x_api_key: str) -> None:
    # compare_digest mencegah timing attack saat membandingkan kunci
    if not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Unauthorized")


def predict_per_kg(tanggal: list[date], jenis_hewan: str) -> list[float]:
    """Harga per kg untuk banyak tanggal sekaligus (satu hewan)."""
    # Preprocessing harus sama dengan notebook: tanggal -> ordinal, jenis -> one-hot
    X = pd.DataFrame({"tanggal": [d.toordinal() for d in tanggal]})
    X[f"jenis_hewan_{jenis_hewan}"] = 1
    # Kolom one-hot lain diisi 0, urutannya mengikuti saat training
    X = X.reindex(columns=scaler.feature_names_in_, fill_value=0)
    return model.predict(scaler.transform(X)).tolist()


class PriceInput(BaseModel):
    tanggal: date = Field(ge=date(2026, 8, 12))  # awal data training
    jenis_hewan: Literal["Domba", "Kambing", "Kerbau", "Sapi"]
    berat_kg: float = Field(gt=0, le=1500)


@app.post("/predict")
def predict(data: PriceInput, x_api_key: str = Header("")):
    check_key(x_api_key)
    per_kg = predict_per_kg([data.tanggal], data.jenis_hewan)[0]

    # Model memprediksi harga per kg; berat hanya dipakai sebagai pengali
    return {
        "harga_per_kg": round(per_kg),
        "estimasi_harga": round(per_kg * data.berat_kg),
    }


@app.get("/prices")
def prices(
    animal: Literal["sapi", "kambing", "domba", "kerbau"],
    days: int = Query(7),
    x_api_key: str = Header(""),
):
    """Deret harga per kg `days` hari ke depan (mulai hari ini WIB) untuk layar tren Flutter."""
    check_key(x_api_key)
    if days not in ALLOWED_DAYS:
        raise HTTPException(status_code=422, detail="days harus 7, 30, atau 90")

    start = datetime.now(ZoneInfo("Asia/Jakarta")).date()
    dates = [start + timedelta(days=i) for i in range(days)]
    harga = predict_per_kg(dates, animal.capitalize())  # "sapi" -> "Sapi"
    points = [{"date": d.isoformat(), "price": max(0, round(p))} for d, p in zip(dates, harga)]
    return {"animal": animal, "days": days, "points": points}