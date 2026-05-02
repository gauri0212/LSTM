"""
LSTM Stock Prediction — FastAPI Server
=======================================
LAB ASSIGNMENT 5 | Group Submission

Endpoints:
  GET  /               → API info
  GET  /health         → Health check
  GET  /predict        → Predict next-day price for a stock symbol
  POST /predict        → Same via JSON body
  GET  /forecast/{n}   → Forecast next N days
  GET  /docs           → Swagger UI (auto-generated)
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from tensorflow.keras.models import load_model

# ── App Init ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="LSTM Stock Prediction API",
    description=(
        "AI-powered stock price forecasting using a trained LSTM neural network. "
        "Returns next-day price prediction and BUY / SELL / HOLD signal."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load Model Once at Startup ────────────────────────────────────────────────
MODEL_DIR = os.environ.get("MODEL_DIR", "model")

lstm_model  = None
scaler      = None
metadata    = {}

@app.on_event("startup")
async def load_artifacts():
    global lstm_model, scaler, metadata
    try:
        lstm_model = load_model(f"{MODEL_DIR}/lstm_model.h5", compile=False)
        lstm_model.compile(optimizer="adam", loss="mean_squared_error")
        scaler     = joblib.load(f"{MODEL_DIR}/scaler.pkl")
        with open(f"{MODEL_DIR}/metadata.json") as f:
            metadata = json.load(f)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"⚠️  Model load failed: {e}")
        print("   Run the Colab notebook first and download model_artifacts.zip")


# ── Pydantic Schemas ──────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    symbol:  str   = Field("RELIANCE.NS", example="RELIANCE.NS")
    days:    int   = Field(1, ge=1, le=30, description="Days to forecast (1–30)")


class DayForecast(BaseModel):
    date:           str
    predicted_price: float
    change_pct:     float


class PredictResponse(BaseModel):
    symbol:          str
    current_price:   float
    predicted_price: float
    change_pct:      float
    signal:          str
    confidence:      str
    timestamp:       str
    forecast:        list[DayForecast] = []


# ── Helper Functions ──────────────────────────────────────────────────────────
def fetch_recent_data(symbol: str, seq_len: int = 60) -> np.ndarray:
    """Download last (seq_len + buffer) trading days of Close prices."""
    end   = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=seq_len * 2)).strftime("%Y-%m-%d")
    raw   = yf.download(symbol, start=start, end=end, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    if "Close" not in raw.columns or len(raw) < seq_len:
        raise HTTPException(
            status_code=400,
            detail=f"Not enough data for {symbol}. Got {len(raw)} rows, need {seq_len}."
        )

    return raw["Close"].dropna().values[-seq_len:]


def decode_signal(change_pct: float) -> tuple[str, str]:
    """Convert percentage change into trading signal + confidence label."""
    if change_pct > 3:
        return "STRONG BUY",  "High"
    elif change_pct > 1:
        return "BUY",         "Medium-High"
    elif change_pct > 0.3:
        return "ACCUMULATE",  "Medium"
    elif change_pct > -0.3:
        return "HOLD",        "Neutral"
    elif change_pct > -1:
        return "REDUCE",      "Medium"
    elif change_pct > -3:
        return "SELL",        "Medium-High"
    else:
        return "STRONG SELL", "High"


def run_forecast(prices: np.ndarray, days: int) -> list[float]:
    """Roll LSTM forecast forward `days` steps."""
    seq_len = len(prices)
    scaled  = scaler.transform(prices.reshape(-1, 1)).flatten()
    temp    = scaled.copy()
    preds   = []

    for _ in range(days):
        x_in    = temp.reshape(1, seq_len, 1)
        pred_s  = float(lstm_model.predict(x_in, verbose=0)[0, 0])
        price   = float(scaler.inverse_transform([[pred_s]])[0, 0])
        preds.append(price)
        temp = np.append(temp[1:], pred_s)

    return preds


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Info"])
def root():
    """API overview and quick-start info."""
    return {
        "name":    "LSTM Stock Prediction API",
        "version": "1.0.0",
        "status":  "online" if lstm_model else "model-not-loaded",
        "docs":    "/docs",
        "endpoints": {
            "GET /predict?symbol=RELIANCE.NS":        "Single-day prediction",
            "POST /predict":                           "Prediction via JSON body",
            "GET /forecast/7?symbol=RELIANCE.NS":     "7-day forecast",
            "GET /health":                             "Health check",
        }
    }


@app.get("/health", tags=["Info"])
def health():
    """Health check — returns model status."""
    return {
        "status":       "ok",
        "model_loaded": lstm_model is not None,
        "scaler_ready": scaler is not None,
        "metadata":     metadata,
        "timestamp":    datetime.utcnow().isoformat() + "Z",
    }


@app.get("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_get(
    symbol: str = Query("RELIANCE.NS", description="Stock ticker, e.g. RELIANCE.NS, AAPL"),
    days:   int = Query(1, ge=1, le=30, description="Days to forecast")
):
    """Predict next-day (or multi-day) stock price via GET."""
    return _predict(symbol=symbol, days=days)


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_post(body: PredictRequest):
    """Predict next-day (or multi-day) stock price via POST."""
    return _predict(symbol=body.symbol, days=body.days)


@app.get("/forecast/{days}", response_model=PredictResponse, tags=["Prediction"])
def forecast(
    days:   int = 7,
    symbol: str = Query("RELIANCE.NS", description="Stock ticker")
):
    """Forecast next N days (1–30)."""
    if days < 1 or days > 30:
        raise HTTPException(status_code=400, detail="days must be between 1 and 30")
    return _predict(symbol=symbol, days=days)


# ── Core Prediction Logic ─────────────────────────────────────────────────────
def _predict(symbol: str, days: int = 1) -> PredictResponse:
    if lstm_model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the model in Colab first."
        )

    symbol = symbol.upper().strip()
    seq_len = metadata.get("seq_len", 60)

    prices        = fetch_recent_data(symbol, seq_len)
    current_price = float(prices[-1])
    preds         = run_forecast(prices, days)

    next_price = preds[0]
    change_pct = ((next_price - current_price) / current_price) * 100
    signal, confidence = decode_signal(change_pct)

    last_date = datetime.today()
    forecast_items = [
        DayForecast(
            date=(last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d"),
            predicted_price=round(p, 2),
            change_pct=round(((p - current_price) / current_price) * 100, 2)
        )
        for i, p in enumerate(preds)
    ]

    return PredictResponse(
        symbol=symbol,
        current_price=round(current_price, 2),
        predicted_price=round(next_price, 2),
        change_pct=round(change_pct, 2),
        signal=signal,
        confidence=confidence,
        timestamp=datetime.utcnow().isoformat() + "Z",
        forecast=forecast_items,
    )


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("prediction_api:app", host="0.0.0.0", port=5001, reload=True)
