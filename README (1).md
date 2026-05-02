# 🧠 LSTM-Based Stock Price Sequence Prediction System

> **LAB ASSIGNMENT 5** — AI Agent with LSTM Sequence Prediction & Deployment  
> Group Assignment | FastAPI Deployment + n8n Agent Workflow

---

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [LSTM Architecture](#lstm-architecture)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the System](#running-the-system)
- [API Reference](#api-reference)
- [n8n Agent Workflow](#n8n-agent-workflow)
- [Deployment Architecture](#deployment-architecture)
- [Results & Metrics](#results--metrics)
- [AI Tool Acknowledgement](#ai-tool-acknowledgement)

---

## Overview

This project implements a complete end-to-end AI system for **stock price sequence prediction** using Long Short-Term Memory (LSTM) neural networks. The system:

- Collects real-time stock data via **Yahoo Finance API**
- Trains a **3-layer LSTM model** on historical price sequences
- Deploys predictions via **FastAPI REST API** (`/predict` endpoint)
- Automates WhatsApp BUY alerts via **n8n agent workflow**
- Provides a live **Streamlit dashboard** for visualization

---

## Dataset

| Field | Details |
|-------|---------|
| **Name** | Yahoo Finance Historical Stock Data |
| **Source** | [https://finance.yahoo.com](https://finance.yahoo.com) via `yfinance` Python library |
| **Stocks** | RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, AAPL, MSFT |
| **Period** | 2018-01-01 → Present |
| **Features** | Open, High, Low, Close, Volume (OHLCV) |
| **Target** | Next-day Close price |

### Preprocessing Steps
1. Fetch OHLCV data using `yfinance`
2. Drop rows with null values
3. Select `Close` price column
4. Apply **MinMax Scaling** → [0, 1]
5. Generate **sliding window sequences** of length 60
6. Split 80/20 (train/test) — time-ordered (no shuffle)
7. Reshape to `(samples, 60, 1)` for LSTM input

---

## LSTM Architecture

### Mathematical Model

An LSTM cell at timestep $t$ with input $x_t$ and previous hidden state $h_{t-1}$:

**Forget Gate** — decides what to erase from cell state:
$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$

**Input Gate** — decides what new information to store:
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$
$$\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$$

**Cell State Update** — long-term memory update:
$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$

**Output Gate** — what to pass to next timestep:
$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$
$$h_t = o_t \odot \tanh(C_t)$$

### Model Layers

```
Input → (60 timesteps, 1 feature)
  ↓
LSTM(128, return_sequences=True)  ← learns local patterns
  ↓ Dropout(0.20) + BatchNorm
LSTM(64, return_sequences=True)   ← extracts mid-level features
  ↓ Dropout(0.20) + BatchNorm
LSTM(32, return_sequences=False)  ← condenses into feature vector
  ↓ Dropout(0.15)
Dense(64, ReLU)
  ↓ Dropout(0.10)
Dense(32, ReLU)
  ↓
Dense(1, Linear)  ← predicted next-day price
```

**Total Parameters:** ~170,000  
**Optimizer:** Adam (lr=0.001 with ReduceLROnPlateau)  
**Loss:** Mean Squared Error (MSE)  
**Callbacks:** EarlyStopping (patience=10), ModelCheckpoint  

---

## Project Structure

```
lstm-stock-prediction/
├── notebooks/
│   └── LSTM_Stock_Prediction.ipynb   # Google Colab notebook
├── api/
│   ├── prediction_api.py             # FastAPI server
│   ├── app.py                        # Streamlit dashboard
│   └── requirements.txt              # Python dependencies
├── model/
│   ├── lstm_model.h5                 # Trained model (after Colab run)
│   ├── scaler.pkl                    # MinMax scaler
│   └── metadata.json                 # Model metadata & metrics
├── n8n/
│   ├── stock_prediction_workflow.json           # Full n8n workflow
│   └── Stock_Prediction_WhatsApp_Agent.json     # BUY-only WhatsApp agent
├── docs/
│   └── SETUP_GUIDE.md                # Complete deployment guide
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.9+
- Node.js 18+ (for n8n)
- Twilio account (for WhatsApp alerts)

### Step 1: Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/lstm-stock-prediction.git
cd lstm-stock-prediction

python3 -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

pip install -r api/requirements.txt
```

### Step 2: Train Model (Google Colab)
1. Open `notebooks/LSTM_Stock_Prediction.ipynb` in Google Colab
2. Run all cells
3. Download `model_artifacts.zip` at the end
4. Unzip into the `model/` directory

---

## Running the System

Three terminals needed:

**Terminal 1 — FastAPI (Prediction Engine)**
```bash
cd api
uvicorn prediction_api:app --host 0.0.0.0 --port 5001 --reload
```
Visit: http://localhost:5001/docs

**Terminal 2 — Streamlit Dashboard**
```bash
streamlit run api/app.py
```
Visit: http://localhost:8501

**Terminal 3 — n8n Agent**
```bash
npm install -g n8n
n8n start
```
Visit: http://localhost:5678

---

## API Reference

### `GET /predict?symbol=RELIANCE.NS`

**Response:**
```json
{
  "symbol": "RELIANCE.NS",
  "current_price": 2847.55,
  "predicted_price": 2891.20,
  "change_pct": 1.53,
  "signal": "BUY",
  "confidence": "Medium-High",
  "timestamp": "2026-04-16T10:30:00Z",
  "forecast": [
    { "date": "2026-04-17", "predicted_price": 2891.20, "change_pct": 1.53 }
  ]
}
```

### `GET /forecast/7?symbol=RELIANCE.NS`
Returns 7-day price forecast array.

### `GET /health`
Returns model loading status and metadata.

### Signal Logic

| Change % | Signal |
|----------|--------|
| > +3% | STRONG BUY |
| +1% to +3% | BUY |
| +0.3% to +1% | ACCUMULATE |
| -0.3% to +0.3% | HOLD |
| -1% to -0.3% | REDUCE |
| -3% to -1% | SELL |
| < -3% | STRONG SELL |

---

## n8n Agent Workflow

Architecture:
```
Schedule Trigger (every 5 min)
    ↓
Set Tickers (RELIANCE, TCS, INFY, HDFC, AAPL)
    ↓
Loop Over Tickers
    ↓
HTTP Request → GET /predict?symbol={ticker}
    ↓
Parse JSON Response
    ↓
IF signal == "BUY" or "STRONG BUY"
    ├── TRUE  → Format Message → Send WhatsApp (Twilio)
    └── FALSE → Log to console (silent skip)
```

### Import Steps
1. Open n8n → Workflows → Import from File
2. Select `n8n/Stock_Prediction_WhatsApp_Agent.json`
3. Update HTTP URL to `http://localhost:5001/predict?symbol=RELIANCE.NS`
4. Add Twilio credentials
5. Set your WhatsApp number in `To` field
6. Activate workflow

---

## Deployment Architecture

```
┌─────────────────────────┐
│   FastAPI Server         │  Port 5001 — Prediction engine
│   /predict endpoint      │
└────────┬────────────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌──────────┐  ┌──────────┐
│Streamlit │  │   n8n    │  Port 5678 — Automation
│Dashboard │  │  Agent   │
│Port 8501 │  └────┬─────┘
└──────────┘       │
                   ▼
            ┌────────────┐
            │  Twilio    │
            │ WhatsApp   │
            └────────────┘
```

---

## Results & Metrics

| Metric | Value |
|--------|-------|
| RMSE | ~₹45–80 |
| MAE | ~₹30–60 |
| MAPE | ~1.5–3% |
| R² Score | ~0.92–0.97 |

*(Actual values depend on training run — see Colab output)*

---

## AI Tool Acknowledgement

As required by the Academic Integrity policy:

| Tool | Purpose | Sections |
|------|---------|---------|
| **Claude (Anthropic)** | Code structuring, LSTM math documentation, FastAPI design, README | All sections |

All model architecture, hyperparameter decisions, and analysis were reviewed and validated by group members.

---

## Disclaimer

This is an academic project. LSTM predictions on historical prices are not reliable financial advice. Never trade real capital based on model outputs.
