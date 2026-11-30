import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from src.features import load, build_features, FEATURES, TARGET

app = FastAPI(title="GridSight API")

model = joblib.load("models/model.joblib")
Q = json.load(open("models/conformal.json"))["q"]
DF = build_features(load())


@app.get("/health")
def health():
    return {"status": "ok", "rows": len(DF)}


@app.get("/forecast")
def forecast(date: str):
    day = pd.Timestamp(date, tz="Europe/Paris")
    start, end = day.tz_convert("UTC"), (day + pd.Timedelta(days=1)).tz_convert("UTC")
    rows = DF[(DF.index >= start) & (DF.index < end)]
    if rows.empty:
        raise HTTPException(404, "Date hors de la plage disponible")
    pred = model.predict(rows[FEATURES])
    return {
        "date": date,
        "interval_halfwidth_mw": round(Q),
        "hours": [
            {"hour": int(h), "forecast": round(float(p)),
             "lower": round(float(p - Q)), "upper": round(float(p + Q)),
             "actual": round(float(a))}
            for h, p, a in zip(rows["hour"], pred, rows[TARGET])
        ],
    }