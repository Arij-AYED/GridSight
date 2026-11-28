import numpy as np
import pandas as pd
from prophet import Prophet
from src.features import load, build_features, TARGET

df = build_features(load())
train = df[df.index < "2025-01-01"]
test = df[df.index >= "2025-01-01"]


def prep(d):
    out = pd.DataFrame({"ds": d.index.tz_convert("Europe/Paris").tz_localize(None),
                        "y": d[TARGET].values,
                        "temp_cold": d["temp_cold"].values,
                        "temp_hot": d["temp_hot"].values})
    return out


m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
m.add_country_holidays(country_name="FR")
m.add_regressor("temp_cold")
m.add_regressor("temp_hot")
m.fit(prep(train))

fc = m.predict(prep(test).drop(columns="y"))
pred = fc["yhat"].values
y = test[TARGET].values

print("Prophet MAE :", round(np.mean(np.abs(y - pred))))
print("Prophet MAPE %:", round(np.mean(np.abs((y - pred) / y)) * 100, 2))