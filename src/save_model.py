import json
import joblib
import numpy as np
import lightgbm as lgb
from src.features import load, build_features, FEATURES, TARGET

df = build_features(load())
train = df[df.index < "2024-01-01"]
calib = df[(df.index >= "2024-01-01") & (df.index < "2025-01-01")]

model = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.03, num_leaves=63,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=42, verbose=-1)
model.fit(train[FEATURES], train[TARGET])

err = np.abs(calib[TARGET] - model.predict(calib[FEATURES]))
n = len(err)
q = float(np.quantile(err, np.ceil((n + 1) * 0.9) / n))

joblib.dump(model, "models/model.joblib")
json.dump({"q": q}, open("models/conformal.json", "w"))
print("Modèle sauvegardé, q =", round(q))