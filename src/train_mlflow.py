import numpy as np
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
from src.features import load, build_features, FEATURES, TARGET

df = build_features(load())
train = df[df.index < "2024-01-01"]
val = df[(df.index >= "2024-01-01") & (df.index < "2025-01-01")]
test = df[df.index >= "2025-01-01"]

params = dict(n_estimators=1000, learning_rate=0.03, num_leaves=31,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              random_state=42, verbose=-1)

mlflow.set_experiment("gridsight")

with mlflow.start_run(run_name="lightgbm_v2"):
    mlflow.log_params(params)

    model = lgb.LGBMRegressor(**params)
    model.fit(train[FEATURES], train[TARGET])

    pred = model.predict(test[FEATURES])
    y = test[TARGET].values
    mlflow.log_metric("test_mae", float(np.mean(np.abs(y - pred))))
    mlflow.log_metric("test_rmse", float(np.sqrt(np.mean((y - pred) ** 2))))
    mlflow.log_metric("test_mape", float(np.mean(np.abs((y - pred) / y)) * 100))

    mlflow.lightgbm.log_model(model, "model")
    print("Run enregistre.")