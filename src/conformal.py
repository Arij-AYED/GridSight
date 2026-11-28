import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
from src.features import load, build_features, FEATURES, TARGET

df = build_features(load())
train = df[df.index < "2024-01-01"]
calib = df[(df.index >= "2024-01-01") & (df.index < "2025-01-01")]
test = df[df.index >= "2025-01-01"]

model = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.03, num_leaves=63,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=42, verbose=-1)
model.fit(train[FEATURES], train[TARGET])

# 1. Errors on the calibration set (2024)
calib_err = np.abs(calib[TARGET] - model.predict(calib[FEATURES]))

# 2. Interval width for 90% coverage
alpha = 0.10
n = len(calib_err)
q = np.quantile(calib_err, np.ceil((n + 1) * (1 - alpha)) / n)
print(f"Half-width for 90% coverage: +/- {q:.0f} MW")

# 3. Check on the test set (2025-2026)
pred = model.predict(test[FEATURES])
lower, upper = pred - q, pred + q
coverage = np.mean((test[TARGET] >= lower) & (test[TARGET] <= upper)) * 100
print(f"Real coverage on test: {coverage:.1f}% (target: 90%)")
print(f"Average interval width: {2 * q:.0f} MW")

# 4. Plot one winter week
week = test.loc["2025-01-13":"2025-01-19"]
p = model.predict(week[FEATURES])
plt.figure(figsize=(13, 4))
plt.plot(week.index, week[TARGET], label="Actual", color="black")
plt.plot(week.index, p, label="Forecast", color="tab:blue")
plt.fill_between(week.index, p - q, p + q, alpha=0.25, label="90% interval")
plt.legend(); plt.title("Forecast with 90% interval"); plt.tight_layout()
plt.savefig("docs/forecast_interval.png", dpi=200)
plt.show()