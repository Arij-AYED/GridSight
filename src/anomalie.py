import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from src.features import load, build_features, FEATURES, TARGET

df = build_features(load())
train = df[df.index < "2024-01-01"]
calib = df[(df.index >= "2024-01-01") & (df.index < "2025-01-01")]
test = df[df.index >= "2025-01-01"].copy()

model = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.03, num_leaves=63,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=42, verbose=-1)
model.fit(train[FEATURES], train[TARGET])

# Méthode 1 : résidus (seuil = 3 fois l'écart typique de 2024)
calib_res = calib[TARGET] - model.predict(calib[FEATURES])
seuil = 3 * calib_res.std()
test["pred"] = model.predict(test[FEATURES])
test["res"] = test[TARGET] - test["pred"]
test["anom_res"] = test["res"].abs() > seuil

# Méthode 2 : Isolation Forest sur (résidu, heure, température)
iso = IsolationForest(contamination=0.01, random_state=42)
iso.fit(np.c_[calib_res, calib["hour"], calib["temp"]])
test["anom_iso"] = iso.predict(np.c_[test["res"], test["hour"], test["temp"]]) == -1

# Anomalie confirmée = les deux méthodes sont d'accord
test["anomalie"] = test["anom_res"] & test["anom_iso"]

print("Seuil résidu :", round(seuil), "MW")
print("Anomalies résidus :", test["anom_res"].sum())
print("Anomalies Isolation Forest :", test["anom_iso"].sum())
print("Anomalies confirmées :", test["anomalie"].sum(), "sur", len(test), "heures")
print(test[test["anomalie"]][[TARGET, "pred", "res"]].sort_values("res").head(10))

# Graphique
plt.figure(figsize=(14, 4))
test[TARGET].resample("D").mean().plot(color="black", lw=0.8, label="Consommation")
jours = test[test["anomalie"]].resample("D").size()
jours = jours[jours > 0].index
plt.scatter(jours, test[TARGET].resample("D").mean().loc[jours], color="red", s=30, label="Anomalies")
plt.legend(); plt.title("Anomalies détectées"); plt.tight_layout()
plt.savefig("docs/anomalies.png", dpi=200)
plt.show()