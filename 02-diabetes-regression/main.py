# Diabetes progression - regression
# Goal: predict a disease progression score one year after baseline from 10 patient measurements.
# Plan: start with a dumb baseline, then linear regression, ridge, lasso and a random forest.

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

data = load_diabetes(as_frame=True)
X = data.data
y = data.target

print("Shape:", X.shape)
print("Missing values:", X.isnull().sum().sum())
print("Target mean/std:", round(y.mean(), 1), round(y.std(), 1))
print("\nCorrelation of each feature with the target:")
print(X.corrwith(y).sort_values().round(3))
# note: sklearn already standardised these features, so no scaling needed here

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Baseline (predict mean)": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Ridge (CV alpha)": RidgeCV(alphas=np.logspace(-3, 2, 30)),
    "Lasso (CV alpha)": LassoCV(cv=5, random_state=42, max_iter=10000),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42),
}

rows = []
preds = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    p = model.predict(X_test)
    preds[name] = p
    rmse = np.sqrt(mean_squared_error(y_test, p))
    rows.append({"model": name, "RMSE": round(rmse, 2), "R2": round(r2_score(y_test, p), 3)})

results = pd.DataFrame(rows)
print("\nTest set results:")
print(results.to_string(index=False))

# coefficients: do ridge and lasso shrink things differently?
coefs = pd.DataFrame({
    "linear": models["Linear Regression"].coef_,
    "ridge": models["Ridge (CV alpha)"].coef_,
    "lasso": models["Lasso (CV alpha)"].coef_,
}, index=X.columns)
print("\nCoefficients:")
print(coefs.round(1))
print("Features dropped by lasso:", list(coefs.index[coefs["lasso"] == 0]))
coefs.plot(kind="bar", figsize=(9, 4), title="Coefficients by model")
plt.tight_layout()
plt.savefig("images/coefficients.png", dpi=120)
plt.close()

# predicted vs actual for the best model (by RMSE)
best = results.sort_values("RMSE").iloc[0]["model"]
plt.figure(figsize=(5, 5))
plt.scatter(y_test, preds[best], alpha=0.7)
lims = [y.min(), y.max()]
plt.plot(lims, lims, "r--")
plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.title(f"Predicted vs actual - {best}")
plt.tight_layout()
plt.savefig("images/predicted_vs_actual.png", dpi=120)
plt.close()
print("\nBest model by RMSE:", best)
