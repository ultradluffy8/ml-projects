# Makes a small fake telecom customer dataset (the real Telco data is on Kaggle, but I wanted
# something that runs without downloads). Churn depends on tenure, contract type, etc. plus noise.
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 5000

tenure = rng.integers(1, 72, n)
contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
internet = rng.choice(["DSL", "Fiber", "No internet"], n, p=[0.35, 0.45, 0.20])
payment = rng.choice(["Auto-pay", "Manual"], n, p=[0.6, 0.4])
support_calls = rng.poisson(1.5, n)
base_price = pd.Series(internet).map({"DSL": 45, "Fiber": 80, "No internet": 20}).values
monthly_charges = np.clip(base_price + rng.normal(0, 8, n), 15, None).round(2)

logit = (-1.0 - 0.04 * tenure
         + np.where(contract == "Month-to-month", 1.2, np.where(contract == "One year", 0.0, -1.0))
         + np.where(internet == "Fiber", 0.6, 0.0)
         + np.where(payment == "Manual", 0.4, 0.0)
         + 0.3 * support_calls
         + 0.01 * (monthly_charges - 60))
churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({
    "customer_id": range(1, n + 1), "tenure_months": tenure, "contract": contract,
    "internet_service": internet, "payment_method": payment, "support_calls": support_calls,
    "monthly_charges": monthly_charges, "churn": churn})
df.to_csv("data/customers.csv", index=False)
print("saved data/customers.csv", df.shape, "churn rate:", round(churn.mean(), 3))
