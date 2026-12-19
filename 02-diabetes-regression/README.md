# Diabetes Progression Regression

Predict a disease-progression score from 10 baseline measurements (age, sex, BMI, blood pressure and 6 blood serum values). Uses scikit-learn's built-in diabetes dataset (442 patients).

## What it covers
- Starting with a baseline (predict the mean) so results have something to beat
- Linear regression vs Ridge vs Lasso (alpha picked by cross-validation)
- Random forest as a non-linear comparison
- RMSE and R², coefficient comparison, predicted-vs-actual plot

## Results (test set)
| Model | RMSE | R² |
|---|---|---|
| Baseline (mean) | 73.22 | -0.012 |
| Linear Regression | 53.85 | 0.453 |
| Ridge | 53.76 | 0.455 |
| Lasso | **52.92** | **0.471** |
| Random Forest | 53.00 | 0.470 |

All real models cut the error by about 27% against the baseline, but R² stays around 0.47, so these 10 features only explain about half of the variation. Lasso set the coefficients for age, s2 and s4 to exactly zero. Linear regression had huge opposite-signed coefficients for s1 and s2, which is a sign those two blood measurements are correlated with each other (multicollinearity); Ridge and Lasso shrink this.

## Run it
```bash
pip install -r requirements.txt
python main.py
```

## My notes (fill this in yourself)
Write these in your own words after you run and tinker with the code. This is the part people ask about in interviews.
- What surprised me:
- What I changed or tried that was not in the original code (different model, parameters, features):
- What I would do next:

