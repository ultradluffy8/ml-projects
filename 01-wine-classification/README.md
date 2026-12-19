# Wine Classification

Predict which of 3 grape cultivars a wine comes from, using 13 chemical measurements (scikit-learn's built-in wine dataset, 178 samples).

## What it covers
- Basic EDA (shape, missing values, class balance)
- Train/test split with stratification
- Why feature scaling matters for KNN
- Comparing models with 5-fold cross-validation
- Confusion matrix and feature importance

## Results
| Model | CV accuracy (mean) |
|---|---|
| KNN (no scaling) | 0.711 |
| KNN (scaled) | 0.965 |
| Logistic Regression (scaled) | **0.993** |
| Random Forest | 0.986 |

Best model by CV (logistic regression) scored **97.2% accuracy** on the held-out test set (36 samples). Top features by random forest importance: colour intensity, flavanoids, proline.

The main takeaway: scaling lifted KNN from 71% to 96.5%. The test set is only 36 rows, so one wrong prediction moves accuracy by about 3 points, and the exact test number should not be over-read.

## Run it
```bash
pip install -r requirements.txt
python main.py
```
Plots are saved to `images/`, and `results.txt` has the full console output.

## My notes (fill this in yourself)
Write these in your own words after you run and tinker with the code. This is the part people ask about in interviews.
- What surprised me:
- What I changed or tried that was not in the original code (different model, parameters, features):
- What I would do next:

