# Breast Cancer Detection

Classify tumours as malignant or benign from 30 measurements of cell nuclei (Wisconsin dataset, 569 samples, built into scikit-learn).

## What it covers
- Pipelines (scaler + model) so test data never leaks into the scaler
- Hyperparameter tuning with GridSearchCV
- Choosing metrics for the problem: recall on the malignant class matters most, since a missed cancer is worse than a false alarm
- ROC curves, confusion matrix, and a decision-threshold experiment

## Results (test set, 114 samples)
| Model | ROC AUC | Malignant recall | Accuracy |
|---|---|---|---|
| Logistic Regression (C=1) | 0.995 | **0.976** | **0.982** |
| Random Forest (tuned) | 0.994 | 0.929 | 0.947 |

Logistic regression was chosen: it missed 1 of 42 malignant tumours and raised 1 false alarm. In the threshold experiment, raising the cut-off on P(benign) from 0.5 to 0.8 did not improve malignant recall (it stayed at 0.976, the same one missed case) but increased false alarms from 1 to 6, so the default threshold was already the best choice here.

Caveat: this is a clean, small, well-studied dataset, so near-perfect scores are expected and say little about real clinical performance.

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

