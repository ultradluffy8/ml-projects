# Handwritten Digits: Classification, PCA and Clustering

Uses scikit-learn's digits dataset (1,797 images of 8x8 pixels) to try three ideas on the same data.

## What it covers
1. **Classification**: logistic regression, KNN and SVM
2. **PCA**: how many of the 64 pixel features are really needed?
3. **Clustering**: can KMeans group the digits without seeing the labels?

## Results
| Model | Test accuracy |
|---|---|
| Logistic Regression | 0.978 |
| KNN (k=3) | **0.984** |
| SVM (RBF) | 0.980 |

- PCA: **31 of 64 components** keep 90% of the variance, and an SVM on those 31 components still scores 0.978, so little is lost by halving the features.
- KMeans with k=10 gets an adjusted Rand index of **0.534** against the true digits: it finds real structure but is far from perfect.

The three classifiers are within 1 point of each other on a 450-image test set, which is within noise, so the ranking should not be over-interpreted.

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

