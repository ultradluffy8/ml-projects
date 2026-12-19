# Handwritten digits: classification + PCA + KMeans clustering
# Part 1: classify digits with a few models
# Part 2: reduce 64 pixels to fewer dimensions with PCA
# Part 3: try clustering without labels and see how close KMeans gets to the real digits

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, adjusted_rand_score, ConfusionMatrixDisplay

digits = load_digits()
X, y = digits.data, digits.target
print("Shape:", X.shape, "(8x8 images flattened to 64 pixels)")

# look at some examples
fig, axes = plt.subplots(2, 8, figsize=(10, 3))
for ax, img, label in zip(axes.ravel(), digits.images, y):
    ax.imshow(img, cmap="gray_r"); ax.set_title(label); ax.axis("off")
plt.tight_layout(); plt.savefig("images/samples.png", dpi=120); plt.close()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# ---- Part 1: classification ----
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "KNN (k=3)": KNeighborsClassifier(n_neighbors=3),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
}
accs = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    accs[name] = accuracy_score(y_test, model.predict(X_test))
    print(f"{name:22s} test accuracy = {accs[name]:.3f}")
best_name = max(accs, key=accs.get)
ConfusionMatrixDisplay.from_estimator(models[best_name], X_test, y_test, cmap="Blues")
plt.title(f"Confusion matrix - {best_name}")
plt.tight_layout(); plt.savefig("images/confusion_matrix.png", dpi=120); plt.close()

# ---- Part 2: PCA ----
pca = PCA().fit(StandardScaler().fit_transform(X_train))
cum = np.cumsum(pca.explained_variance_ratio_)
n90 = int(np.argmax(cum >= 0.90)) + 1
print(f"\nComponents needed to keep 90% of variance: {n90} (out of 64)")
plt.plot(range(1, 65), cum); plt.axhline(0.9, color="r", linestyle="--")
plt.xlabel("number of components"); plt.ylabel("cumulative explained variance")
plt.title("PCA explained variance")
plt.tight_layout(); plt.savefig("images/pca_variance.png", dpi=120); plt.close()

# does the SVM still work on the reduced data?
svm_pca = make_pipeline(StandardScaler(), PCA(n_components=n90), SVC())
svm_pca.fit(X_train, y_train)
print(f"SVM on {n90} PCA components: test accuracy = {accuracy_score(y_test, svm_pca.predict(X_test)):.3f}")

# ---- Part 3: clustering (labels not used for fitting) ----
X_scaled = StandardScaler().fit_transform(X)
km = KMeans(n_clusters=10, n_init=10, random_state=42).fit(X_scaled)
print(f"\nKMeans (k=10) adjusted rand index vs real digits: {adjusted_rand_score(y, km.labels_):.3f}")

X_2d = PCA(n_components=2).fit_transform(X_scaled)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="tab10", s=8); axes[0].set_title("Real digit labels (PCA 2D)")
axes[1].scatter(X_2d[:, 0], X_2d[:, 1], c=km.labels_, cmap="tab10", s=8); axes[1].set_title("KMeans clusters (PCA 2D)")
plt.tight_layout(); plt.savefig("images/clusters.png", dpi=120); plt.close()
