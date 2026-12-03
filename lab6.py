from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, mean_squared_error

# Bài 1
rng = np.random.default_rng(42)
X = np.sort(rng.uniform(0, 1, 20)).reshape(-1, 1)
y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.2, 20)
X_ve = np.linspace(0, 1, 500).reshape(-1, 1)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, bac, ten in zip(axes, [1, 4, 15], ["Underfitting", "Good fit", "Overfitting"]):
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=bac)),
        ("linear", LinearRegression())
    ])
    model.fit(X, y)
    y_pred = model.predict(X_ve)
    ax.scatter(X[:, 0], y, label="Dữ liệu", color="blue", s=25)
    ax.plot(X_ve[:, 0], np.sin(2 * np.pi * X_ve[:, 0]), "g--", label="Hàm sin")
    ax.plot(X_ve[:, 0], y_pred, color="red", label="Dự đoán")
    ax.set_title(f"Bậc {bac}: {ten}")
    ax.set_ylim(-2.5, 2.5)
    ax.legend(fontsize=8)
    print("Bài 1 - Bậc", bac, "- MSE Train:", mean_squared_error(y, model.predict(X)))
plt.tight_layout()
plt.savefig(Path(__file__).resolve().parent / "lab6_overfitting.png", dpi=150)
plt.close()
print("Bậc 1: Underfitting, mô hình quá đơn giản nên có Bias cao.")
print("Bậc 4: Mô hình phù hợp hơn với quy luật dữ liệu.")
print("Bậc 15: Overfitting, mô hình bám sát nhiễu nên có Variance cao.")

# Bài 2
digits = load_digits()
model = DecisionTreeClassifier(random_state=42)
diem = cross_val_score(model, digits.data, digits.target, cv=5, scoring="accuracy")
print("\nBài 2")
print("Accuracy của 5 lần chạy:", diem)
print("Accuracy trung bình:", diem.mean())

# Bài 3
cancer = load_breast_cancer()
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])
tham_so = {
    "knn__n_neighbors": list(range(1, 21)),
    "knn__weights": ["uniform", "distance"]
}
grid = GridSearchCV(model, tham_so, cv=5, scoring="accuracy")
grid.fit(cancer.data, cancer.target)
print("\nBài 3")
print("Tham số tốt nhất:", grid.best_params_)
print("Accuracy cao nhất:", grid.best_score_)

# Bài 4
wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.2, random_state=42, stratify=wine.target
)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC())
])
tham_so = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__kernel": ["linear", "rbf"]
}
grid = GridSearchCV(model, tham_so, cv=5, scoring="accuracy")
grid.fit(X_train, y_train)
y_pred = grid.predict(X_test)
print("\nBài 4")
print("Tham số tốt nhất:", grid.best_params_)
print("Accuracy Cross-Validation:", grid.best_score_)
print(classification_report(y_test, y_pred, target_names=wine.target_names))
