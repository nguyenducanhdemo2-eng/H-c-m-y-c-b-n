from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# Bài 1
X, y = make_classification(
    n_samples=500, n_features=8, n_informative=5, n_redundant=1,
    n_classes=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print("Bài 1")
print("Kích thước dữ liệu:", X.shape)
print("Số mẫu Train:", len(X_train))
print("Số mẫu Test:", len(X_test))

# Bài 2
baseline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])
baseline.fit(X_train, y_train)
y_pred_baseline = baseline.predict(X_test)
print("\nBài 2")
print("Accuracy Logistic Regression:", accuracy_score(y_test, y_pred_baseline))

# Bài 3
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(random_state=42))
])
param_grid = {
    "model__n_estimators": [50, 100, 200],
    "model__max_depth": [None, 5, 10]
}
grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring="accuracy", n_jobs=1)
grid_search.fit(X_train, y_train)
mo_hinh_tot_nhat = grid_search.best_estimator_
y_pred = mo_hinh_tot_nhat.predict(X_test)

print("\nBài 3")
print("Tham số tốt nhất:", grid_search.best_params_)
print("Cross-Validation Accuracy:", grid_search.best_score_)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

thu_muc = Path(__file__).resolve().parent
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm).plot(cmap="Blues")
plt.title("Lab 8 - Confusion Matrix")
plt.tight_layout()
plt.savefig(thu_muc / "lab8_confusion_matrix.png", dpi=150)
plt.close()

# Bài 4
joblib.dump(mo_hinh_tot_nhat, thu_muc / "lab8_model.pkl")
mo_hinh_da_luu = joblib.load(thu_muc / "lab8_model.pkl")
mau_moi = X_test[:1]
print("\nBài 4")
print("Đã lưu mô hình vào lab8_model.pkl")
print("Nhãn thực tế của mẫu:", y_test[0])
print("Dự đoán từ mô hình đã tải:", mo_hinh_da_luu.predict(mau_moi)[0])
