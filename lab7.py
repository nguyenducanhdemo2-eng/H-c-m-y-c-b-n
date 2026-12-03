from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Bài 1
wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.2, random_state=42, stratify=wine.target
)

decision_tree = DecisionTreeClassifier(random_state=42)
random_forest = RandomForestClassifier(n_estimators=100, random_state=42)
decision_tree.fit(X_train, y_train)
random_forest.fit(X_train, y_train)

acc_tree = accuracy_score(y_test, decision_tree.predict(X_test))
acc_forest = accuracy_score(y_test, random_forest.predict(X_test))
print("Bài 1")
print("Decision Tree Accuracy:", acc_tree)
print("Random Forest Accuracy:", acc_forest)
if acc_forest > acc_tree:
    print("Random Forest có độ chính xác cao hơn")
elif acc_forest < acc_tree:
    print("Decision Tree có độ chính xác cao hơn")
else:
    print("Hai mô hình có độ chính xác bằng nhau")

# Bài 2
X = np.array([
    [20, 5, 1], [22, 6, 2], [24, np.nan, 1], [25, 7, 2],
    [27, 8, np.nan], [28, 7, 1], [29, 9, 2], [30, np.nan, 3],
    [32, 12, 2], [33, 13, 3], [35, 12, np.nan], [36, 14, 3],
    [38, 15, 4], [40, 16, 3], [42, np.nan, 4], [44, 18, 4]
], dtype=float)
y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1])

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])
pipeline.fit(X, y)
print("\nBài 2")
print("Số giá trị thiếu ban đầu:", np.isnan(X).sum())
print("Độ chính xác trên dữ liệu giả lập:", pipeline.score(X, y))
print("Dự đoán mẫu mới:", pipeline.predict([[31, np.nan, 2]])[0])

# Bài 3
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
file_local = Path(__file__).resolve().parent / "assignment1" / "data" / "titanic_raw.csv"
try:
    du_lieu = pd.read_csv(url)
except Exception:
    du_lieu = pd.read_csv(file_local)

print("\nBài 3")
print("5 dòng đầu tiên:")
print(du_lieu.head())
print("\nThông tin dữ liệu:")
du_lieu.info()
print("\nThống kê dữ liệu:")
print(du_lieu.describe())
print("\nSố giá trị thiếu của mỗi cột:")
print(du_lieu.isnull().sum())

# Bài 4
cancer = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data, cancer.target, test_size=0.2, random_state=42, stratify=cancer.target
)

pipeline = Pipeline([
    ("standardscaler", StandardScaler()),
    ("randomforestclassifier", RandomForestClassifier(random_state=42))
])

param_grid = {
    "randomforestclassifier__n_estimators": [50, 100, 200],
    "randomforestclassifier__max_depth": [None, 10, 20]
}
grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring="accuracy", n_jobs=1)
grid_search.fit(X_train, y_train)

print("\nBài 4")
print("Tham số tốt nhất:", grid_search.best_params_)
print("Độ chính xác Cross-Validation:", grid_search.best_score_)
print("Độ chính xác trên tập Test:", grid_search.score(X_test, y_test))
