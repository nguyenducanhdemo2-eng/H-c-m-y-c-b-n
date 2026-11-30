from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

thu_muc = Path(__file__).resolve().parent
file_du_lieu = thu_muc.parent / "assignment1" / "data" / "titanic_processed.csv"
if not file_du_lieu.exists():
    file_du_lieu = thu_muc / "data" / "titanic_processed.csv"
thu_muc_ket_qua = thu_muc / "ket_qua"
thu_muc_ket_qua.mkdir(exist_ok=True)

# 1. Đọc dữ liệu và chia tập train/test
print("ASSIGNMENT 2 - TITANIC")
du_lieu = pd.read_csv(file_du_lieu)
print("Kích thước dữ liệu:", du_lieu.shape)
print("Số giá trị thiếu:", du_lieu.isna().sum().sum())
X = du_lieu.drop(columns=["Survived"])
y = du_lieu["Survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 2. Mô hình cơ sở Logistic Regression
co_so = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])
diem_cv_co_so = cross_val_score(co_so, X_train, y_train, cv=cv, scoring="accuracy").mean()
co_so.fit(X_train, y_train)
du_doan_co_so = co_so.predict(X_test)
ket_qua = [{
    "Mo_hinh": "Logistic Regression",
    "CV_Accuracy": diem_cv_co_so,
    "Test_Accuracy": accuracy_score(y_test, du_doan_co_so),
    "Precision": precision_score(y_test, du_doan_co_so, zero_division=0),
    "Recall": recall_score(y_test, du_doan_co_so, zero_division=0)
}]
print("\nLogistic Regression - Accuracy:", ket_qua[0]["Test_Accuracy"])

# 3. Thử nghiệm các mô hình nâng cao bằng Pipeline và GridSearchCV
thu_nghiem = {
    "KNN": (Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier())
    ]), {
        "model__n_neighbors": [3, 5, 7, 9],
        "model__weights": ["uniform", "distance"]
    }),
    "Decision Tree": (Pipeline([
        ("model", DecisionTreeClassifier(random_state=42))
    ]), {
        "model__max_depth": [3, 5, 7, None],
        "model__min_samples_leaf": [1, 3, 5]
    }),
    "Random Forest": (Pipeline([
        ("model", RandomForestClassifier(random_state=42))
    ]), {
        "model__n_estimators": [50, 100],
        "model__max_depth": [4, 7, None],
        "model__min_samples_leaf": [1, 3]
    })
}

lua_chon = {"Logistic Regression": (diem_cv_co_so, co_so, {})}
for ten, (pipeline, tham_so) in thu_nghiem.items():
    tim_kiem = GridSearchCV(pipeline, tham_so, cv=cv, scoring="accuracy", n_jobs=1)
    tim_kiem.fit(X_train, y_train)
    mo_hinh = tim_kiem.best_estimator_
    du_doan = mo_hinh.predict(X_test)
    ket_qua.append({
        "Mo_hinh": ten,
        "CV_Accuracy": tim_kiem.best_score_,
        "Test_Accuracy": accuracy_score(y_test, du_doan),
        "Precision": precision_score(y_test, du_doan, zero_division=0),
        "Recall": recall_score(y_test, du_doan, zero_division=0)
    })
    lua_chon[ten] = (tim_kiem.best_score_, mo_hinh, tim_kiem.best_params_)
    print("\n", ten)
    print("Tham số tốt nhất:", tim_kiem.best_params_)
    print("CV Accuracy:", tim_kiem.best_score_)
    print("Test Accuracy:", accuracy_score(y_test, du_doan))

# 4. So sánh và lưu mô hình tốt nhất theo điểm Cross-Validation
bang = pd.DataFrame(ket_qua)
bang.to_csv(thu_muc_ket_qua / "so_sanh_mo_hinh.csv", index=False)
ten_tot_nhat = max(lua_chon, key=lambda ten: lua_chon[ten][0])
diem_tot_nhat, mo_hinh_tot_nhat, tham_so_tot_nhat = lua_chon[ten_tot_nhat]
joblib.dump(mo_hinh_tot_nhat, thu_muc / "model.pkl", compress=3)
du_doan_tot_nhat = mo_hinh_tot_nhat.predict(X_test)

print("\nMô hình tốt nhất theo Cross-Validation:", ten_tot_nhat)
print("Accuracy trên Test:", accuracy_score(y_test, du_doan_tot_nhat))
print(classification_report(y_test, du_doan_tot_nhat, target_names=["Không sống sót", "Sống sót"]))

# 5. Vẽ biểu đồ và lưu kết quả
plt.figure(figsize=(9, 5))
plt.bar(bang["Mo_hinh"], bang["Test_Accuracy"])
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("So sánh mô hình trên tập Test")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(thu_muc_ket_qua / "so_sanh_mo_hinh.png", dpi=150)
plt.close()

cm = confusion_matrix(y_test, du_doan_tot_nhat)
ConfusionMatrixDisplay(cm, display_labels=["Không sống", "Sống"]).plot(cmap="Blues")
plt.title("Confusion Matrix - " + ten_tot_nhat)
plt.tight_layout()
plt.savefig(thu_muc_ket_qua / "confusion_matrix.png", dpi=150)
plt.close()

thong_tin = {
    "du_lieu": str(file_du_lieu.name),
    "so_dong": len(du_lieu),
    "tap_train": len(X_train),
    "tap_test": len(X_test),
    "mo_hinh_tot_nhat": ten_tot_nhat,
    "tham_so_tot_nhat": tham_so_tot_nhat,
    "cv_accuracy": round(float(diem_tot_nhat), 4),
    "test_accuracy": round(float(accuracy_score(y_test, du_doan_tot_nhat)), 4),
    "test_precision": round(float(precision_score(y_test, du_doan_tot_nhat)), 4),
    "test_recall": round(float(recall_score(y_test, du_doan_tot_nhat)), 4)
}
with open(thu_muc_ket_qua / "thong_tin.json", "w", encoding="utf-8") as f:
    json.dump(thong_tin, f, ensure_ascii=False, indent=2)

print("Đã lưu model.pkl và kết quả trong thư mục ket_qua")
