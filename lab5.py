import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Bài 1
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42, stratify=iris.target
)

knn = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier(n_neighbors=5))
])
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
print("Bài 1 - Độ chính xác KNN:", accuracy_score(y_test, y_pred_knn))

# Bài 2
X, y = make_blobs(n_samples=300, centers=3, cluster_std=0.9, random_state=42)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
nhom = kmeans.fit_predict(X)

plt.scatter(X[:, 0], X[:, 1], c=nhom, cmap="viridis", s=25)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            marker="X", c="red", s=200, label="Tâm cụm")
plt.title("Bài 2 - K-Means")
plt.legend()
plt.tight_layout()
plt.savefig("lab5_kmeans.png", dpi=150)
plt.close()
print("Bài 2 - Tâm các cụm:")
print(kmeans.cluster_centers_)

# Bài 3
cay = DecisionTreeClassifier(random_state=42)
cay.fit(X_train, y_train)
y_pred_cay = cay.predict(X_test)
print("\nBài 3")
print("Độ chính xác KNN:", accuracy_score(y_test, y_pred_knn))
print("Độ chính xác Decision Tree:", accuracy_score(y_test, y_pred_cay))
print(classification_report(y_test, y_pred_cay, target_names=iris.target_names))
# KNN dự đoán theo khoảng cách nên cần chuẩn hóa; Decision Tree dễ xem luật quyết định.
# KNN dự đoán có thể chậm với tập dữ liệu lớn, còn Decision Tree có thể bị quá khớp.

# Bài 4
def evaluate_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }
    ket_qua = {}
    for ten, mo_hinh in models.items():
        mo_hinh.fit(X_train, y_train)
        du_doan = mo_hinh.predict(X_test)
        ket_qua[ten] = accuracy_score(y_test, du_doan)
    return ket_qua

print("\nBài 4")
ket_qua = evaluate_models(X_train, X_test, y_train, y_test)
for ten, do_chinh_xac in ket_qua.items():
    print(ten + ":", do_chinh_xac)
print("Mô hình có độ chính xác cao nhất:", max(ket_qua, key=ket_qua.get))
