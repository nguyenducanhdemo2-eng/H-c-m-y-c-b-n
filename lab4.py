import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Bài 1
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("Bài 1: Đã huấn luyện Logistic Regression trên bộ dữ liệu Breast Cancer")

# Bài 2
y_pred = model.predict(X_test)
print("\nBài 2")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=data.target_names))

# Bài 3
cm = confusion_matrix(y_test, y_pred)
print("Bài 3 - Confusion Matrix:")
print(cm)
# TN: âm tính dự đoán đúng, TP: dương tính dự đoán đúng.
# FP: âm tính bị dự đoán nhầm là dương tính, FN: dương tính bị dự đoán nhầm là âm tính.
ConfusionMatrixDisplay(cm, display_labels=data.target_names).plot(cmap="Blues")
plt.title("Breast Cancer - Confusion Matrix")
plt.tight_layout()
plt.savefig("lab4_confusion_matrix.png", dpi=150)
plt.close()

# Bài 4
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.2, random_state=42, stratify=digits.target
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nBài 4")
print("Accuracy trên Digits:", accuracy_score(y_test, y_pred))
for i in range(5):
    print("Mẫu", i + 1, "- Thực tế:", y_test[i], "- Dự đoán:", y_pred[i])
