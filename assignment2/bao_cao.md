# BÁO CÁO ASSIGNMENT 2 - HỌC MÁY CƠ BẢN

## 1. Đề tài

Dự đoán khả năng sống sót của hành khách Titanic, đây là bài toán phân loại nhị phân. Dùng dữ liệu đã xử lý trong Assignment 1 từ nguồn Data Science Dojo.

## 2. Dữ liệu

Dữ liệu sau xử lý có **891 dòng, 11 cột**, không còn giá trị thiếu. Cột `Survived` là nhãn (0: không sống, 1: sống). Các đặc trưng: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `FamilySize`, `Embarked_C`, `Embarked_Q`, `Embarked_S`.

Chia Train (80% = 712 dòng) và Test (20% = 179 dòng), giữ tỷ lệ nhãn bằng `stratify`.

## 3. Phương pháp

Sử dụng Logistic Regression làm mô hình cơ sở. Thử KNN, Decision Tree và Random Forest. Dùng `Pipeline` cho các bước Scaling (với Logistic Regression/KNN) và huấn luyện. `GridSearchCV` kết hợp `StratifiedKFold` 5-fold được áp dụng trên **tập Train**. Lựa chọn mô hình theo CV Accuracy, không lựa chọn theo tập Test.

## 4. Kết quả chạy thực tế

| Mô hình | CV Accuracy | Test Accuracy | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 79,21% | 80,45% | 79,31% | 66,67% |
| KNN | 81,18% | 80,45% | 75,76% | 72,46% |
| Decision Tree | 81,89% | 76,54% | 76,47% | 56,52% |
| **Random Forest** | **82,45%** | **80,45%** | **80,36%** | 65,22% |

Mô hình được chọn là **Random Forest** do CV Accuracy cao nhất trong các cấu hình thử nghiệm. Tham số tốt nhất: `n_estimators=50`, `max_depth=None`, `min_samples_leaf=3`. Test Accuracy **80,45%**.

![So sánh các mô hình](ket_qua/so_sanh_mo_hinh.png)

![Confusion Matrix](ket_qua/confusion_matrix.png)

## 5. Nhận xét

Random Forest và Logistic Regression có Test Accuracy bằng nhau, nhưng Random Forest có kết quả CV tốt hơn trong phạm vi thử nghiệm. Decision Tree có Test Accuracy thấp hơn. Các điểm số chỉ phản ánh bộ dữ liệu và cách chia đang sử dụng, không bảo đảm hiệu quả trên dữ liệu khác.

**Hạn chế:** dữ liệu từ ASM1 đã được điền khuyết trước khi tách Train/Test. Trong ứng dụng thực tế cần đặt điền khuyết trong Pipeline để tránh rò rỉ thống kê.

## 6. File bàn giao

- `asm2.py`: mã nguồn.
- `model.pkl`: mô hình đã huấn luyện.
- `ket_qua/so_sanh_mo_hinh.csv`, `ket_qua/thong_tin.json`: kết quả và tham số.
- `ket_qua/*.png`: biểu đồ và Confusion Matrix.
- `bao_cao.md`: báo cáo.

## 7. Tài liệu tham khảo

- [Đề Assignment ITA202](https://github.com/hungnttg/PL-FA26-ITA202/blob/main/ITA202%20-%20Assignment.pdf).
- [Dữ liệu Titanic - Data Science Dojo](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv).
- [scikit-learn](https://scikit-learn.org/stable/), [pandas](https://pandas.pydata.org/).
