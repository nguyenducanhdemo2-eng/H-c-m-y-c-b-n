# Assignment 2 - Titanic

Bài toán: dự đoán khả năng sống sót của hành khách Titanic. Tiếp tục dữ liệu đã tiền xử lý trong Assignment 1.

## Chạy bài

```bash
pip install -r assignment2/requirements.txt
python assignment2/asm2.py
```

Chương trình sử dụng `assignment1/data/titanic_processed.csv` từ repository. Nếu chạy riêng Assignment 2, có thể đặt file CSV trong `assignment2/data/titanic_processed.csv`.

## Nội dung
- Chia dữ liệu 80% Train, 20% Test (stratify).
- Logistic Regression làm mô hình cơ sở.
- Thử KNN, Decision Tree và Random Forest.
- Pipeline, GridSearchCV, Cross-Validation 5-fold.
- Chọn mô hình theo điểm Cross-Validation, kiểm tra trên tập Test.
- Lưu mô hình `model.pkl` bằng joblib và xuất bảng, biểu đồ.

## Kết quả
- Mô hình chọn: Random Forest.
- CV Accuracy: 82,45%.
- Test Accuracy: 80,45%.
- Các tệp kết quả: `ket_qua/so_sanh_mo_hinh.csv`, `ket_qua/thong_tin.json`, `ket_qua/*.png`.

Nguồn dữ liệu: https://github.com/datasciencedojo/datasets/blob/master/titanic.csv

Báo cáo: [bao_cao.md](bao_cao.md)
