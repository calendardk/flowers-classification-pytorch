# Flowers Recognition - Phân loại 5 loài hoa bằng PyTorch (ResNet-18)

Dự án Deep Learning phân loại ảnh **5 loài hoa** (`daisy`, `dandelion`, `rose`, `sunflower`, `tulip`) sử dụng **Transfer Learning (ResNet-18)** với PyTorch trên bộ dữ liệu [Flowers Recognition (Kaggle)](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition).

Toàn bộ pipeline được tổ chức gọn gàng trong **1 file Jupyter Notebook duy nhất** để dễ đọc, dễ chạy lại và dễ mở rộng.

## Cấu trúc thư mục

```text
.
├── flowers_classification_resnet18.ipynb  # Notebook chứa toàn bộ pipeline
├── data/                                  # Thư mục chứa ảnh gốc (bỏ qua trên Git)
│   └── flowers/                           # (hoặc 5 thư mục hoa trực tiếp trong data/)
│       ├── daisy/
│       ├── dandelion/
│       ├── rose/
│       ├── sunflower/
│       └── tulip/
├── Images/                                # Biểu đồ và lưới ảnh xuất ra từ notebook
│   ├── sample_flowers.png
│   ├── learning_curve.png
│   ├── confusion_matrix.png
│   └── test_predictions.png
├── models/                                # Trọng số tốt nhất (bỏ qua *.pt trên Git)
│   └── best_flowers_resnet18.pt
├── requirements.txt
├── .gitignore
└── README.md
```

## Quy trình thực hiện (Pipeline)

1. **Kiểm tra dữ liệu & EDA**: Tự động nhận diện thư mục chứa 5 lớp hoa trong `data/`, đếm số lượng ảnh mỗi lớp và lưu lưới ảnh mẫu vào `Images/sample_flowers.png`.
2. **Chia tập dữ liệu & DataLoader**:
   - Chia **Train / Validation / Test** theo tỷ lệ **70% / 15% / 15%** có `stratify` theo nhãn.
   - Tách riêng `Dataset` và `transform` cho Train (`Resize(224, 224)`, `RandomHorizontalFlip`, `RandomRotation(15)`, `ToTensor`, `Normalize` ImageNet) và Val/Test (`Resize(224, 224)`, `ToTensor`, `Normalize`).
   - Sử dụng `DataLoader` với `num_workers=0` để chạy ổn định trên Windows.
3. **Transfer Learning**: Dùng `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)`, đóng băng các tầng trích xuất đặc trưng sớm (`conv1`–`layer3`), fine-tune `layer4` cùng lớp `fc` mới theo đúng 5 lớp và tự động sử dụng GPU (`cuda`) nếu có hoặc `cpu`.
4. **Huấn luyện & Early Stopping**: Dùng `CrossEntropyLoss`, `Adam (lr=3e-4)`, theo dõi Validation Loss/Accuracy để dừng sớm (`patience=3`) và lưu mô hình tốt nhất vào `models/best_flowers_resnet18.pt`.
5. **Đánh giá trên tập Test**: Xuất Classification Report và lưu các biểu đồ `learning_curve.png`, `confusion_matrix.png`, `test_predictions.png` vào `Images/`.
6. **Dự đoán ảnh bất kỳ**: Hàm `predict_image(image_path)` in ra loài hoa dự đoán, xác suất (%) và hiển thị ảnh kết quả.

## Kết quả thực nghiệm

- **Tổng số ảnh hợp lệ**: **4.317 ảnh** (`daisy`: 764, `dandelion`: 1.052, `rose`: 784, `sunflower`: 733, `tulip`: 984)
- **Chia tập (Stratified 70/15/15)**: Train `3.021` | Validation `648` | Test `648`
- **Kết quả trên tập Test**: **Test Accuracy = `91.36%`**, **Test Loss = `0.2422`**, **Macro F1 = `0.9123`**

| Loài hoa | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| `daisy` | 0.9340 | 0.8609 | 0.8959 | 115 |
| `dandelion` | 0.9017 | 0.9873 | 0.9426 | 158 |
| `rose` | 0.8926 | 0.9231 | 0.9076 | 117 |
| `sunflower` | 0.9273 | 0.9273 | 0.9273 | 110 |
| `tulip` | 0.9203 | 0.8581 | 0.8881 | 148 |
| **Weighted Avg** | **0.9144** | **0.9136** | **0.9129** | **648** |

### Biểu đồ trực quan

![Learning Curve](Images/learning_curve.png)

![Confusion Matrix](Images/confusion_matrix.png)

![Test Predictions](Images/test_predictions.png)

## Cài đặt & Chạy dự án

### 1. Tạo môi trường ảo và cài thư viện

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Lưu ý nếu dùng GPU NVIDIA (CUDA):** Cài đặt bản `torch` và `torchvision` hỗ trợ CUDA theo hướng dẫn tại [pytorch.org](https://pytorch.org/get-started/locally/) trước khi chạy `pip install -r requirements.txt`.

### 2. Chuẩn bị dữ liệu

1. Tải bộ dữ liệu **Flowers Recognition** từ Kaggle: <https://www.kaggle.com/datasets/alxmamaev/flowers-recognition>
2. Giải nén vào thư mục `data/` trong dự án (notebook tự động nhận diện dù ảnh nằm ở `data/flowers/<5_classes>` hay trực tiếp ở `data/<5_classes>`).

### 3. Chạy Notebook

Mở file `flowers_classification_resnet18.ipynb` bằng VS Code hoặc Jupyter Notebook và chọn **Run All**:

```powershell
jupyter notebook flowers_classification_resnet18.ipynb
```

### 4. Dự đoán với một ảnh bất kỳ

Sau khi huấn luyện xong (hoặc đã có file `models/best_flowers_resnet18.pt`), gọi hàm ở bước cuối notebook:

```python
predict_image("path/to/your_flower.jpg")
```
