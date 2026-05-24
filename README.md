# Handwritten Digit Recognition with CNN (MNIST)

Triển khai mô hình Convolutional Neural Network (CNN) cho bài toán nhận diện chữ số viết tay trên bộ dữ liệu MNIST. Code đi kèm báo cáo `handwriting-number-recognization.md`.

## Cấu trúc dự án

```
.
├── src/
│   ├── data_loader.py      # Load + tiền xử lý MNIST
│   ├── model.py            # Kiến trúc CNN (Sequential)
│   ├── train.py            # Vòng huấn luyện + callbacks
│   ├── evaluate.py         # Đánh giá test + classification report
│   ├── visualize.py        # Vẽ accuracy/loss, confusion matrix
│   └── baselines.py        # KNN (k=3) + SVM RBF baselines
├── notebooks/
│   └── mnist_cnn_demo.ipynb
├── tests/                  # pytest unit tests
├── figures/                # Output PNG cho báo cáo
├── models/                 # Saved .keras model
├── reports/                # classification_report.txt, metrics.json
├── main.py                 # Entry point: train + evaluate + visualize
└── requirements.txt
```

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy pipeline đầy đủ

```bash
python main.py
```

Pipeline sẽ:
1. Tải MNIST (60.000 train + 10.000 test)
2. Build CNN (421.642 tham số) theo kiến trúc Chương 5
3. Huấn luyện 10 epochs với Adam optimizer + EarlyStopping
4. Đánh giá trên test set, xuất `reports/classification_report.txt`
5. Vẽ training history, confusion matrix, sample predictions vào `figures/`
6. Lưu mô hình tại `models/cnn_mnist.keras`

## Chạy baselines so sánh (Chương 2)

```bash
python -m src.baselines
```

Huấn luyện và đánh giá KNN (k=3) + SVM RBF trên MNIST, lưu kết quả vào `reports/baselines.json`.

## Chạy tests

```bash
pytest -v
pytest --cov=src --cov-report=term-missing
```

## Notebook (giống Colab)

```bash
jupyter notebook notebooks/mnist_cnn_demo.ipynb
```

## Reproducibility

Random seed = 42 cho NumPy + TensorFlow. Kết quả mong đợi: **≥ 98%** accuracy trên test set (báo cáo đạt 99.12%).
