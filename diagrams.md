# Sơ đồ trực quan hóa lời giải bài toán CNN-MNIST

> Các sơ đồ Mermaid minh họa toàn bộ luồng giải bài toán nhận diện chữ số viết tay.

## 1. Tổng quan luồng giải bài toán

```mermaid
flowchart TD
    A[📷 Ảnh chữ số viết tay\n28×28 pixel] --> B[Chuẩn hóa\npixel ÷ 255 → 0~1]
    B --> C[CNN Model]
    
    subgraph CNN["🧠 Mạng CNN"]
        direction TB
        C1[Conv2D 32 filters 3×3\nHọc 32 loại cạnh] --> C2[ReLU\nBỏ giá trị âm]
        C2 --> C3[Conv2D 64 filters 3×3\nHọc 64 tổ hợp cạnh]
        C3 --> C4[ReLU]
        C4 --> C5[MaxPooling 2×2\nGiảm kích thước ÷ 2]
        C5 --> C6[Dropout 25%\nChống overfitting]
        C6 --> C7[Flatten\n3136 features]
        C7 --> C8[Dense 128 neurons\nTổng hợp đặc trưng]
        C8 --> C9[Dropout 50%]
        C9 --> C10[Dense 10 + Softmax\nXác suất 10 lớp]
    end
    
    C --> CNN
    CNN --> D[Vector xác suất\n0.01, 0.02, 0.95, ...]
    D --> E[argmax → Nhãn dự đoán\nSố 2, confidence 95%]
    E --> F{Confidence > ngưỡng?}
    F -->|Có| G[✅ Ghi vào hệ thống]
    F -->|Không| H[👤 Chuyển người kiểm tra]
```

## 2. Kiến trúc CNN chi tiết — kích thước dữ liệu qua từng lớp

```mermaid
flowchart LR
    subgraph Input
        I["28×28×1\n(784 pixels)"]
    end

    subgraph Conv1["Conv Layer 1"]
        C1["26×26×32\n320 params"]
    end

    subgraph Conv2["Conv Layer 2"]
        C2["24×24×64\n18,496 params"]
    end

    subgraph Pool["MaxPool"]
        P["12×12×64"]
    end

    subgraph Flat["Flatten"]
        FL["9,216 → 3,136\n(sau dropout)"]
    end

    subgraph FC["Fully Connected"]
        D1["128 neurons\n401,536 params"]
    end

    subgraph Out["Output"]
        O["10 neurons\n1,290 params"]
    end

    I --> C1 --> C2 --> P --> FL --> D1 --> O
```

## 3. Tiến hóa các họ thuật toán

```mermaid
timeline
    title Lịch sử giải bài toán nhận diện chữ số viết tay

    section Rule-based trước 1990
        Hệ thống if-else : Accuracy dưới 90 phần trăm
                         : Con người viết luật thủ công
                         : Cực kỳ giòn không mở rộng được

    section ML cổ điển 1990s-2010s
        KNN              : 97.17% Đo khoảng cách pixel
        SVM + RBF        : 98.6% Biên phân cách rộng nhất
        SVM + HOG        : 99% Đặc trưng gradient

    section Deep Learning 2012+
        LeNet-5 1998     : 99.1% CNN đầu tiên thương mại
        AlexNet 2012     : ReLU + Dropout + GPU
        ResNet 2015      : Skip connection
        SOTA hiện tại    : Trên 99.7%
```

## 4. Quá trình huấn luyện (Training Loop)

```mermaid
flowchart TD
    A[Khởi tạo trọng số\nHe initialization] --> B[Lấy batch ảnh\ntừ 60,000 mẫu train]
    B --> C[Forward Pass\nẢnh → CNN → Dự đoán]
    C --> D[Tính Loss\nCross-Entropy = -log ŷ_đúng]
    D --> E[Backward Pass\nTính gradient ∂L/∂θ]
    E --> F[Cập nhật trọng số\nAdam optimizer]
    F --> G{Hết epoch?}
    G -->|Chưa| B
    G -->|Rồi| H[Đánh giá trên\n10,000 mẫu test]
    H --> I{Accuracy đạt\nhoặc Early Stop?}
    I -->|Chưa| B
    I -->|Rồi| J[✅ Mô hình hoàn thiện\n421,642 tham số đã học]

    style D fill:#ff6b6b,color:#fff
    style F fill:#4ecdc4,color:#fff
    style J fill:#45b7d1,color:#fff
```

## 5. CNN học phân cấp — từ pixel đến chữ số

```mermaid
flowchart LR
    subgraph L1["Lớp 1: Cạnh"]
        direction TB
        E1["━ ngang"]
        E2["┃ dọc"]
        E3["╱ chéo"]
        E4["╲ chéo ngược"]
    end

    subgraph L2["Lớp 2: Góc và Nét"]
        direction TB
        F1["┏ góc trên-trái"]
        F2["┓ góc trên-phải"]
        F3["╭ cung tròn"]
        F4["┃━ giao cắt"]
    end

    subgraph L3["Lớp FC: Hình dạng"]
        direction TB
        G1["◯ vòng tròn"]
        G2["∪ nửa vòng dưới"]
        G3["┃ nét thẳng đứng"]
    end

    subgraph L4["Output: Chữ số"]
        direction TB
        H1["0 = ◯"]
        H2["1 = ┃"]
        H3["8 = ◯+◯"]
    end

    L1 --> L2 --> L3 --> L4
```

## 6. So sánh các phương pháp

```mermaid
quadrantChart
    title So sánh phương pháp giải bài toán MNIST
    x-axis "Tốc độ predict thấp" --> "Tốc độ predict cao"
    y-axis "Accuracy thấp" --> "Accuracy cao"

    quadrant-1 "Lý tưởng"
    quadrant-2 "Chính xác nhưng chậm"
    quadrant-3 "Kém"
    quadrant-4 "Nhanh nhưng kém chính xác"

    "CNN SOTA": [0.85, 0.95]
    "SVM+HOG": [0.70, 0.80]
    "KNN": [0.15, 0.65]
    "Random Forest": [0.75, 0.65]
    "Rule-based": [0.90, 0.30]
    "LeNet-5": [0.80, 0.82]
```

## 7. Khoảng cách Loss vs Metric

```mermaid
flowchart TD
    subgraph Reality["🎯 Cái ta MUỐN tối ưu"]
        M["Accuracy\n(rời rạc, không khả vi\nkhông chạy gradient descent được)"]
    end

    subgraph Math["📐 Cái ta CÓ THỂ tối ưu"]
        L["Cross-Entropy Loss\n(liên tục, khả vi\nchạy gradient descent được)"]
    end

    subgraph Gap["⚠️ Khoảng lệch"]
        G1["Loss giảm ≠ Accuracy tăng tương ứng"]
        G2["Mô hình có thể tăng confidence\ncho mẫu đã đúng thay vì sửa mẫu sai"]
    end

    M -.->|"proxy gần đúng"| L
    L --> G1
    G1 --> G2
    G2 --> S["Giải pháp: theo dõi CẢ HAI\ntrong quá trình train"]

    style M fill:#e74c3c,color:#fff
    style L fill:#2ecc71,color:#fff
```

## 8. Các trở ngại còn tồn đọng

```mermaid
mindmap
    root((CNN trên\nMNIST))
        🟢 Đã giải quyết
            Vanishing gradient → ReLU + ResNet
            Overfitting → Dropout + Augmentation
            CPU chậm → GPU/TPU
            Mạng sâu khó train → Skip connection
        🔴 Còn tồn đọng
            Distribution shift
                Train ảnh sạch, test ảnh thực
                99% → 88-94%
            Adversarial attack
                Nhiễu nhỏ → sai hoàn toàn
                Chưa có giải pháp tổng quát
            Hộp đen
                Không giải thích được quyết định
                Khó dùng trong y tế, pháp lý
            Few-shot learning
                Cần hàng nghìn mẫu
                Con người chỉ cần vài mẫu
```


