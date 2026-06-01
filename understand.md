# Giải thích thuật ngữ và công thức trong báo cáo CNN-MNIST

> Tài liệu giải thích dễ hiểu các khái niệm trong `report.md`, sắp xếp từ cơ bản đến nâng cao.

## Nhóm 1: Bài toán cơ bản

### Phân loại đa lớp có giám sát (Supervised Multi-class Classification)

Hãy tưởng tượng bạn dạy một đứa trẻ phân biệt 10 loại trái cây. Bạn đưa cho nó xem từng quả kèm tên gọi (có giám sát = có đáp án). Sau khi xem đủ nhiều, nó tự phân biệt được quả mới. "Đa lớp" vì có 10 loại (0–9), không phải chỉ 2 (đúng/sai).

### Không gian đầu vào X, không gian đầu ra Y

- **X** = tập hợp tất cả ảnh có thể đưa vào. Mỗi ảnh 28×28 pixel = 784 con số xếp thành hàng.
- **Y** = {0, 1, 2, ..., 9} — chỉ có 10 đáp án khả dĩ.

### Hàm f(x) = argmax P(Y=k | X=x)

Đọc là: "với ảnh x, chọn chữ số k nào có xác suất cao nhất". Giống như bạn nhìn một chữ viết tay rồi nói "tôi nghĩ đây là số 3 vì nó giống số 3 nhất".

---

## Nhóm 2: Các thuật toán cổ điển

### KNN (K-Nearest Neighbors)

Tưởng tượng bạn vào lớp mới, không biết ai. Bạn nhìn quanh, thấy 3 người gần bạn nhất đều mặc áo xanh → bạn đoán "chắc đây là nhóm áo xanh". KNN làm y vậy: đo khoảng cách từ ảnh mới đến tất cả ảnh đã biết, lấy k ảnh gần nhất, xem đa số thuộc lớp nào → gán lớp đó.

### SVM (Support Vector Machine)

Tưởng tượng bạn có bi đỏ và bi xanh trên bàn. Bạn đặt một thước kẻ sao cho hai bên thước tách riêng đỏ và xanh, đồng thời khoảng cách từ thước đến viên bi gần nhất mỗi bên là lớn nhất có thể. Thước đó = "biên phân cách rộng nhất" (maximum margin).

"RBF kernel" là mẹo biến bài toán không tách được bằng đường thẳng thành tách được — như nâng bi lên không gian 3D rồi cắt bằng mặt phẳng.

### HOG (Histogram of Oriented Gradients)

Thay vì nhìn từng pixel, HOG nhìn "hướng của các cạnh" trong ảnh. Giống như bạn mô tả chữ số bằng cách nói "có nét nghiêng 45° ở góc trên, nét ngang ở giữa" — mô tả hình dạng thay vì màu sắc.

---

## Nhóm 3: CNN — Trái tim của báo cáo

### Tích chập 2D (Convolution)

```
Công thức: S(i,j) = Σ_m Σ_n I(i+m, j+n) · K(m,n)
```

Hãy tưởng tượng bạn có một kính lúp nhỏ 3×3 (gọi là kernel). Bạn đặt kính lúp lên một góc ảnh, nhân từng pixel dưới kính với số tương ứng trên kính, cộng tất cả lại → được 1 số. Rồi bạn trượt kính sang phải 1 pixel, làm lại. Cứ thế cho đến hết ảnh.

```
Ảnh gốc (vùng 3×3):     Kernel (bộ lọc):      Kết quả:
┌───┬───┬───┐            ┌────┬───┬───┐
│ 1 │ 2 │ 3 │            │ -1 │ 0 │ 1 │
├───┼───┼───┤     ×      ├────┼───┼───┤    =  1×(-1) + 2×0 + 3×1
│ 4 │ 5 │ 6 │            │ -2 │ 0 │ 2 │       + 4×(-2) + 5×0 + 6×2
├───┼───┼───┤            ├────┼───┼───┤       + 7×(-1) + 8×0 + 9×1
│ 7 │ 8 │ 9 │            │ -1 │ 0 │ 1 │       = 8
└───┴───┴───┘            └────┴───┴───┘
```

Kernel Sobel trong báo cáo chính là một "kính lúp" chuyên phát hiện cạnh dọc — nơi nào ảnh thay đổi đột ngột từ tối sang sáng theo chiều ngang, nó cho số lớn.

### ReLU: max(0, x)

Cực kỳ đơn giản: nếu số dương → giữ nguyên, nếu âm → đổi thành 0.

Tại sao cần? Vì nếu chỉ nhân và cộng (tuyến tính), xếp bao nhiêu lớp cũng chỉ tương đương 1 lớp. ReLU tạo "phi tuyến" — cho phép mạng học được đường cong phức tạp.

```
Input:  -3  -1   0   2   5
ReLU:    0   0   0   2   5
         ▁▁▁▁▁▁▁▁▁▁╱╱╱╱╱
```

### Max Pooling

Chia feature map thành các ô nhỏ (thường 2×2), lấy giá trị lớn nhất trong mỗi ô.

Mục đích:
1. Giảm kích thước (tính toán nhanh hơn)
2. Tạo bất biến cục bộ — dù cạnh dịch 1 pixel, max vẫn bắt được nó

```
┌───┬───┬───┬───┐         ┌───┬───┐
│ 1 │ 3 │ 2 │ 1 │         │ 4 │ 6 │  ← lấy max mỗi ô 2×2
├───┼───┼───┼───┤   →     ├───┼───┤
│ 4 │ 2 │ 6 │ 1 │         │ 8 │ 3 │
├───┼───┼───┼───┤         └───┴───┘
│ 1 │ 8 │ 1 │ 3 │
├───┼───┼───┼───┤
│ 2 │ 1 │ 0 │ 2 │
└───┴───┴───┴───┘
```

### Dropout (p=0.5)

Khi train, ngẫu nhiên "tắt" 50% neuron mỗi lần. Giống như ôn thi nhóm mà mỗi buổi vài người vắng — buộc mọi người đều phải hiểu bài, không ai được "ỷ lại" vào người khác. Kết quả: mạng không phụ thuộc quá mức vào một vài neuron → giảm overfitting.

### Weight Sharing (chia sẻ trọng số)

Cùng một kernel 3×3 được dùng ở mọi vị trí trên ảnh. Giống như bạn chỉ cần 1 cái kính lúp để kiểm tra toàn bộ bức tranh, thay vì cần 1 kính riêng cho mỗi vùng. Lợi ích: giảm số tham số cực kỳ nhiều.

---

## Nhóm 4: Softmax và Cross-Entropy

### Softmax

```
σ(z)_k = e^(z_k) / Σ_j e^(z_j)
```

Lớp cuối cùng của mạng cho ra 10 số bất kỳ (có thể âm, có thể rất lớn). Softmax biến chúng thành xác suất hợp lệ: tất cả dương, tổng = 1.

```
Đầu ra thô:    [2.0,  1.0,  0.1,  ...,  -1.0]
                  ↓ Softmax
Xác suất:      [0.65, 0.24, 0.03, ...,  0.01]  ← tổng = 1.0
                  ↑
          "Tôi 65% tin đây là số 0"
```

### Cross-Entropy Loss

```
L = -log(ŷ_đúng)
```

Chỉ quan tâm xác suất mà mô hình gán cho đáp án đúng:
- Nếu mô hình gán 0.99 cho đáp án đúng → L = -log(0.99) = 0.01 (phạt nhẹ)
- Nếu mô hình gán 0.01 cho đáp án đúng → L = -log(0.01) = 4.6 (phạt nặng)

Giống như thầy giáo: trả lời đúng tự tin → khen; trả lời sai mà tự tin → phạt rất nặng.

---

## Nhóm 5: Thuật toán tối ưu Adam

```
m_t = β₁·m_{t-1} + (1-β₁)·g_t        ← "nhớ hướng đi trung bình"
v_t = β₂·v_{t-1} + (1-β₂)·g_t²       ← "nhớ độ gập ghềnh"
θ_t = θ_{t-1} - α · m̂_t / (√v̂_t + ε)  ← "bước đi thông minh"
```

Tưởng tượng bạn đi xuống núi trong sương mù (gradient descent). Adam giúp bạn:

- **m (momentum)**: nhớ hướng đi gần đây → không bị lắc qua lắc lại
- **v (velocity/variance)**: nhớ địa hình gập ghềnh hay phẳng → bước dài trên đường phẳng, bước ngắn trên đường gồ ghề
- **α = 0.001**: kích thước bước cơ bản (learning rate)
- **ε = 10⁻⁸**: số cực nhỏ để tránh chia cho 0

---

## Nhóm 6: Các metric đánh giá

### Precision vs Recall

Ví dụ cho lớp "số 7":

- **Precision**: "Trong tất cả ảnh mà mô hình nói là 7, bao nhiêu thực sự là 7?" → Đo mức độ "đáng tin" khi mô hình nói "đây là 7"
- **Recall**: "Trong tất cả ảnh thực sự là 7, mô hình bắt được bao nhiêu?" → Đo mức độ "không bỏ sót"

Ví dụ thực tế — hệ thống phát hiện bệnh ung thư:
- Precision cao = ít báo động giả (không làm bệnh nhân hoảng sợ vô ích)
- Recall cao = không bỏ sót ca bệnh (quan trọng hơn trong y tế)

### F1-Score = 2PR/(P+R)

Trung bình hài hòa — cân bằng giữa Precision và Recall. Khi hai chỉ số lệch nhau nhiều, F1 sẽ thấp, buộc mô hình phải cải thiện cả hai.

### Confusion Matrix

Ma trận 10×10 cho biết mô hình nhầm lẫn giữa cặp lớp nào. Ví dụ: ô hàng 4, cột 9 = số lần mô hình nhầm số 4 thành số 9.

---

## Nhóm 7: Các thuật ngữ nâng cao

### Distribution Shift

Mô hình học từ ảnh sạch, chuẩn (MNIST) nhưng phải dùng trên ảnh chụp điện thoại mờ, nghiêng, ánh sáng kém. Giống như học lái xe trên sân tập rồi ra đường thật — "phân phối" dữ liệu thay đổi.

### Adversarial Attack

Thêm nhiễu cực nhỏ (mắt người không thấy) vào ảnh, khiến mô hình sai hoàn toàn. Giống như ai đó dán một miếng sticker nhỏ lên biển STOP khiến xe tự lái đọc thành biển giới hạn tốc độ.

### Overfitting

Mô hình "học thuộc lòng" dữ liệu train thay vì hiểu quy luật. Giống học sinh thuộc đáp án 100 bài mẫu nhưng không giải được bài mới.

### Skip Connection (ResNet)

Cho phép tín hiệu "nhảy cóc" qua vài lớp. Giống như có cầu thang bộ lẫn thang máy — nếu đi cầu thang quá mệt (gradient biến mất), vẫn có thang máy đưa thông tin lên tầng cao.

```
Input ──→ [Conv] ──→ [Conv] ──→ (+) ──→ Output
  │                              ↑
  └──────── skip connection ─────┘
```

### Vision Transformer (ViT)

Thay vì nhìn từng vùng nhỏ (CNN), chia ảnh thành các mảnh (patch) rồi hỏi "mảnh nào liên quan đến mảnh nào?" (self-attention). Giống như đọc văn bản — bạn liên hệ từ ở đầu câu với từ ở cuối câu, không chỉ nhìn từ kế bên.

### Translation Equivariance vs Invariance

- **Equivariance**: dịch ảnh sang phải → feature map cũng dịch sang phải (giữ nguyên thông tin vị trí)
- **Invariance**: dịch ảnh sang phải → kết quả phân loại không đổi (không quan tâm vị trí)

CNN tạo equivariance qua tích chập, rồi biến thành invariance qua pooling.

### Batch Normalization

Chuẩn hóa đầu ra mỗi lớp về trung bình 0, phương sai 1 trước khi đưa vào lớp tiếp theo. Giống như hiệu chỉnh lại thước đo sau mỗi bước — giữ tín hiệu ổn định, không bị "phình" hay "teo" khi đi qua nhiều lớp.

### Transfer Learning

Lấy mô hình đã học trên bộ dữ liệu lớn (ImageNet — triệu ảnh) rồi tinh chỉnh cho bài toán nhỏ hơn. Giống như một đầu bếp Pháp chuyển sang nấu Việt — kỹ năng cơ bản (cắt, xào, nêm) đã có, chỉ cần học thêm gia vị mới.

### Quantization

Chuyển trọng số từ số thực 32-bit sang số nguyên 8-bit. Mô hình nhẹ hơn 4 lần, chạy nhanh hơn trên điện thoại/thiết bị nhúng, đổi lại mất một chút độ chính xác.


