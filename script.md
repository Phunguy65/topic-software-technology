# Kịch bản thuyết trình — Đồ án CNN/MNIST

**Tổng thời lượng dự kiến:** 22–25 phút (18 slide × ~75–90s/slide trung bình) + 5 phút Q&A.

**Phân công nói:**

| Phần | Slide | Người trình bày | Thời lượng |
|---|---|---|---|
| Mở đầu + Trụ cột I | 01 → 06 | Thành viên 01 (Nhóm trưởng) | ~6 phút |
| Trụ cột II + III | 07 → 11 | Thành viên 02 | ~5,5 phút |
| Trụ cột IV + V | 12 → 15 | Thành viên 03 | ~6,5 phút |
| Trụ cột VI + Phân công + Kết luận | 16 → 18 | Thành viên 04 | ~5 phút |

**Quy ước trong kịch bản:**
- *(in nghiêng)* — chỉ dẫn sân khấu, không đọc.
- **(đậm)** — nhấn giọng.
- `→` — chuyển slide.
- Phím tắt điều hướng: `→` / `Space` đi tiếp, `←` quay lại, `Home` về đầu, `End` đến cuối.

---

## Phần mở đầu — Thành viên 01 (Nhóm trưởng)

### Slide 01 — Bìa  *(~30 giây)*

> Kính chào Thầy/Cô và các bạn. Em là **Nguyễn Ngọc Phú**, mã số sinh viên N22DCCN159, đại diện nhóm trình bày báo cáo đồ án môn *Chuyên đề Công nghệ Phần mềm*.
>
> Đề tài của nhóm em là **“Nhận diện chữ số viết tay bằng Mạng Neural Tích chập — CNN trên bộ dữ liệu MNIST”**. Nhóm gồm bốn thành viên *(điểm tay nhanh qua ba bạn còn lại)*. Báo cáo hôm nay sẽ phân tích bài toán theo **khung sáu trụ cột** — không chỉ dừng ở việc dùng được CNN, mà hiểu vì sao kiến trúc này tồn tại.

`→` *Bấm Space sang slide 02.*

---

### Slide 02 — Tóm tắt  *(~1 phút)*

> Trước khi đi vào chi tiết, em xin tóm tắt nhanh.
>
> Bộ dữ liệu MNIST có **70.000 ảnh chữ số viết tay** — chia 60.000 cho huấn luyện, 10.000 cho kiểm tra. Mỗi ảnh là grayscale 28×28 pixel, đã được căn giữa và chuẩn hóa.
>
> Bài toán được mô hình hóa thành **phân loại đa lớp** với 10 nhãn — các chữ số 0 đến 9. Mô hình CNN của nhóm đạt **99,1% accuracy** trên tập kiểm tra, với khoảng **421.000 tham số học**. Một kết quả rất tốt — nhưng như sẽ thấy ở phần sau, **bài toán vẫn chưa thực sự giải xong**.
>
> Báo cáo phân tích vấn đề theo sáu trụ cột: *Bản chất, Phân loại, Trực giác, Toán học hóa, Lệch pha và Rào cản* — từ tình huống thực tế đến giới hạn của kiến trúc CNN hiện đại.

`→`

---

### Slide 03 — Mục lục  *(~30 giây)*

> Sáu trụ cột tương ứng với sáu góc nhìn:
>
> - **Trụ cột I** — bài toán xuất hiện ở đâu, người ta thực sự muốn gì.
> - **Trụ cột II** — lịch sử các phương pháp, từ rule-based đến Vision Transformer.
> - **Trụ cột III** — phần “linh hồn” của CNN trước khi chạm tới công thức.
> - **Trụ cột IV** — convolution, ReLU, pooling, softmax, Adam.
> - **Trụ cột V** — khoảng cách giữa Loss tối thiểu được và Metric thật sự cần.
> - **Trụ cột VI** — cái đã giải được, cái còn lại, và hướng đi tiếp.

`→`

---

### Slide 04 — Divider Phần I  *(~20 giây)*

> Bắt đầu với **Trụ cột thứ nhất — Bản chất và Bối cảnh**.
>
> Trước khi viết một dòng code, ta cần trả lời hai câu hỏi: *con người dùng nó ở đâu*, và *thực sự muốn giải quyết điều gì*.

`→`

---

### Slide 05 — 5 bối cảnh thực tế  *(~1 phút 30 giây)*

> Bài toán nhận diện chữ số viết tay xuất hiện ở **năm bối cảnh điển hình**:
>
> **Tài chính – ngân hàng** — đọc séc, biểu mẫu thuế, hóa đơn. Yêu cầu trên 99,9% vì sai một ký tự là sai một giao dịch.
>
> **Bưu chính – logistics** — USPS, FedEx, DHL, Amazon đọc mã ZIP viết tay trên hàng tỷ kiện hàng mỗi năm.
>
> **Y tế** — số hóa đơn thuốc, hồ sơ bệnh nhân vào hệ thống EHR, giảm sai sót do đọc nhầm chữ bác sĩ.
>
> **Giáo dục** — chấm thi tự động, đọc số báo danh trong các kỳ thi quy mô lớn.
>
> **Công nghiệp 4.0** — nhà máy thông minh đọc số serial, mã lô từ dây chuyền vào hệ thống ERP.
>
> Tất cả quy về một mong muốn cốt lõi: **biến nét tay — dữ liệu analog, biến thiên cao — thành dữ liệu số có cấu trúc, đáng tin cậy**.

`→`

---

### Slide 06 — Mô hình hóa toán học  *(~1 phút 30 giây)*

> Mong muốn mơ hồ ấy được chuyển thành **bài toán phân loại đa lớp có giám sát**:
>
> **Đầu vào X** — ma trận pixel 28×28, chuẩn hóa về đoạn 0 đến 1, mỗi ảnh là vector 784 chiều.
>
> **Đầu ra Y** — 10 nhãn rời rạc.
>
> **Hàm cần học** — `f(x) = arg max_k P(Y=k | X=x)`.
>
> **Tập huấn luyện** — 60.000 cặp ảnh-nhãn, kiểm tra trên 10.000 cặp độc lập.
>
> *(chuyển ánh mắt sang cột phải)*
>
> Điều thú vị nhất ở đây không phải nhãn, mà là **độ tin cậy**. Softmax cho phân phối xác suất 10 chiều — nhãn dự đoán là arg max, còn confidence chính là giá trị max đó. Trong thực tế, nếu confidence thấp, hệ thống tự động **chuyển ảnh đó cho người duyệt** — đây là cơ chế *human-in-the-loop*, giúp giữ chất lượng tổng hệ thống ở mức cao mà không tốn nhân lực cho phần dễ.
>
> Em xin mời bạn *(tên thành viên 02)* tiếp tục với Trụ cột II và III.

`→` *(chuyển micro/laser sang thành viên 02)*

---

## Phần giữa A — Thành viên 02

### Slide 07 — Divider Phần II  *(~20 giây)*

> Cảm ơn bạn. Em là *(tên thành viên 02)*, em sẽ trình bày **Trụ cột thứ hai — Phân loại và Tiến hóa**.
>
> Lịch sử bài toán này chia thành **ba họ ý tưởng lớn** — và mỗi họ phản ánh một câu trả lời khác nhau cho câu hỏi: *máy nên học từ con người ở mức nào?*

`→`

---

### Slide 08 — Ba thế hệ ý tưởng  *(~1 phút 30 giây)*

> **Thế hệ một — Rule-based**, trước những năm 1990. Con người mã hóa kinh nghiệm thành luật if-else: *“chữ 8 có hai vòng khép kín, chữ 1 không có nét ngang…”*. Hạn chế: cực kỳ giòn — một bộ luật chỉ phục vụ một phong cách viết.
>
> **Thế hệ hai — Machine Learning cổ điển**, giai đoạn 1990 đến 2010. KNN, SVM, Random Forest đạt 97 đến 99% trên MNIST. Bước nhảy: chuyển từ *viết luật* sang *đo lường thống kê*. Tuy nhiên đặc trưng — HOG, SIFT, Gabor — **vẫn do người thiết kế**.
>
> **Thế hệ ba — Deep Learning**, từ 2012 đến nay. CNN sâu vượt **99,7%**.
>
> *(nhấn mạnh)*
>
> Bước nhảy lớn nhất không phải ở con số accuracy, mà ở chỗ **nút thắt thiết kế đặc trưng thủ công bị xóa hoàn toàn** — Deep Learning tự học representation từ pixel thô.

`→`

---

### Slide 09 — Tiến hóa kiến trúc CNN  *(~1 phút 30 giây)*

> Trong họ CNN, mỗi thế hệ kiến trúc **vá đúng một điểm yếu** của thế hệ trước:
>
> **LeNet-5** năm 1998 — CNN thương mại đầu tiên, đọc séc cho Bank of America.
>
> **AlexNet** năm 2012 — thay sigmoid bão hòa bằng **ReLU**, dùng **Dropout** chống overfit, đẩy lên **GPU**. Đây là cột mốc khởi đầu kỷ nguyên Deep Learning hiện đại.
>
> **VGGNet** năm 2014 — kernel lớn không hiệu quả, dùng **3×3 xếp chồng**, sâu hơn nhưng ít tham số hơn.
>
> **GoogLeNet** cùng năm — không phải chọn một kích thước kernel nữa, **Inception module** chạy nhiều kích thước song song.
>
> **ResNet** năm 2015 — mạng càng sâu càng khó học vì vanishing gradient, giải quyết bằng **skip connection**. Ý tưởng này sau trở thành nền tảng cho Transformer.
>
> **EfficientNet** năm 2019 — *compound scaling* tối ưu đồng thời độ sâu, độ rộng, độ phân giải.
>
> **ViT** năm 2020 — kernel cục bộ thiếu thông tin toàn cục, thay bằng **self-attention** trên các patch.

`→`

---

### Slide 10 — Divider Phần III  *(~20 giây)*

> Tiếp theo, **Trụ cột thứ ba — Trực giác và Tư duy**.
>
> CNN không phải sinh ra từ chân không — nó sao chép trực tiếp **cách vỏ não con người xử lý thị giác**.

`→`

---

### Slide 11 — Bốn giả định CNN  *(~2 phút)*

> Cột bên trái cho thấy sự tương đồng giữa **vỏ não thị giác** và **kiến trúc CNN**:
>
> Võng mạc nhận pixel — input layer của CNN cũng vậy. Vùng V1 phát hiện cạnh có hướng — Conv1 với 32 filter làm đúng việc đó. V2 phát hiện góc và chỗ giao — Conv2 với 64 filter. V4 — hình trung cấp. IT — đối tượng tổng thể, tương ứng với Dense + Softmax cuối mạng.
>
> Đây không phải sự tương đồng ngẫu nhiên — **LeCun và Fukushima đã thiết kế CNN với chủ đích mô phỏng phát hiện của Hubel và Wiesel** — công trình đoạt giải Nobel năm 1981.
>
> *(chuyển sang cột phải)*
>
> Từ trực giác sinh học đó, CNN đông cứng thành **bốn giả định**:
>
> **Một — Locality**: pixel chủ yếu liên quan đến láng giềng, dùng kernel nhỏ thay vì kết nối đầy đủ.
>
> **Hai — Weight sharing**: cùng bộ lọc dùng được khắp ảnh, giảm tham số từ O(H²W²) xuống O(k²).
>
> **Ba — Translation equivariance**: dịch ảnh thì feature map dịch tương ứng. Pooling sau đó biến nó thành invariance cục bộ.
>
> **Bốn — Hierarchical composition**: đặc trưng phức tạp là tổ hợp của đặc trưng đơn giản.
>
> *(kết phần)*
>
> Khi bốn giả định này đúng, CNN cực kỳ hiệu quả. Khi vi phạm — ví dụ với dữ liệu bảng — nên dùng họ thuật toán khác. Em xin mời bạn *(tên thành viên 03)* tiếp tục với phần toán học hóa.

`→` *(chuyển sang thành viên 03)*

---

## Phần giữa B — Thành viên 03

### Slide 12 — Divider Phần IV  *(~20 giây)*

> Em xin tiếp tục. Phần này là **Trụ cột thứ tư — Toán học hóa và Ràng buộc**.
>
> Mỗi ràng buộc của bài toán được mã hóa bởi **đúng một thành phần toán học cụ thể** — không phải bằng quy tắc, mà bằng phép toán.

`→`

---

### Slide 13 — Bốn phép toán cốt lõi  *(~2 phút 30 giây)*

> *(chỉ vào ô Convolution)*
>
> **Phép tích chập 2D** — `S(i, j) = Σ Σ I(i+m, j+n) · K(m, n)`. Trực giác “kernel cục bộ trượt khắp ảnh” được hiện thực hóa bằng phép toán này. Với ảnh đa kênh, ta cộng dồn theo c rồi cộng bias. **Quan trọng nhất: kernel không thiết kế thủ công — nó được học bằng gradient descent.**
>
> *(chuyển sang ReLU)*
>
> **ReLU** — `max(0, x)`. Một phép so sánh duy nhất với 0. Rẻ tiền, không bão hòa phía dương — gradient không biến mất khi mạng sâu. Đây là lý do AlexNet 2012 thắng được sigmoid.
>
> *(chuyển sang Pooling)*
>
> **Max pooling** — chọn giá trị lớn nhất trong vùng p×p. Trực giác: vị trí pixel chính xác không quan trọng bằng việc đặc trưng có hiện diện. Pooling tạo ra **bất biến cục bộ với dịch chuyển nhỏ**.
>
> *(chuyển sang Softmax)*
>
> **Softmax** — `e^z_k / Σ e^z_j`. Ép đầu ra thành phân phối xác suất hợp lệ: mỗi giá trị trong khoảng (0,1), tổng bằng 1. Nhờ đó đầu ra mang ý nghĩa xác suất, và ta có khái niệm *confidence* để routing trong thực tế.
>
> Bốn phép toán — bốn ràng buộc — bốn quyết định thiết kế.

`→`

---

### Slide 14 — Tham số · Loss · Adam  *(~2 phút)*

> *(chỉ vào bảng tham số)*
>
> Mô hình của nhóm em có **421.642 tham số**: Conv1 có 320, Conv2 có 18.496, Dense 128 có 401.536, Dense output có 1.290. Phần lớn tham số nằm ở Dense — nhưng nhờ **chia sẻ trọng số** ở các lớp Conv, mạng vẫn học hiệu quả với chỉ 60.000 mẫu.
>
> *(chuyển sang Loss)*
>
> Hàm mất mát là **Cross-Entropy** — `L = − Σ y_k log(ŷ_k)`. Đặc tính quan trọng: **phạt mạnh khi mô hình tự tin sai**. Gán xác suất 0,01 cho nhãn đúng, loss bằng 4,6. Gán 0,5, loss chỉ 0,69. Cấu trúc này đẩy mô hình tránh tự tin sai, ổn định gradient khi train.
>
> *(chuyển sang Adam)*
>
> Optimizer là **Adam** — kết hợp Momentum và RMSProp. β₁ = 0,9 cho momentum, β₂ = 0,999 cho RMSProp, learning rate mặc định 0,001. Adam tự điều chỉnh learning rate cho từng tham số dựa trên lịch sử gradient — gần như là lựa chọn mặc định cho CNN hiện nay.

`→`

---

### Slide 15 — Trụ cột V · Loss vs. Metric  *(~2 phút)*

> Đây là điểm căng thẳng cốt lõi của Machine Learning: **Loss là cái ta tối thiểu được — Metric mới là cái ta thực sự cần**.
>
> *(cột trái)*
>
> Vì sao không dùng Accuracy trực tiếp làm Loss? Vì `arg max` là rời rạc, không khả vi — gradient gần như bằng 0 ở mọi nơi, không thể chạy gradient descent. Cross-Entropy là **proxy khả vi đồng xu hướng** với accuracy nhưng cho gradient trơn để tối ưu được.
>
> Hệ quả: Loss giảm có thể không kéo Accuracy tăng tương ứng. Mô hình có thể chỉ tăng confidence cho mẫu đã đúng. Đây là **nợ kỹ thuật cố hữu** — lý do ta luôn theo dõi cả Loss và Metric trong quá trình huấn luyện.
>
> *(cột phải)*
>
> Vẻ đẹp của Cross-Entropy là **dạng cộng** — ta có thể lắp ráp mục tiêu phụ mà không phải thiết kế lại từ đầu:
>
> Cộng L2 để giảm overfit. Cộng L1 để ép trọng số thưa. Cộng fairness penalty để phạt chênh lệch accuracy giữa nhóm dân cư. Cộng adversarial term để mô hình bền với tấn công.
>
> Em xin mời bạn *(tên thành viên 04)* trình bày phần cuối.

`→` *(chuyển sang thành viên 04)*

---

## Phần kết — Thành viên 04

### Slide 16 — Trụ cột VI · Rào cản  *(~2 phút)*

> Cảm ơn bạn. Em xin trình bày **Trụ cột thứ sáu — Rào cản và Thách thức**.
>
> *(cột trái — đã giải)*
>
> Cộng đồng nghiên cứu đã giải quyết **sáu trở ngại quá khứ**:
>
> Vanishing gradient — vá bằng ReLU, He initialization, Batch Normalization. Overfitting — Dropout, L2, Data Augmentation, Early Stopping. Mạng sâu khó train — skip connection của ResNet. CPU quá chậm — chuyển sang GPU và TPU. Thiếu nhãn — Transfer Learning từ ImageNet. Triển khai trên thiết bị nhúng — Quantization, Pruning, Knowledge Distillation.
>
> *(cột phải — còn lại)*
>
> Nhưng **sáu vấn đề lớn vẫn còn tồn đọng**:
>
> **Distribution shift** — mô hình rớt từ 99,1% trên MNIST xuống 88–94% trên ảnh điện thoại ánh sáng kém.
>
> **Adversarial vulnerability** — nhiễu nhỏ với chuẩn vô cùng nhỏ hơn 0,03, mắt người không thấy, có thể làm sai mô hình với confidence cao.
>
> **Lack of interpretability** — CNN là hộp đen, khó dùng trong y tế, pháp lý, tài chính.
>
> **OOD detection** — mô hình trả lời tự tin cho cả ảnh không phải chữ số.
>
> **Bất biến với biến đổi hình học lớn** — không bất biến với xoay quá 15 độ, scale lớn, perspective.
>
> **Few-shot learning** — cần hàng nghìn mẫu mỗi lớp; con người chỉ cần vài mẫu để học chữ mới.

`→`

---

### Slide 17 — Phân công + Hướng phát triển  *(~1 phút 30 giây)*

> *(cột trái → phải)*
>
> Về **phân công nhóm**:
>
> Bạn Phú — nhóm trưởng — phụ trách **Trụ cột I và II**, tổng hợp tài liệu và chỉnh hợp bản trình bày.
>
> Bạn *(tên thành viên 02)* — **Trụ cột III và IV** — trực giác CNN và toán học hóa các phép toán cốt lõi.
>
> Bạn *(tên thành viên 03)* — **Trụ cột V** — phân tích Loss và Metric, regularization.
>
> Em phụ trách **Trụ cột VI** — phân tích rào cản hiện tại và đề xuất hướng phát triển.
>
> *(chuyển xuống danh sách hướng phát triển)*
>
> Năm hướng nghiên cứu tiếp theo nhóm em đề xuất:
>
> **Một** — Data Augmentation nâng cao: elastic distortion, MixUp, CutMix, RandAugment.
>
> **Hai** — Self-supervised và Transfer Learning: SimCLR, MoCo, MAE giảm phụ thuộc nhãn.
>
> **Ba** — Capsule Networks: bất biến tự nhiên với biến đổi affine, không cần augmentation.
>
> **Bốn** — Vision Transformer và kiến trúc lai: ViT, Swin, ConvNeXt.
>
> **Năm** — Explainable và Robust AI: Grad-CAM, LIME, SHAP cho diễn giải; adversarial training, certified robustness cho an toàn.

`→`

---

### Slide 18 — Kết luận  *(~1 phút)*

> Em xin tổng kết.
>
> *(đọc câu pullquote, chậm)*
>
> **“Một bài toán tưởng đã giải xong vẫn còn là sân chơi phong phú — nếu ta đặt đúng câu hỏi từ đầu.”**
>
> *(chuyển xuống ba ô)*
>
> **Hành trình** — từ pixel 28×28 đến trí tuệ nhân tạo hiện đại — đi qua mô hình hóa, trực giác sinh học, toán học hóa, loss và metric, đến những giới hạn còn lại.
>
> **Bài học lớn nhất** — học biểu diễn quan trọng hơn thiết kế đặc trưng thủ công. Toán học là chìa khóa để debug và sáng tạo, không chỉ để dùng mô hình.
>
> **Kế tiếp** — mở rộng sang chữ cái, ngôn ngữ phi Latin, real-time recognition, Explainable AI và triển khai trên thiết bị nhúng.
>
> Nhóm em xin chân thành cảm ơn Thầy/Cô và các bạn đã lắng nghe. Chúng em sẵn sàng nhận câu hỏi và góp ý.

*(dừng, mỉm cười, nhìn về phía giảng viên)*

---

## Phụ lục — Câu hỏi dự kiến và hướng trả lời

**Q1. Tại sao chọn CNN mà không phải Vision Transformer?**
> ViT cần dữ liệu rất lớn để vượt CNN — với MNIST chỉ 60.000 mẫu, CNN học hiệu quả hơn nhờ inductive bias về locality và translation equivariance. ViT phù hợp khi có ImageNet-scale.

**Q2. 99,1% còn cách 99,7% SOTA bao xa? Vì sao không đẩy thêm?**
> Khoảng cách 0,6 điểm là vùng *long tail* — chủ yếu do augmentation chưa nâng cao và kiến trúc còn nông. Để đạt SOTA cần elastic distortion, ensemble nhiều mô hình, hoặc kiến trúc sâu hơn (ResNet) — đánh đổi với thời gian train. Nhóm em ưu tiên hiểu nguyên lý hơn là đua benchmark.

**Q3. Confusion matrix cho thấy nhầm lẫn nào nhiều nhất?**
> Theo phân tích trong báo cáo: chữ 9 có F1 thấp nhất, hay bị nhầm với 4 và 7. Chữ 8 hay nhầm với 3 và 0 do hai vòng tròn dễ biến thể. Đây là vùng cần augmentation tập trung.

**Q4. CNN có overfit không? Mô hình của nhóm xử lý ra sao?**
> Có dấu hiệu overfit nhẹ ở epoch sau (train acc tăng nhanh hơn val acc). Nhóm em chống bằng Dropout 0,5 ở lớp Dense, kết hợp Early Stopping với patience = 3 epoch.

**Q5. Có thử triển khai mô hình ra sản phẩm thật chưa?**
> Trong phạm vi đồ án, chưa triển khai end-to-end. Tuy nhiên báo cáo có phân tích pipeline tiền xử lý ảnh thực tế (segmentation, normalization) và đề xuất quantization để chạy trên thiết bị nhúng.

---

## Lưu ý thực hành cuối

- **Tổng duyệt 1 lần** trước buổi báo cáo — tính đúng thời gian từng người, không ai vượt quá phần được phân.
- **Slide 13 (4 công thức)** là slide nặng nhất — không đọc công thức, mà giải thích trực giác trước, đưa công thức làm minh chứng.
- **Slide 18** không chuyển slide trong khi nói câu pullquote — để khán phòng đọc cùng.
- Khi nhận câu hỏi, **đọc lại câu hỏi trước khi trả lời** để cả lớp cùng nghe rõ.
- Người không trình bày phần đó vẫn có thể bổ sung — nhưng để **người phụ trách trụ cột tương ứng nói trước**.
