# BÁO CÁO PHÂN TÍCH BÀI TOÁN NHẬN DIỆN CHỮ SỐ VIẾT TAY

> Phân tích theo khung sáu trụ cột, áp dụng cho bài toán nhận diện chữ số viết tay bằng Mạng Neural Tích Chập (CNN) trên bộ dữ liệu MNIST.

# 1. Bài toán gì, gặp trong tình huống thực tế thế nào

## Tình huống thực tế

Bài toán nhận diện chữ số viết tay (Handwritten Digit Recognition) xuất hiện ở rất nhiều bối cảnh đời sống và kinh doanh:

- **Tài chính – ngân hàng**: hệ thống ATM, đọc séc tự động, xử lý biểu mẫu thuế và hóa đơn điện tử – nơi yêu cầu độ chính xác trên 99,9% để tránh sai sót giao dịch.
- **Bưu chính và logistics**: USPS, FedEx, DHL, Amazon dùng OCR đọc mã bưu điện viết tay trên hàng tỷ kiện hàng mỗi năm để tự động phân loại và phân phối.
- **Y tế**: số hóa đơn thuốc, hồ sơ bệnh nhân và kết quả xét nghiệm viết tay vào hệ thống EHR, giảm sai sót do đọc nhầm chữ bác sĩ.
- **Giáo dục**: chấm thi tự động, đọc số báo danh và mã đề trong các kỳ thi quy mô lớn như tốt nghiệp THPT.
- **Công nghiệp 4.0**: nhà máy thông minh đọc số serial, mã lô viết tay từ dây chuyền sản xuất vào hệ thống ERP mà không cần con người can thiệp.

## Người ta thực sự muốn giải quyết điều gì

Trong tất cả tình huống trên, mong muốn cốt lõi của con người là **chuyển thông tin viết tay (analog) thành dữ liệu số (digital) tự động, nhanh và chính xác** – để giảm chi phí nhân công, tăng tốc luồng nghiệp vụ và loại bỏ sai sót do mệt mỏi của con người. Mỗi tình huống có một mục tiêu riêng nhưng cùng quy về một bài toán: **máy phải "đọc" được chữ số do người viết, bất chấp sự khác biệt về nét chữ, độ nghiêng, kích cỡ và phong cách**.

## Mô hình hóa bài toán

Bài toán thực tế "đọc chữ số" được trừu tượng hóa thành **bài toán phân loại đa lớp có giám sát (supervised multi-class classification)** với 10 lớp tương ứng các chữ số 0–9:

- **Không gian đầu vào** $X$: tập tất cả ma trận pixel kích thước $28 \times 28$ với giá trị chuẩn hóa trong $[0, 1]$. Mỗi ảnh là một vector 784 chiều.
- **Không gian đầu ra** $Y = \{0, 1, 2, ..., 9\}$: 10 nhãn rời rạc.
- **Hàm cần học** $f: X \to Y$ với $f(x) = \arg\max_k P(Y = k \mid X = x)$.
- **Tập huấn luyện**: 60.000 cặp $(x_i, y_i)$. **Tập kiểm tra**: 10.000 cặp độc lập.

## Đầu vào, đầu ra và mối liên hệ với bài toán thực tế

- **Đầu vào**: ảnh grayscale 28×28 đã được căn giữa và chuẩn hóa, mỗi pixel mang giá trị cường độ sáng $[0, 255]$ (chuẩn hóa về $[0, 1]$).
- **Đầu ra**: vector xác suất 10 chiều từ Softmax; nhãn cuối cùng là chỉ số có xác suất cao nhất, kèm độ tin cậy (confidence).
- **Liên hệ thực tế**: kết quả này là "khóa" mở cho hàng loạt nghiệp vụ tự động phía sau – ghi vào CSDL ngân hàng, gắn nhãn kiện hàng, điền vào EHR, đối chiếu phiếu thi. Độ tin cậy cũng được dùng để **routing**: ảnh có confidence thấp sẽ được chuyển cho nhân viên kiểm tra thủ công, giữ chất lượng tổng hệ thống ở mức cao mà không tốn nhân lực cho phần dễ.

# 2. Các ý tưởng để giải quyết bài toán

## Các họ ý tưởng và họ thuật toán tương ứng

Lịch sử bài toán nhận diện chữ số viết tay chia thành **ba họ ý tưởng lớn**, mỗi họ phản ánh một triết lý khác nhau về việc "máy nên học từ con người ở mức nào":

1. **Họ dựa trên quy tắc (Rule-based / Heuristic)** – con người mã hóa kinh nghiệm thành luật if-else.
2. **Họ học máy cổ điển (Classical Machine Learning)** – con người thiết kế đặc trưng, máy học cách phân loại từ đặc trưng đó. Bao gồm KNN, SVM, Random Forest, Gradient Boosting.
3. **Họ học sâu (Deep Learning – CNN, ViT)** – máy tự học cả đặc trưng lẫn cách phân loại từ dữ liệu thô.

## Tiến hóa lịch sử

### Giai đoạn 1: Rule-based (trước những năm 1990)

Các nhà khoa học quan sát rồi viết tay luật: "chữ 8 có hai vòng khép kín", "chữ 1 không có nét ngang", v.v. Đặc trưng được trích xuất thủ công gồm số điểm giao cắt, số đầu mút, số vòng khép kín, tỉ lệ chiều cao/rộng, vị trí trọng tâm.

**Điểm yếu**: cực kỳ giòn (brittle). Người Pháp viết "1" có gạch chân, người châu Á viết "7" thẳng đứng – một bộ luật chỉ phục vụ một phong cách. Mở rộng sang chữ cái phải thiết kế lại từ đầu.

### Giai đoạn 2: Machine Learning cổ điển (1990s – 2010s)

| Thuật toán | Accuracy MNIST | Cải tiến so với thế hệ trước |
|---|---|---|
| KNN (k=3, Euclidean) | 97,17% | Bỏ qua việc viết luật, chỉ cần "đo độ giống" giữa ảnh |
| KNN + Tangent distance | 98,6% | Bất biến với dịch chuyển/xoay nhỏ |
| SVM + RBF kernel | 98,6% | Có nền tảng lý thuyết về margin, generalization tốt |
| SVM + HOG features | ≈99% | Đặc trưng HOG mạnh hơn pixel thô |
| Random Forest | 97,3% | Train nhanh, ổn định, dễ song song |

**Bước nhảy**: chuyển từ "viết luật" sang "đo lường + thống kê". Tuy nhiên đặc trưng (HOG, SIFT, Gabor) **vẫn do người thiết kế** – quá trình này tốn thời gian, đòi hỏi chuyên môn ngành ảnh, và là nút thắt chính của hiệu suất.

### Giai đoạn 3: Deep Learning – CNN và sau đó

| Kiến trúc | Năm | Đột phá |
|---|---|---|
| LeNet-5 | 1998 | CNN thương mại đầu tiên, đọc séc cho Bank of America |
| AlexNet | 2012 | ReLU + Dropout + GPU, giảm 10% lỗi trên ImageNet |
| VGGNet | 2014 | Chứng minh độ sâu là chìa khóa, kernel 3×3 xếp chồng |
| GoogLeNet/Inception | 2014 | Module song song nhiều kích thước kernel, ít tham số hơn |
| ResNet | 2015 | Skip connection giải quyết vanishing gradient ở mạng rất sâu |
| EfficientNet | 2019 | Compound scaling – tối ưu đồng thời depth/width/resolution |
| Vision Transformer | 2020 | Chia ảnh thành patch, dùng self-attention thay tích chập |

**Bước nhảy lớn**: Deep Learning **tự học đặc trưng** (representation learning) – con người không còn phải thiết kế HOG, SIFT nữa. Mỗi lớp sâu hơn học một mức trừu tượng cao hơn, mô phỏng đúng cách vỏ não thị giác xử lý phân cấp.

## Trực giác cốt lõi của từng họ – không phải công thức

- **Rule-based**: trực giác *"tôi nhìn thấy gì khi đọc chữ"* – con người tự nội quan rồi viết ra. Hạn chế: nội quan của một người không bao trùm được mọi cách viết.
- **KNN**: trực giác *"chữ giống nhau thì là cùng một chữ số"* – đo khoảng cách giữa ảnh mới và toàn bộ ảnh đã biết. Trực giác này rất gần với "trí nhớ liên tưởng" của con người.
- **SVM**: trực giác *"tìm đường biên phân chia rộng nhất giữa hai lớp"* – như cách con người vẽ ranh giới giữa hai khái niệm sao cho ranh giới ổn định nhất với nhiễu.
- **CNN**: trực giác *"thị giác là phân cấp – cạnh ghép thành góc, góc ghép thành hình, hình ghép thành đối tượng"*. Lấy cảm hứng trực tiếp từ thí nghiệm Hubel–Wiesel (1959, Nobel 1981) về vỏ não V1, V2, V4, IT.
- **Vision Transformer**: trực giác *"mọi vùng của ảnh có thể liên quan đến mọi vùng khác"* – self-attention học các quan hệ dài hạn mà CNN với kernel nhỏ khó nắm.

## Mô hình hóa trực giác thành thuật toán cố định

CNN là ví dụ rõ nhất về việc **đông cứng một trực giác sinh học thành thuật toán**:

- Trực giác "neuron V1 chỉ phản ứng với cạnh trong vùng thụ cảm nhỏ" → **kernel tích chập kích thước nhỏ (3×3)** trượt khắp ảnh.
- Trực giác "cùng một loại cạnh có thể xuất hiện ở bất cứ đâu" → **chia sẻ trọng số (weight sharing)**, dùng chung một kernel cho mọi vị trí.
- Trực giác "vị trí chính xác không quan trọng bằng việc đặc trưng có hiện diện" → **Max Pooling** chọn giá trị lớn nhất trong vùng nhỏ, tạo bất biến cục bộ với dịch chuyển.
- Trực giác "đặc trưng có cấu trúc phân cấp" → **xếp chồng nhiều lớp tích chập**, mỗi lớp học mức trừu tượng cao hơn.
- Trực giác "đầu ra cuối cùng là một quyết định trên không gian rời rạc" → **Softmax** ép đầu ra thành phân phối xác suất hợp lệ.

## Khoảng còn lệch giữa thuật toán và mong muốn

Ngay cả CNN hiện đại đạt 99,7% trên MNIST vẫn chưa phủ hết mong muốn thực tế:

- Người dùng muốn đọc chữ số chụp từ điện thoại trong điều kiện ánh sáng kém → mô hình rớt xuống 88–94% do **distribution shift**.
- Người dùng muốn biết *tại sao* mô hình trả lời "3" chứ không phải "8" → CNN là **hộp đen**, thiếu interpretability.
- Người dùng muốn hệ thống an toàn trước tấn công → CNN rất nhạy với **adversarial noise**, một lượng nhiễu nhỏ không nhìn thấy có thể làm sai hoàn toàn.
- Người dùng muốn xoay/nghiêng ảnh tự nhiên → CNN chỉ bất biến với dịch chuyển nhỏ, không bất biến với xoay/scale lớn.

Đây là khoảng "lệch pha" mà các hướng nghiên cứu hiện tại (Capsule Networks, Vision Transformer, Explainable AI, adversarial training) đang cố gắng thu hẹp.

# 3. Trụ cột 1: Bản chất và Bối cảnh (Ontology – Cái "Tại sao")

> Mục tiêu: hiểu sự kết nối giữa thế giới thực hỗn độn và bài toán toán học trừu tượng.

## Tình huống thực tế cụ thể

Năm họ tình huống điển hình tạo ra nhu cầu cho lớp bài toán phân loại chữ số viết tay:

1. **Ngân hàng xử lý séc**: hàng triệu séc/ngày, mỗi séc có số tài khoản và số tiền viết tay; sai 1 ký tự = sai giao dịch.
2. **Bưu chính**: phân loại hàng tỷ thư/năm theo mã ZIP viết tay – không thể làm thủ công với tốc độ kỳ vọng.
3. **Y tế**: bác sĩ viết liều lượng và tần suất tay; sai = ảnh hưởng tính mạng bệnh nhân.
4. **Giáo dục**: chấm thi tự động cho hàng triệu thí sinh trong vài ngày.
5. **Công nghiệp**: nhà máy đọc số serial từ dây chuyền chạy không dừng.

## Mục tiêu cốt lõi của từng tình huống

- Ngân hàng: **giảm rủi ro giao dịch** + tự động hóa.
- Bưu chính: **giảm chi phí nhân công** + tăng tốc phân phối.
- Y tế: **giảm sai sót y khoa** + số hóa hồ sơ.
- Giáo dục: **đảm bảo công bằng** + giảm thời gian công bố kết quả.
- Công nghiệp: **truy xuất nguồn gốc** + tích hợp ERP.

Tất cả đều quy về một mong muốn chung: **biến chữ viết tay – một dạng dữ liệu mơ hồ, biến thiên cao – thành dữ liệu số có cấu trúc, đáng tin cậy**.

## Mô hình hóa bài toán: từ mong muốn mơ hồ sang bài toán ML cụ thể

Mong muốn mơ hồ "máy đọc được chữ" được chuyển thành bài toán **phân loại đa lớp** qua bốn quyết định:

1. **Chọn đầu ra rời rạc**: 10 lớp tương ứng 10 chữ số (không phải hồi quy về một số thực).
2. **Chọn không gian đầu vào cố định**: ảnh 28×28 grayscale (chuẩn hóa kích thước trước khi đưa vào mô hình).
3. **Chọn phương pháp đánh giá**: accuracy + precision/recall/F1 cho từng lớp + confusion matrix.
4. **Chọn paradigm**: học có giám sát từ tập dữ liệu có nhãn (MNIST đã có sẵn nhãn do con người gán).

## Cơ chế giải quyết: Input → Output → giá trị thực tế

| Thành phần | MNIST/CNN | Ứng dụng thực tế |
|---|---|---|
| **Input** | Ảnh grayscale 28×28, pixel ∈ $[0,1]$ | Vùng ảnh chữ số đã được crop và chuẩn hóa từ ảnh tổng |
| **Output** | Vector xác suất 10 chiều, $\arg\max$ là nhãn dự đoán | Số được điền vào CSDL + confidence để routing |
| **Cách giúp giải quyết** | Phân loại đúng → ghi đúng số | Ngân hàng ghi đúng số tiền séc; bưu chính phân đúng vùng; bệnh viện ghi đúng liều thuốc |

Confidence là cầu nối quan trọng: nếu mô hình chỉ "tự tin 42%" cho dự đoán, hệ thống tự động **chuyển sang con người duyệt** – đây là cơ chế "human-in-the-loop" giúp đạt độ chính xác chấp nhận được trong nghiệp vụ rủi ro cao.

# 4. Trụ cột 2: Phân loại và Tiến hóa (Taxonomy – Cái "Lịch sử")

> Mục tiêu: hiểu dòng chảy ý tưởng và lý do tại sao phương pháp hiện tại tồn tại.

## Các họ thuật toán chính

| Họ | Triết lý cốt lõi | Đại diện |
|---|---|---|
| **Rule-based** | Con người viết luật | Hệ thống if-else, phân tích cấu trúc topo |
| **Dựa trên khoảng cách (Instance-based)** | "Giống thì cùng lớp" | KNN, KNN + Tangent |
| **Dựa trên margin** | Tìm biên rộng nhất | SVM (linear/RBF), SVM + HOG |
| **Dựa trên cây (Tree-based)** | Cắt không gian theo điều kiện | Decision Tree, Random Forest, XGBoost |
| **Mạng thần kinh nông** | Chồng vài lớp neuron, học từ vector đặc trưng | MLP cổ điển |
| **Mạng tích chập (CNN)** | Phân cấp đặc trưng từ pixel thô | LeNet-5 → ResNet → EfficientNet |
| **Mạng attention** | Học quan hệ toàn cục giữa các vùng | Vision Transformer, Swin Transformer |

## Các thế hệ thuật toán và bước nhảy vọt

### Trong họ CNN

| Thế hệ | Năm | Cải tiến điểm yếu nào của thế hệ trước |
|---|---|---|
| LeNet-5 | 1998 | (Mở đầu) – chứng minh CNN học được trên ảnh thật |
| AlexNet | 2012 | Sigmoid bão hòa → **ReLU**; overfitting → **Dropout**; CPU chậm → **GPU**. Bước nhảy về cả độ chính xác lẫn quy mô |
| VGGNet | 2014 | Kernel lớn không hiệu quả → dùng **kernel 3×3 xếp chồng**, sâu hơn nhưng ít tham số hơn |
| GoogLeNet | 2014 | Phải chọn 1 kích thước kernel → **Inception module** chạy nhiều kích thước song song |
| ResNet | 2015 | Mạng càng sâu càng khó học (vanishing gradient) → **skip connection** |
| EfficientNet | 2019 | Scaling tùy ý lãng phí → **compound scaling** tối ưu đồng thời |
| ViT | 2020 | Kernel cục bộ thiếu thông tin toàn cục → **self-attention** |

### Bước nhảy giữa các họ

- **Rule → ML cổ điển**: khắc phục **tính giòn**, không phải viết lại luật khi gặp phong cách mới.
- **ML cổ điển → CNN**: khắc phục **nút thắt thiết kế đặc trưng thủ công**, mô hình tự học representation.
- **CNN → ViT**: khắc phục **giới hạn cục bộ** của kernel, học được quan hệ dài hạn trong ảnh lớn.

## Cải thiện về hiệu suất, độ chính xác và khả năng mở rộng

| Tiêu chí | Rule-based | KNN | SVM | CNN cơ bản | CNN sâu (SOTA) |
|---|---|---|---|---|---|
| Accuracy MNIST | <90% | 97,17% | 98,6% | 99,1% | >99,7% |
| Thời gian train | – | Không cần | Trung bình | Trung bình | Cao |
| Thời gian predict | Rất nhanh | Chậm $O(N)$ | Nhanh | Rất nhanh | Rất nhanh |
| Khả năng mở rộng | Thấp | Thấp (RAM theo $N$) | Trung bình | Cao | Rất cao |

# 5. Trụ cột 3: Trực giác và Tư duy (Intuition – Cái "Logic")

> Mục tiêu: hiểu phần hồn của thuật toán trước khi đi vào công thức.

## Quan sát thực tế của con người về dữ liệu ảnh

Khi con người nhìn vào một ảnh chữ số viết tay, ta có ba quan sát ngầm định mà CNN khai thác triệt để:

1. **Tính cục bộ**: ý nghĩa của một pixel chủ yếu phụ thuộc vào các pixel lân cận, không phụ thuộc đều vào toàn bộ ảnh. Một cạnh ngang được xác định bởi 2–3 hàng pixel kề nhau.
2. **Tính bất biến vị trí**: một cạnh ngang vẫn là cạnh ngang dù nó nằm ở góc trên hay góc dưới ảnh – ý nghĩa không đổi khi dịch chuyển.
3. **Tính phân cấp**: chữ số = tập hợp các nét → các nét = tập hợp các cạnh → các cạnh = thay đổi cường độ pixel cục bộ. Cấu trúc này gập 3 tầng.

## Mô phỏng cách tư duy nào của con người

CNN sao chép trực tiếp **luồng thị giác bụng (ventral stream)** trong não:

| Vùng não | Chức năng sinh học | Lớp CNN tương đương |
|---|---|---|
| Võng mạc | Cảm thụ pixel | Input layer |
| V1 | Phát hiện cạnh có hướng | Conv layer 1 (32 filters) |
| V2 | Phát hiện góc, chỗ giao | Conv layer 2 (64 filters) |
| V4 | Hình dạng trung cấp, đường cong | Conv layer 3 (nếu có) |
| IT | Nhận diện đối tượng tổng thể | Fully Connected + Softmax |

Đây không phải sự tương đồng ngẫu nhiên – LeCun và Fukushima (Neocognitron, 1980) đã thiết kế CNN với chủ đích mô phỏng phát hiện của Hubel–Wiesel.

## Giả định ngầm định của CNN

CNN "tin" vào bốn điều về dữ liệu:

1. **Locality (cục bộ)**: pixel liên quan đến láng giềng → dùng kernel nhỏ thay vì kết nối đầy đủ. Giả định này đúng với ảnh tự nhiên, sai với dữ liệu bảng (tabular).
2. **Weight sharing (chia sẻ trọng số)**: cùng một bộ lọc hữu ích ở mọi vị trí → giảm tham số từ $O(H \times W \times H \times W)$ xuống $O(k^2)$.
3. **Translation equivariance**: dịch ảnh thì feature map dịch tương ứng. Pooling sau đó biến equivariance thành invariance cục bộ.
4. **Hierarchical composition (phân cấp)**: đặc trưng phức tạp = tổ hợp đặc trưng đơn giản. Đúng với ảnh, âm thanh, ngôn ngữ; có thể sai với dữ liệu phi cấu trúc.

Khi 4 giả định đúng, CNN cực kỳ hiệu quả. Khi vi phạm (dữ liệu bảng, đồ thị), nên dùng họ thuật toán khác (XGBoost, GNN).

## So sánh trực giác giữa các họ

- **KNN tin** rằng: "không gian ảnh có metric – ảnh giống nhau ở mức pixel thì cùng lớp". Sai khi cùng một chữ "3" được viết bằng hai phong cách rất khác nhau.
- **SVM tin** rằng: "có một biên phân cách phẳng trong không gian đặc trưng phù hợp". Cần kernel tốt để biến biên phi tuyến thành phẳng.
- **CNN tin** rằng: "đặc trưng có cấu trúc cục bộ và phân cấp". Phù hợp với ảnh tự nhiên.

## Cầu nối: Từ trực giác đến công thức toán

Phần này làm rõ mối liên hệ hai chiều giữa Trụ cột 3 (Trực giác) và Trụ cột 4 (Toán học): mỗi trực giác dẫn đến công thức nào, và ngược lại mỗi công thức phục vụ trực giác nào.

### Bảng ánh xạ Trực giác → Công thức

| # | Trực giác (Trụ cột 3) | Công thức toán (Trụ cột 4) | Tại sao công thức này hiện thực hóa được trực giác |
|---|---|---|---|
| 1 | "Pixel chỉ liên quan đến láng giềng" (Locality) | $S(i,j) = \sum_m \sum_n I(i+m, j+n) \cdot K(m, n)$ — kernel 3×3 chỉ nhìn 9 pixel | Phép tích chập **giới hạn vùng nhìn** bằng kích thước kernel. Kernel 3×3 = mỗi neuron chỉ kết nối 9 pixel, không phải 784. |
| 2 | "Cùng một cạnh hữu ích ở mọi vị trí" (Weight sharing) | Cùng một $K(m,n)$ được dùng cho **mọi** $(i,j)$ — không có $K_{i,j}$ riêng | Chia sẻ trọng số = dùng chung kernel. Giảm tham số từ $784 \times 784 = 614.656$ (fully connected) xuống $3 \times 3 = 9$ (1 kernel). |
| 3 | "Vị trí chính xác không quan trọng, chỉ cần biết có hay không" (Invariance) | $P(i,j) = \max_{m,n} S(i \cdot s + m, j \cdot s + n)$ — Max Pooling | Max chọn giá trị lớn nhất trong vùng 2×2 → dù đặc trưng dịch 1 pixel, max vẫn bắt được. Tạo **bất biến cục bộ**. |
| 4 | "Đặc trưng phức tạp = tổ hợp đặc trưng đơn giản" (Hierarchy) | Xếp chồng: $S_2 = \text{ReLU}(K_2 * S_1)$, $S_3 = \text{ReLU}(K_3 * S_2)$, ... | Mỗi lớp nhận feature map của lớp trước làm input → lớp 2 học tổ hợp của lớp 1, lớp 3 học tổ hợp của lớp 2. |
| 5 | "Mạng phải phi tuyến để phân biệt 10 lớp" | $\text{ReLU}(x) = \max(0, x)$ chèn sau mỗi lớp tuyến tính | Không có ReLU, 100 lớp tuyến tính = 1 lớp tuyến tính. ReLU "bẻ cong" không gian để tạo biên phân loại phức tạp. |
| 6 | "Đầu ra phải là xác suất để so sánh được" | $\sigma(z)_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$ — Softmax | Ép 10 logit thành phân phối xác suất hợp lệ (dương, tổng = 1). Cho phép diễn giải "mô hình tin 97% đây là số 3". |
| 7 | "Phạt nặng khi mô hình tự tin sai" | $L = -\log(\hat{y}_{y_\text{true}})$ — Cross-Entropy | $-\log(0{,}01) = 4{,}6$ phạt gấp 6,7 lần so với $-\log(0{,}5) = 0{,}69$. Gradient lớn khi sai → học nhanh từ lỗi. |

### Đọc ngược: Từ công thức → trực giác

Khi gặp một công thức trong Trụ cột 4, luôn hỏi: **"Công thức này phục vụ quan sát nào của con người?"**

- Thấy **kernel 3×3** → hỏi: tại sao không 28×28? → Vì con người quan sát rằng pixel chỉ liên quan cục bộ.
- Thấy **Max Pooling 2×2** → hỏi: tại sao bỏ 75% thông tin? → Vì con người nhận ra vị trí chính xác không quan trọng bằng sự hiện diện.
- Thấy **Softmax** → hỏi: tại sao không chỉ lấy argmax? → Vì con người cần biết mô hình "chắc bao nhiêu phần trăm" để quyết định có tin hay chuyển cho người kiểm tra.
- Thấy **Dropout 0,5** → hỏi: tại sao tắt ngẫu nhiên neuron? → Vì con người quan sát rằng mạng hay "thuộc bài" (overfitting) – Dropout buộc mạng học đặc trưng phân tán, không phụ thuộc vào một neuron đơn lẻ.

### Ví dụ minh họa khi thuyết trình

**Slide gợi ý**: Vẽ mũi tên hai chiều giữa hai cột:

```
TRỰC GIÁC (Trụ cột 3)              CÔNG THỨC (Trụ cột 4)
─────────────────────               ─────────────────────
"Pixel liên quan cục bộ"  ──────►  Kernel 3×3, tích chập
                           ◄──────  (Tại sao 3×3? Vì locality)

"Cùng cạnh ở mọi nơi"    ──────►  Weight sharing (1 kernel cho mọi vị trí)
                           ◄──────  (Tại sao share? Vì translation invariance)

"Có hay không > ở đâu"    ──────►  Max Pooling 2×2
                           ◄──────  (Tại sao max? Vì chỉ cần presence)

"Cạnh → góc → hình"       ──────►  Xếp chồng Conv layers
                           ◄──────  (Tại sao nhiều lớp? Vì hierarchy)

"Phải phi tuyến"           ──────►  ReLU sau mỗi lớp
                           ◄──────  (Tại sao ReLU? Vì cần biên cong)

"Đầu ra là xác suất"      ──────►  Softmax
                           ◄──────  (Tại sao Softmax? Vì cần diễn giải)

"Phạt mạnh khi sai"       ──────►  Cross-Entropy Loss
                           ◄──────  (Tại sao -log? Vì phạt tỉ lệ nghịch)
```

Khi thuyết trình, mỗi khi giới thiệu một công thức mới, **bắt đầu bằng trực giác** ("Con người quan sát rằng..."), rồi mới đưa công thức ("Để hiện thực hóa quan sát này, ta dùng..."). Ngược lại, khi ai hỏi "tại sao dùng công thức này?", trả lời bằng trực giác tương ứng.

---

# 6. Trụ cột 4: Toán học hóa và Ràng buộc (Formalization – Cái "Công thức")

> Mục tiêu: hiểu cách biến trực giác thành phép toán cụ thể.

## Phép toán chủ đạo: Tích chập 2D

Trực giác "kernel cục bộ trượt khắp ảnh" được hiện thực hóa bằng phép tích chập:

$$S(i, j) = (I * K)(i, j) = \sum_m \sum_n I(i+m,\ j+n) \cdot K(m, n)$$

Với ảnh đa kênh (RGB hoặc nhiều feature map):

$$S(i, j) = \sum_m \sum_n \sum_c I(i+m,\ j+n,\ c) \cdot K(m, n, c) + b$$

**Ví dụ cụ thể**: kernel Sobel phát hiện cạnh dọc $K = \begin{pmatrix}-1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1\end{pmatrix}$ áp lên vùng có gradient dọc rõ rệt sẽ cho giá trị lớn; áp lên vùng đồng nhất cho giá trị gần 0.

## Cài cắm ràng buộc qua công thức toán học

Mỗi ràng buộc của bài toán được mã hóa bằng một thành phần toán học cụ thể:

| Ràng buộc | Công thức / kỹ thuật ép tuân thủ |
|---|---|
| Đầu ra phải là phân phối xác suất | **Softmax**: $\sigma(z)_k = \dfrac{e^{z_k}}{\sum_j e^{z_j}}$, đảm bảo $\sigma_k \in (0,1)$ và $\sum_k \sigma_k = 1$ |
| Mạng phải phi tuyến để học biên phức tạp | **ReLU**: $\text{ReLU}(x) = \max(0, x)$, chèn sau mỗi lớp tuyến tính |
| Bất biến với dịch chuyển nhỏ | **Max Pooling**: $P(i,j) = \max_{m,n} S(i \cdot s + m,\ j \cdot s + n)$ |
| Giảm overfitting trong lớp dày đặc | **Dropout**: tắt ngẫu nhiên neuron với xác suất $p = 0,5$ khi train |
| Gradient ổn định khi train sâu | Khởi tạo He, batch normalization, skip connection (ResNet) |

## Tham số hóa: trực giác thành tham số học được

Mỗi trực giác được "đông cứng" thành một tập trọng số:

| Lớp | Trực giác | Số tham số |
|---|---|---|
| Conv2D (32 filters, 3×3) | "Học 32 loại cạnh ở mức thấp" | $32 \times (3 \times 3 \times 1) + 32 = 320$ |
| Conv2D (64 filters, 3×3) | "Học 64 loại tổ hợp cạnh ở mức cao hơn" | $64 \times (3 \times 3 \times 32) + 64 = 18\,496$ |
| Dense (128 neurons) | "Tổng hợp đặc trưng thành mã 128-D" | $128 \times 3136 + 128 = 401\,536$ |
| Dense output (10 neurons) | "Phân lớp về 10 chữ số" | $10 \times 128 + 10 = 1\,290$ |
| **Tổng** | | **421.642 tham số** |

Mạng có **421.642 độ tự do** để học – một con số lớn nhưng hợp lý so với 60.000 mẫu MNIST nhờ chia sẻ trọng số trong các lớp tích chập.

## Hàm mất mát Cross-Entropy

Trực giác "mô hình bị phạt nặng nếu gán xác suất thấp cho nhãn đúng" được hiện thực hóa bằng:

$$L(y, \hat{y}) = -\sum_k y_k \log(\hat{y}_k) = -\log(\hat{y}_{y_{\text{true}}})$$

Vì $y$ là one-hot, hàm mất mát chỉ phụ thuộc vào xác suất gán cho nhãn đúng. $\hat{y} = 1{,}0 \Rightarrow L = 0$; $\hat{y} = 0{,}01 \Rightarrow L = 4{,}6$. Đặc tính này tạo gradient lớn khi mô hình sai, đẩy nhanh quá trình học.

## Thuật toán tối ưu Adam

Cập nhật tham số kết hợp momentum và RMSProp:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\theta_t = \theta_{t-1} - \alpha \cdot \dfrac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Mặc định: $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$, $\epsilon = 10^{-8}$, $\alpha = 0{,}001$.

# 7. Trụ cột 5: Sự lệch pha giữa Toán và Thực tế (Alignment – Cái "Khoảng cách")

> Mục tiêu: hiểu căng thẳng giữa cái có thể tối ưu và cái thực sự muốn.

## Thành phần của hàm mất mát và lý do chọn

Hàm mất mát được dùng là **Categorical Cross-Entropy**:

$$L_{\text{total}} = -\dfrac{1}{N} \sum_{i=1}^{N} \sum_{k=0}^{9} y_k^{(i)} \log\bigl(\hat{y}_k^{(i)}\bigr)$$

Lý do chọn:

1. **Khả vi everywhere**: cần thiết để chạy gradient descent.
2. **Lồi cục bộ với Softmax**: dạng kết hợp Softmax + Cross-Entropy có gradient đẹp $\partial L / \partial z_k = \hat{y}_k - y_k$, ổn định số học.
3. **Phạt mạnh khi sai tự tin**: $-\log(0{,}01) = 4{,}6$ phạt nặng hơn nhiều so với $-\log(0{,}5) = 0{,}69$, đẩy mô hình tránh "tự tin sai".
4. **Có nền tảng xác suất (Maximum Likelihood)**: tối thiểu cross-entropy = cực đại hợp lý của dữ liệu giả thiết Categorical.

## Chỉ số đánh giá (Metric)

Năm metric chính được sử dụng:

| Metric | Công thức | Mục đích |
|---|---|---|
| Accuracy | $\frac{\text{số đúng}}{\text{tổng số}}$ | Đo tổng quát, MNIST khá cân bằng nên đủ tin cậy |
| Precision | $\frac{TP}{TP + FP}$ | Trong các mẫu dự đoán là $k$, bao nhiêu thực sự là $k$ |
| Recall | $\frac{TP}{TP + FN}$ | Trong các mẫu thực sự là $k$, mô hình bắt được bao nhiêu |
| F1-Score | $\frac{2PR}{P + R}$ | Cân bằng Precision và Recall |
| Confusion Matrix | Ma trận 10×10 | Cho biết nhầm lẫn giữa cặp lớp nào |

## Khoảng cách: tại sao không dùng Metric trực tiếp làm Loss

Đây là điểm căng thẳng cốt lõi:

- **Accuracy là rời rạc, không khả vi**: $\arg\max$ tạo ra hàm bậc thang. Đạo hàm theo trọng số gần như bằng 0 ở mọi nơi, không thể chạy gradient descent.
- **Cross-Entropy là proxy khả vi**: nó có cùng xu hướng với accuracy (giảm CE → tăng accuracy) nhưng cho gradient "trơn" để tối ưu được.
- **Sự lệch pha**: Loss giảm có thể không kéo Accuracy tăng tương ứng. Ví dụ, mô hình có thể giảm CE bằng cách tăng confidence cho mẫu đã đúng (không thay đổi accuracy) thay vì sửa mẫu sai. Đây là lý do ta theo dõi cả Loss và Metric trong quá trình train.

> **Tối ưu toán học** ≠ **đạt được mục tiêu**. Loss là cái ta tối thiểu được; Metric là cái ta thực sự quan tâm. Khoảng cách này là một dạng "nợ kỹ thuật" cố hữu của ML.

## Ví dụ cụ thể: Lệch pha giữa Loss và Metric

**Tình huống**: Mô hình CNN đang train trên MNIST, epoch 8 → epoch 9:

| Epoch | Cross-Entropy Loss | Accuracy |
|---|---|---|
| 8 | 0,0289 | 99,11% |
| 9 | 0,0267 | 99,11% |

Loss giảm từ 0,0289 xuống 0,0267 (cải thiện 7,6%), nhưng accuracy **không đổi** ở 99,11%.

**Giải thích**: Loss giảm vì mô hình tăng confidence cho 9.911 mẫu đã đúng (ví dụ: từ 92% lên 97% cho nhãn đúng), nhưng 89 mẫu sai vẫn sai. Cross-Entropy "thưởng" việc tự tin hơn cho mẫu đúng, dù accuracy không thay đổi.

**Tình huống ngược – Loss tăng nhưng Metric cải thiện**: Giả sử mô hình đang dự đoán 50 mẫu chữ "9" sai thành "4" với confidence 51% cho "4". Sau một bước cập nhật, mô hình chuyển sang dự đoán đúng "9" với confidence chỉ 55%. Accuracy tăng 50 mẫu, nhưng tổng loss có thể tăng vì $-\log(0{,}55) = 0{,}60$ lớn hơn $-\log(0{,}51) = 0{,}67$ trên nhãn "4" cũ – tức là loss trên các mẫu khác bị ảnh hưởng bởi sự phân phối lại xác suất.

**Bài học cho thuyết trình**: Khi báo cáo kết quả, luôn trình bày **cả Loss lẫn Metric** theo từng epoch. Nếu chỉ nhìn Loss giảm mà kết luận "mô hình đang tốt lên" là sai – phải kiểm tra Accuracy có tăng tương ứng không.

## Ví dụ cụ thể: Lệch pha giữa Metric và Ứng dụng thực tế

**Tình huống 1 – Accuracy 99,1% nhưng ngân hàng từ chối triển khai**:

Mô hình đạt 99,1% trên MNIST test set. Nhưng khi ngân hàng thử nghiệm với ảnh séc thật:
- Séc viết bằng bút mực xanh trên nền có hoa văn → accuracy rớt xuống 91%.
- Số tiền "1.000.000" bị nhận nhầm thành "7.000.000" → thiệt hại 6 triệu đồng/giao dịch.
- Ngân hàng yêu cầu: sai **0 lần** trên 10.000 giao dịch cho số tiền > 1 triệu. Accuracy 99,1% = 89 lỗi/10.000 → **không đạt yêu cầu nghiệp vụ**.

**Tình huống 2 – F1-Score 99% nhưng bưu chính vẫn giao nhầm**:

Mô hình phân loại mã ZIP đạt F1 = 99%. Nhưng:
- Mã ZIP "70000" (TP.HCM) bị nhầm thành "10000" (Hà Nội) với tần suất 0,3%.
- 0,3% × 1 triệu kiện hàng/ngày = 3.000 kiện giao nhầm thành phố mỗi ngày.
- Chi phí giao lại: 50.000đ/kiện × 3.000 = 150 triệu đồng/ngày thiệt hại.

Metric "tốt" trên giấy nhưng **hậu quả kinh doanh không chấp nhận được** vì metric đo trung bình, còn ứng dụng quan tâm đến worst-case trên các lớp nhạy cảm.

**Tình huống 3 – Confusion matrix đẹp nhưng người dùng bực bội**:

Mô hình nhận diện chữ số trên app điện thoại đạt 98,5% accuracy khi test offline. Nhưng khi triển khai:
- Người dùng chụp ảnh nghiêng 30° → mô hình trả lời sai nhưng **confidence 95%** (không có cơ chế "tôi không biết").
- Người dùng mất niềm tin vì app "tự tin sai" → uninstall.
- Metric không đo **trải nghiệm người dùng**: thời gian phản hồi, khả năng từ chối trả lời khi không chắc, UX khi sai.

**Bảng tổng hợp hai kiểu lệch pha**:

| Kiểu lệch pha | Nguyên nhân gốc | Ví dụ MNIST | Cách phát hiện |
|---|---|---|---|
| Loss tốt, Metric tệ | Loss thưởng confidence, không thưởng đúng/sai | Loss giảm 7,6% nhưng accuracy đứng yên | Vẽ cả hai đường trên cùng biểu đồ, quan sát divergence |
| Metric tốt, Ứng dụng tệ | Metric đo trung bình, ứng dụng quan tâm worst-case hoặc chi phí không đều | 99,1% accuracy nhưng 89 lỗi × chi phí cao = thiệt hại lớn | Tính **cost-weighted error**, test trên dữ liệu thực, đo user satisfaction |

## Độ linh hoạt khi thêm điều kiện mới

Cross-Entropy cộng được với các thành phần phụ:

- **Thêm fairness**: $L = L_{\text{CE}} + \lambda \cdot L_{\text{fairness}}$, ví dụ phạt sự chênh lệch accuracy giữa các nhóm dân cư.
- **Thêm sparsity (L1)**: $L = L_{\text{CE}} + \lambda \|\theta\|_1$, ép trọng số thưa để mô hình nhẹ hơn.
- **Thêm regularization (L2)**: $L = L_{\text{CE}} + \lambda \|\theta\|_2^2$, giảm overfitting.
- **Thêm robustness chống adversarial**: $L = L_{\text{CE}}(x, y) + L_{\text{CE}}(x + \delta, y)$ với $\delta$ là nhiễu tấn công.

Đây là một sức mạnh lớn của hàm mất mát dạng cộng – ta có thể "lắp ráp" mục tiêu phụ mà không phải thiết kế lại toàn bộ.

# 8. Trụ cột 6: Rào cản và Thách thức (Obstacles – Cái "Ma sát")

> Mục tiêu: nhận diện giới hạn của công nghệ hiện tại.

## Trở ngại đã được giải quyết

| Trở ngại quá khứ | Giải pháp đã áp dụng |
|---|---|
| Vanishing gradient với sigmoid/tanh | **ReLU** + **He initialization** + **Batch Normalization** |
| Overfitting trong mạng lớn | **Dropout**, **L2 regularization**, **Data Augmentation**, **Early Stopping** |
| Mạng sâu khó train | **Skip connection (ResNet)**, **layer normalization** |
| CPU quá chậm | **GPU** với hàng nghìn lõi song song; **TPU** cho kích thước lớn |
| Thiếu dữ liệu nhãn | **Transfer Learning** từ ImageNet, **Pre-training** lớn |
| Inference chậm trên thiết bị nhúng | **Quantization** (float32 → int8), **Pruning**, **Knowledge Distillation** |

## Trở ngại còn tồn đọng (vùng tối)

| Trở ngại | Mô tả |
|---|---|
| **Distribution shift** | Mô hình train trên MNIST chuẩn rớt từ 99,1% xuống 88–94% trên ảnh điện thoại ánh sáng kém |
| **Adversarial vulnerability** | Nhiễu nhỏ ($\|\delta\|_\infty < 0{,}03$) làm sai mô hình với confidence cao – chưa có giải pháp tổng quát |
| **Lack of interpretability** | CNN là hộp đen, khó giải thích quyết định cho domain rủi ro cao (y tế, pháp lý, tài chính) |
| **Out-of-distribution detection** | Mô hình trả lời tự tin cho cả ảnh không phải chữ số (vd. ảnh mèo) – không biết "không biết" |
| **Bất biến với biến đổi hình học lớn** | CNN không bất biến với xoay >15°, scale lớn, perspective distortion – cần augmentation rộng hoặc Capsule Networks |
| **Few-shot learning** | Cần hàng nghìn mẫu cho mỗi lớp; con người chỉ cần vài mẫu để học chữ mới |

## Lỗi chung và lỗi riêng

**Lỗi chung của lớp bài toán phân loại ảnh viết tay:**

- Thiếu dữ liệu có nhãn cho ngôn ngữ ít phổ biến (chữ Khmer, Lào, ký tự cổ).
- Distribution shift khi triển khai ra môi trường thực.
- Bias trong dữ liệu huấn luyện (MNIST chủ yếu là chữ Mỹ thập niên 1990).

**Lỗi riêng của họ CNN:**

- Bất biến hạn chế (chỉ với dịch chuyển nhỏ qua pooling).
- Khó học quan hệ dài hạn trong ảnh lớn (Vision Transformer khắc phục).
- Sensitivity với adversarial attack đặc biệt nghiêm trọng so với họ khác.

**Lỗi riêng của họ KNN/SVM:**

- KNN: predict chậm $O(N)$ – không scale được khi $N$ lớn.
- SVM: train tốn RAM với dataset lớn; phụ thuộc nặng vào kernel.

## Hướng đi tương lai

Năm hướng nghiên cứu chính đang được đẩy mạnh:

1. **Data Augmentation nâng cao**: elastic distortion, MixUp, CutMix, RandAugment đẩy MNIST lên 99,7%.
2. **Transfer Learning và Self-supervised Learning**: học biểu diễn từ dữ liệu không nhãn (SimCLR, MoCo, MAE), giảm phụ thuộc nhãn.
3. **Capsule Networks**: biểu diễn vector thay scalar, bất biến tự nhiên với biến đổi affine mà không cần augmentation.
4. **Vision Transformers và kiến trúc lai**: ViT, Swin, ConvNeXt – kết hợp ưu điểm cục bộ của CNN với toàn cục của attention.
5. **Explainable AI và Robust ML**: Grad-CAM, LIME, SHAP cho diễn giải; adversarial training, certified robustness cho an toàn.

Xa hơn, **few-shot learning** (MAML) và **meta-learning** đang tiếp cận khả năng học từ vài mẫu của con người – đây có lẽ là biên giới khó nhất và cũng hứa hẹn nhất của lĩnh vực.

---

## Tổng kết

Sáu trụ cột phân tích cho thấy bài toán nhận diện chữ số viết tay – tưởng chừng đã "giải xong" với accuracy >99% trên MNIST – thực chất vẫn là một sân chơi phong phú: từ việc mô hình hóa nhu cầu thực tế (Trụ cột 1), tiến hóa các họ thuật toán (Trụ cột 2), trực giác sinh học của CNN (Trụ cột 3), toán học hóa thành phép tích chập và Softmax (Trụ cột 4), khoảng cách giữa Loss và Metric (Trụ cột 5), đến những vùng tối còn lại như adversarial robustness và interpretability (Trụ cột 6). Hành trình từ pixel 28×28 đến trí tuệ nhân tạo hiện đại bắt đầu chính từ những câu hỏi này.

