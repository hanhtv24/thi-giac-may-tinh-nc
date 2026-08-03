# MỤC 2.3 — BẢN VIẾT LẠI (dùng để chép vào báo cáo Word)

> **Hướng dẫn sử dụng:**
> - Các công thức đánh số `(2.x)` nên gõ bằng **Equation Editor** của Word (Insert → Equation) để hiển thị đúng ký hiệu toán học.
> - Các trích dẫn `[n]` cần khớp với mục Tài liệu tham khảo — danh sách tài liệu cho riêng mục 2.3 đặt ở cuối file này, nhóm gộp vào danh mục chung của báo cáo.
> - Chỗ ghi `**[Hình 2.x]**` là vị trí cần chèn hình — gợi ý nội dung hình ghi ngay bên dưới.
> - Mục lục cần cập nhật: mục 2.3 nay có **5 tiểu mục** (2.3.1 → 2.3.5) thay vì 3.

---

## 2.3. Các thuật toán Deep Learning

Các thuật toán học máy cổ điển trình bày ở mục 2.2 (SVM, Decision Tree, Random Forest) có chung một hạn chế căn bản: chúng **không tự học được đặc trưng** từ dữ liệu thô, mà phụ thuộc hoàn toàn vào chất lượng của bước trích xuất đặc trưng được thực hiện trước đó. Với dữ liệu ảnh và video — nơi mỗi mẫu dữ liệu có số chiều rất lớn (một khung hình 224×224×3 tương ứng 150.528 giá trị) và thông tin có cấu trúc không gian – thời gian phức tạp — việc thiết kế đặc trưng thủ công (HOG, SIFT, Optical Flow thống kê) vừa tốn công, vừa khó bao quát hết tính đa dạng của dữ liệu thực tế.

Học sâu (Deep Learning) giải quyết vấn đề này bằng cách để mạng nơ-ron **tự học biểu diễn đặc trưng** trực tiếp từ dữ liệu thô thông qua nhiều tầng biến đổi phi tuyến. Trong bài toán phát hiện bạo lực trong video, ba kiến trúc học sâu có vai trò nền tảng, tương ứng với hai loại thông tin cần khai thác:

- **CNN (Convolutional Neural Network)** — khai thác thông tin **không gian** (spatial) trong từng khung hình;
- **RNN (Recurrent Neural Network)** — khai thác thông tin **thời gian** (temporal) giữa các khung hình liên tiếp;
- **LSTM (Long Short-Term Memory)** — cải tiến của RNN, cho phép học các phụ thuộc **dài hạn** trong chuỗi.

Mục này trình bày cơ sở lý thuyết của ba kiến trúc trên, một số kiến trúc mở rộng liên quan, và phân tích vị trí của chúng trong phương pháp mà đồ án lựa chọn.

---

### 2.3.1. Convolutional Neural Network (CNN)

#### a) Động lực ra đời

Nếu áp dụng mạng nơ-ron kết nối đầy đủ (fully-connected) truyền thống lên ảnh, mỗi nơ-ron ở lớp ẩn đầu tiên phải kết nối tới toàn bộ pixel đầu vào. Với ảnh 224×224×3 và lớp ẩn 1.000 nơ-ron, riêng lớp đầu tiên đã cần hơn 150 triệu tham số. Cách tiếp cận này gặp ba trở ngại: số tham số quá lớn dẫn tới quá khớp (overfitting); việc làm phẳng (flatten) ảnh thành vector một chiều làm mất quan hệ lân cận giữa các pixel; và mô hình không có tính bất biến với dịch chuyển — cùng một đối tượng xuất hiện ở hai vị trí khác nhau bị coi là hai đầu vào hoàn toàn khác biệt.

Mạng nơ-ron tích chập (CNN), khởi nguồn từ công trình của LeCun và cộng sự [1] và được phổ biến rộng rãi sau thành công của AlexNet trên ImageNet [2], khắc phục cả ba trở ngại trên nhờ ba nguyên lý thiết kế: **kết nối cục bộ** (mỗi nơ-ron chỉ quan sát một vùng nhỏ của ảnh), **chia sẻ trọng số** (cùng một bộ lọc được áp dụng trên toàn ảnh), và **phân cấp đặc trưng** (các lớp sâu hơn học các đặc trưng ngày càng trừu tượng).

#### b) Phép tích chập

Phép tích chập giữa ảnh đầu vào `I` và bộ lọc (kernel) `K` kích thước `m×n` được định nghĩa:

> **(2.1)**  S(i, j) = (I * K)(i, j) = Σ_a Σ_b I(i+a, j+b) · K(a, b) + b₀

trong đó `S` là bản đồ đặc trưng (feature map) đầu ra, `b₀` là hệ số điều chỉnh (bias). Bộ lọc `K` trượt qua toàn bộ ảnh với bước nhảy (stride) `S`, tại mỗi vị trí tính tổng có trọng số của vùng lân cận.

Kích thước bản đồ đặc trưng đầu ra được xác định bởi:

> **(2.2)**  H_out = ⌊(H_in − F + 2P) / S⌋ + 1

với `F` là kích thước bộ lọc, `P` là số pixel đệm (padding), `S` là bước nhảy.

Điểm khác biệt căn bản so với các phương pháp trích xuất đặc trưng thủ công là: các giá trị trong bộ lọc `K` **không được thiết kế trước** bởi con người mà được **học tự động** thông qua thuật toán lan truyền ngược (backpropagation). Mạng tự tìm ra những bộ lọc phù hợp nhất với dữ liệu và bài toán cụ thể.

#### c) Các thành phần chính của một mạng CNN

**Lớp tích chập (Convolutional layer).** Áp dụng công thức (2.1) để trích xuất đặc trưng cục bộ. Mỗi lớp thường sử dụng nhiều bộ lọc song song, mỗi bộ lọc phát hiện một loại mẫu khác nhau (cạnh ngang, cạnh dọc, góc, kết cấu…).

**Hàm kích hoạt phi tuyến (Activation function).** Phổ biến nhất là ReLU [3]:

> **(2.3)**  ReLU(x) = max(0, x)

Hàm kích hoạt phi tuyến là thành phần bắt buộc: nếu chỉ chồng các phép biến đổi tuyến tính lên nhau, toàn bộ mạng sâu vẫn tương đương với **một** phép biến đổi tuyến tính duy nhất, khiến việc tăng độ sâu trở nên vô nghĩa. ReLU được ưu tiên hơn sigmoid hay tanh vì đạo hàm của nó bằng 1 với mọi `x > 0`, do đó không gây suy giảm gradient khi lan truyền ngược qua nhiều lớp; ngược lại, đạo hàm của sigmoid có giá trị cực đại chỉ 0,25 nên gradient bị co lại nhanh chóng qua từng lớp. Ngoài ra ReLU có chi phí tính toán rất thấp (chỉ một phép so sánh).

**Lớp gộp (Pooling layer).** Thường dùng Max Pooling hoặc Average Pooling để giảm kích thước không gian của bản đồ đặc trưng. Lớp gộp mang lại ba lợi ích: giảm số lượng tham số và chi phí tính toán ở các lớp sau; tạo tính **bất biến cục bộ với dịch chuyển** (đối tượng dịch chuyển một vài pixel không làm thay đổi kết quả); và mở rộng trường tiếp nhận của các nơ-ron ở lớp sâu.

**Lớp kết nối đầy đủ (Fully Connected layer).** Ở các mạng CNN dùng cho phân loại, bản đồ đặc trưng cuối cùng được làm phẳng và đưa qua một hoặc vài lớp kết nối đầy đủ để đưa ra quyết định phân loại.

**[Hình 2.x]** *Sơ đồ kiến trúc CNN tổng quát: Input → [Conv → ReLU → Pooling] × N → Flatten/GAP → Fully Connected → Output.*

#### d) Đặc trưng phân cấp và trường tiếp nhận

Một tính chất quan trọng của CNN là khả năng học **đặc trưng theo phân cấp**: các lớp nông học những đặc trưng thị giác cơ bản (cạnh, góc, gradient màu); các lớp giữa tổ hợp chúng thành kết cấu và bộ phận đối tượng; các lớp sâu biểu diễn đối tượng hoàn chỉnh và ngữ nghĩa cấp cao. Trong bài toán phát hiện bạo lực, điều này tương ứng với việc mạng học từ các cạnh và đường viền cơ bản, đến hình dáng và tư thế con người, và cuối cùng là bố cục tương tác giữa nhiều người trong khung hình.

**Trường tiếp nhận (receptive field)** của một nơ-ron là vùng trên ảnh gốc mà nơ-ron đó "quan sát" được. Việc chồng nhiều lớp tích chập kích thước nhỏ làm trường tiếp nhận mở rộng dần: hai lớp 3×3 liên tiếp có trường tiếp nhận tương đương một lớp 5×5, ba lớp tương đương 7×7, và các lớp gộp làm trường tiếp nhận tăng nhanh hơn nữa. Đây là lý do các nơ-ron ở lớp sâu mới có đủ ngữ cảnh không gian để nhận biết các đối tượng lớn và mối quan hệ giữa chúng.

#### e) Transfer Learning và vai trò trích xuất đặc trưng

Huấn luyện một mạng CNN từ đầu (from scratch) đòi hỏi lượng dữ liệu rất lớn — tập ImageNet [4] gồm hơn 1,2 triệu ảnh — cùng tài nguyên tính toán tương ứng. Với các bài toán có quy mô dữ liệu vừa và nhỏ, hướng tiếp cận phổ biến và hiệu quả hơn là **học chuyển giao (transfer learning)**: sử dụng một mạng CNN đã được huấn luyện sẵn trên ImageNet làm **bộ trích xuất đặc trưng (feature extractor)**, giữ nguyên (đóng băng) trọng số đã học và chỉ huấn luyện phần phân loại phía sau.

Cơ sở lý thuyết của học chuyển giao chính là tính phân cấp đặc trưng đã nêu ở mục (d): các đặc trưng thị giác cấp thấp và trung bình — cạnh, kết cấu, hình dáng bộ phận — mang tính **tổng quát cho mọi loại ảnh tự nhiên**, không đặc thù riêng cho 1.000 lớp đối tượng của ImageNet. Chỉ có lớp phân loại cuối cùng mới thực sự gắn với tập nhãn ImageNet, và lớp này được loại bỏ khi sử dụng mạng làm bộ trích xuất đặc trưng (tham số `include_top=False`).

Đầu ra khi đó được lấy tại lớp **Global Average Pooling (GAP)** [5]: thay vì làm phẳng bản đồ đặc trưng cuối cùng kích thước 7×7×1280 thành vector 62.720 chiều, GAP lấy giá trị trung bình của mỗi kênh, thu được vector 1.280 chiều. Cách làm này giảm mạnh số chiều đặc trưng, hạn chế quá khớp, và khiến mô hình bất biến với kích thước ảnh đầu vào.

Vector đặc trưng thu được biểu diễn nội dung ngữ nghĩa cấp cao của khung hình, và có thể sử dụng trực tiếp làm đầu vào cho các mô hình học máy cổ điển như SVM hay Random Forest đã trình bày ở mục 2.2.

Cần lưu ý rằng học chuyển giao từ ImageNet vẫn tồn tại **khoảng cách miền (domain gap)**: ImageNet gồm ảnh tĩnh chất lượng cao với đối tượng thường nằm ở trung tâm khung hình, trong khi video giám sát có góc quay cao, độ phân giải thấp và nhiễu nén. Việc tiền huấn luyện trên các tập dữ liệu video hành động như Kinetics-400 sẽ cho đặc trưng phù hợp hơn, song đòi hỏi tài nguyên tính toán lớn hơn.

#### f) MobileNetV2 — kiến trúc được sử dụng trong đồ án

Đồ án sử dụng **MobileNetV2** [6] làm kiến trúc mặc định, với ResNet50 [7] là lựa chọn thay thế để so sánh. MobileNetV2 được thiết kế hướng tới các thiết bị có tài nguyên hạn chế, phù hợp với mục tiêu triển khai trên CPU của đồ án. Hai kỹ thuật cốt lõi tạo nên hiệu quả tính toán của kiến trúc này là:

**Tích chập tách biệt theo chiều sâu (Depthwise Separable Convolution).** Phép tích chập chuẩn thực hiện đồng thời hai nhiệm vụ: lọc theo không gian và trộn thông tin giữa các kênh. MobileNet [8] tách hai nhiệm vụ này thành hai bước riêng biệt:

- *Depthwise convolution:* mỗi kênh đầu vào được lọc bởi một bộ lọc riêng, không trộn kênh. Chi phí: `D_K² · M · D_F²`
- *Pointwise convolution:* dùng bộ lọc 1×1 để tổ hợp tuyến tính các kênh. Chi phí: `M · N · D_F²`

So với tích chập chuẩn có chi phí `D_K² · M · N · D_F²`, tỉ lệ giảm chi phí tính toán là:

> **(2.4)**  (D_K²·M·D_F² + M·N·D_F²) / (D_K²·M·N·D_F²) = 1/N + 1/D_K²

trong đó `D_K` là kích thước bộ lọc, `M` và `N` lần lượt là số kênh đầu vào và đầu ra, `D_F` là kích thước bản đồ đặc trưng. Với bộ lọc 3×3 và số kênh đầu ra lớn, công thức (2.4) cho mức giảm khoảng **8 đến 9 lần** số phép tính, trong khi độ chính xác chỉ suy giảm không đáng kể.

**Khối phần dư đảo ngược và nút thắt tuyến tính (Inverted Residual with Linear Bottleneck).** Khác với khối phần dư truyền thống của ResNet (rộng → hẹp → rộng), MobileNetV2 sử dụng cấu trúc đảo ngược (hẹp → rộng → hẹp): số kênh được mở rộng ở giữa khối để phép depthwise convolution có đủ không gian biểu diễn, sau đó nén trở lại. Tại lớp nén cuối, hàm kích hoạt ReLU **không** được áp dụng (linear bottleneck), vì ReLU tác động lên không gian đặc trưng số chiều thấp sẽ gây mất mát thông tin không thể khôi phục.

Với kiến trúc trên, bản đồ đặc trưng ở lớp tích chập cuối cùng của MobileNetV2 có 1.280 kênh; sau Global Average Pooling, mỗi khung hình được biểu diễn bởi một **vector đặc trưng 1.280 chiều** — chính là đầu vào cho bước tổng hợp và phân loại được mô tả ở Chương 3.

**[Hình 2.x]** *So sánh tích chập chuẩn và tích chập tách biệt theo chiều sâu (depthwise + pointwise).*

---

### 2.3.2. Recurrent Neural Network (RNN)

#### a) Động lực: giới hạn của CNN đối với dữ liệu video

CNN xử lý mỗi khung hình một cách **độc lập** và không có khái niệm về thứ tự thời gian. Tuy nhiên, như đã phân tích ở mục 2.1.2, hành vi bạo lực về bản chất là một **chuỗi hành động diễn ra theo thời gian**, không phải một trạng thái tĩnh. Một khung hình đơn lẻ ghi lại hình ảnh một người đang giơ tay là không đủ để xác định đó là động tác tấn công, cử chỉ chào hỏi, hay thao tác với lấy vật thể — thông tin phân biệt chỉ xuất hiện khi xét chuỗi khung hình trước và sau đó.

Mạng nơ-ron hồi quy (RNN) [9] được thiết kế để xử lý dữ liệu dạng chuỗi có thứ tự, như văn bản, tín hiệu âm thanh, hoặc chuỗi khung hình video.

#### b) Cơ chế hoạt động

Khác với mạng truyền thẳng, RNN duy trì một **trạng thái ẩn (hidden state)** được truyền và cập nhật qua từng bước thời gian, đóng vai trò "bộ nhớ" tóm tắt thông tin đã xử lý từ đầu chuỗi:

> **(2.5)**  h_t = tanh(W_hh · h_{t−1} + W_xh · x_t + b_h)
>
> **(2.6)**  y_t = W_hy · h_t + b_y

trong đó `x_t` là vector đầu vào tại bước thời gian `t` (trong bài toán này là vector đặc trưng CNN 1.280 chiều của khung hình thứ `t`), `h_t` là trạng thái ẩn tại bước `t`, và `W_hh`, `W_xh`, `W_hy` là các ma trận trọng số **được chia sẻ chung cho mọi bước thời gian**.

Do `h_t` phụ thuộc vào `h_{t−1}`, mà `h_{t−1}` lại phụ thuộc `h_{t−2}`, thông tin từ các khung hình trước có thể ảnh hưởng đến việc xử lý các khung hình sau — đây chính là cơ chế cho phép mô hình học được mối quan hệ theo thời gian mà CNN đơn thuần không nắm bắt được.

**[Hình 2.x]** *Sơ đồ RNN dạng trải phẳng theo thời gian, thể hiện luồng truyền của hidden state qua các bước.*

#### c) Vấn đề suy giảm và bùng nổ gradient

RNN nguyên bản gặp một hạn chế nghiêm trọng khi xử lý chuỗi dài, được phân tích lần đầu bởi Bengio và cộng sự [10]. Khi huấn luyện bằng thuật toán lan truyền ngược theo thời gian (Backpropagation Through Time), gradient truyền từ bước `t` về bước `k` phải nhân qua chuỗi đạo hàm:

> **(2.7)**  ∂h_t/∂h_k = ∏_{i=k+1}^{t} ∂h_i/∂h_{i−1} = ∏_{i=k+1}^{t} W_hhᵀ · diag(tanh′(·))

Biểu thức (2.7) là phép **nhân lặp lại cùng một ma trận trọng số** `W_hh` khoảng `(t − k)` lần. Gọi `λ` là trị riêng lớn nhất của `W_hh`, ta có hai trường hợp:

- Nếu `λ < 1`: gradient suy giảm theo hàm mũ về 0 — hiện tượng **suy giảm gradient (vanishing gradient)**;
- Nếu `λ > 1`: gradient tăng vô hạn — hiện tượng **bùng nổ gradient (exploding gradient)**.

Ngoài ra, do `|tanh′(x)| ≤ 1` với mọi `x`, thừa số này càng làm gradient co lại nhanh hơn.

Hệ quả thực tế đối với bài toán phát hiện bạo lực: khi gradient suy giảm, mô hình **không học được các phụ thuộc xa** trong chuỗi. Nếu một hành vi bạo lực có nguyên nhân xuất hiện ở đầu video và hậu quả ở cuối video, gradient truyền ngược từ khung hình cuối về khung hình đầu gần như bằng 0, khiến mối liên hệ nhân quả này không được mô hình ghi nhận.

Hiện tượng bùng nổ gradient tương đối dễ xử lý bằng kỹ thuật **cắt ngưỡng gradient (gradient clipping)** [11]. Ngược lại, hiện tượng suy giảm gradient đòi hỏi thay đổi ở cấp độ kiến trúc — và đó chính là động lực ra đời của LSTM.

---

### 2.3.3. Long Short-Term Memory (LSTM)

#### a) Ý tưởng cốt lõi: trạng thái tế bào

LSTM, đề xuất bởi Hochreiter và Schmidhuber [12], khắc phục vấn đề suy giảm gradient bằng cách bổ sung một đường truyền thông tin riêng biệt gọi là **trạng thái tế bào (cell state)** `C_t`. Trạng thái này hoạt động như một "băng chuyền" chạy xuyên suốt chuỗi thời gian, cho phép thông tin quan trọng đi qua nhiều bước mà gần như không bị biến đổi.

Luồng thông tin ra vào trạng thái tế bào được điều tiết bởi ba **cổng (gate)**. Mỗi cổng là một lớp sigmoid cho giá trị trong khoảng `[0, 1]`, đóng vai trò như một van điều tiết: giá trị 0 nghĩa là chặn hoàn toàn, giá trị 1 nghĩa là cho qua toàn bộ.

#### b) Công thức của các cổng

**Cổng quên (Forget gate)** — quyết định phần thông tin nào từ trạng thái tế bào trước cần loại bỏ:

> **(2.8)**  f_t = σ(W_f · [h_{t−1}, x_t] + b_f)

**Cổng vào (Input gate)** — quyết định phần thông tin mới nào được ghi vào trạng thái tế bào:

> **(2.9)**  i_t = σ(W_i · [h_{t−1}, x_t] + b_i)
>
> **(2.10)**  C̃_t = tanh(W_C · [h_{t−1}, x_t] + b_C)

**Cập nhật trạng thái tế bào:**

> **(2.11)**  C_t = f_t ⊙ C_{t−1} + i_t ⊙ C̃_t

**Cổng ra (Output gate)** — quyết định phần nào của trạng thái tế bào được xuất ra làm trạng thái ẩn:

> **(2.12)**  o_t = σ(W_o · [h_{t−1}, x_t] + b_o)
>
> **(2.13)**  h_t = o_t ⊙ tanh(C_t)

trong đó `σ` là hàm sigmoid, `⊙` là phép nhân theo từng phần tử (element-wise), và `[h_{t−1}, x_t]` là phép nối hai vector.

**[Hình 2.x]** *Sơ đồ cấu trúc một đơn vị LSTM với ba cổng và đường truyền cell state.*

#### c) Cơ chế khắc phục suy giảm gradient

So sánh công thức cập nhật của hai kiến trúc cho thấy rõ khác biệt mang tính quyết định. RNN cập nhật trạng thái ẩn bằng phép **nhân** với ma trận trọng số (công thức 2.5), dẫn tới phép nhân lặp trong biểu thức gradient (2.7). Ngược lại, LSTM cập nhật trạng thái tế bào bằng phép **cộng** (công thức 2.11). Lấy đạo hàm của (2.11):

> **(2.14)**  ∂C_t/∂C_{t−1} = f_t

Biểu thức (2.14) **không chứa ma trận trọng số** — gradient chỉ được nhân với giá trị của cổng quên `f_t`, vốn là đại lượng do mạng **tự học**. Khi mô hình xác định một thông tin là quan trọng và cần được duy trì, nó sẽ học giá trị `f_t ≈ 1`, khi đó gradient truyền qua bước thời gian đó gần như nguyên vẹn. Cơ chế này được gọi là **constant error carousel**, tạo ra một "đường cao tốc" cho gradient xuyên suốt chuỗi thời gian, cho phép LSTM học được các phụ thuộc dài hạn mà RNN nguyên bản không thể.

#### d) Biến thể GRU

Gated Recurrent Unit (GRU) [13] là biến thể rút gọn của LSTM, sử dụng hai cổng (cổng cập nhật và cổng đặt lại) thay vì ba, đồng thời gộp trạng thái tế bào và trạng thái ẩn làm một. GRU có số tham số ít hơn khoảng một phần ba và tốc độ huấn luyện nhanh hơn, trong khi cho hiệu năng tương đương LSTM trên các chuỗi có độ dài ngắn và trung bình. Với bài toán của đồ án — chuỗi chỉ gồm 16 khung hình — GRU là lựa chọn có ưu thế về chi phí tính toán.

#### e) Kiến trúc CNN–LSTM cho bài toán phân loại video

Trong bài toán phân loại video, CNN và LSTM thường được kết hợp theo kiến trúc nối tiếp, được biết đến với tên gọi Long-term Recurrent Convolutional Networks [14]: mỗi khung hình được CNN trích xuất thành một vector đặc trưng; chuỗi vector đặc trưng theo đúng thứ tự thời gian được đưa vào lớp LSTM; đầu ra của LSTM được đưa qua lớp phân loại cuối cùng.

Áp dụng vào bài toán phát hiện bạo lực, kiến trúc này có dạng:

```
16 khung hình → CNN (đóng băng) → chuỗi (16 × 1280) → LSTM → Dense → Sigmoid → Violence / Non-Violence
```

Điểm khác biệt cốt lõi so với phương pháp lấy trung bình đặc trưng là: LSTM **học cách tổng hợp** chuỗi đặc trưng theo thời gian, thay vì áp dụng một phép tổng hợp cố định và không có tham số. Do phần CNN vẫn được đóng băng, số tham số cần huấn luyện của lớp LSTM là tương đối nhỏ, khiến kiến trúc này vẫn khả thi trên môi trường tính toán hạn chế.

---

### 2.3.4. Một số kiến trúc mở rộng

Ngoài ba kiến trúc nền tảng trên, một số hướng tiếp cận khác cũng được sử dụng rộng rãi trong bài toán phân loại video và được đồ án đề cập ở phần hướng phát triển (Chương 5):

**Mạng tích chập ba chiều (3D-CNN).** Các kiến trúc như C3D [15] và I3D [16] mở rộng phép tích chập từ hai chiều không gian sang ba chiều (không gian + thời gian), học trực tiếp đặc trưng không gian – thời gian từ khối video thay vì xử lý từng khung hình rồi tổng hợp. Cách tiếp cận này cho hiệu năng cao hơn nhưng chi phí tính toán lớn hơn đáng kể, thường đòi hỏi GPU chuyên dụng.

**Mạng hai luồng (Two-Stream Network).** Kiến trúc đề xuất bởi Simonyan và Zisserman [17] sử dụng hai nhánh xử lý song song: một nhánh nhận ảnh RGB để khai thác thông tin ngoại hình, một nhánh nhận trường **Optical Flow** để khai thác thông tin chuyển động một cách tường minh. Kết quả hai nhánh được kết hợp ở giai đoạn cuối. Hướng tiếp cận này đặc biệt phù hợp với bài toán phát hiện bạo lực, vốn có đặc trưng là chuyển động nhanh, đột ngột và hỗn loạn.

**Video Transformer.** Các kiến trúc gần đây như TimeSformer [18] và Video Swin Transformer [19] áp dụng cơ chế tự chú ý (self-attention) lên chuỗi các mảnh ảnh không gian – thời gian, hiện đang đạt kết quả tốt nhất trên nhiều tập chuẩn. Ưu điểm so với LSTM là khả năng xử lý song song và mô hình hóa phụ thuộc xa hiệu quả hơn, song đòi hỏi lượng dữ liệu huấn luyện và tài nguyên tính toán rất lớn.

---

### 2.3.5. Vị trí của các thuật toán Deep Learning trong đồ án

#### a) Phương pháp được lựa chọn

Trong phạm vi đồ án, nhóm áp dụng **CNN ở vai trò bộ trích xuất đặc trưng** (mục 2.3.1), sử dụng MobileNetV2 tiền huấn luyện trên ImageNet với trọng số được đóng băng. Đặc trưng của 16 khung hình sau đó được tổng hợp thành một vector đại diện cho video bằng phép lấy trung bình (mean pooling), rồi đưa vào các mô hình học máy cổ điển ở mục 2.2 (SVM, Random Forest) để phân loại.

Việc lựa chọn hướng tiếp cận này nhằm ba mục đích: **thiết lập một baseline có kiểm soát** cho bài toán, làm mốc so sánh cho các cải tiến về sau; **cô lập ảnh hưởng của chất lượng đặc trưng** — do bộ phân loại phía sau không có khả năng tự học đặc trưng, mọi thay đổi về hiệu năng đều quy được về chất lượng biểu diễn đầu vào; và **đảm bảo khả năng triển khai trên môi trường không có GPU**, phù hợp với ràng buộc tài nguyên thực tế của đồ án.

#### b) Giới hạn lý thuyết của phép tổng hợp trung bình

Vector đặc trưng cấp video trong phương pháp hiện tại được tính bằng:

> **(2.15)**  v_video = (1/T) · Σ_{t=1}^{T} CNN(frame_t)

Do phép cộng có **tính giao hoán**, công thức (2.15) là một phép toán **bất biến với hoán vị (permutation-invariant)** trên trục thời gian. Cụ thể, với mọi hoán vị `π` của tập chỉ số `{1, 2, …, T}`:

> **(2.16)**  v_video(f₁, f₂, …, f_T) = v_video(f_{π(1)}, f_{π(2)}, …, f_{π(T)})

Hệ quả trực tiếp: một video và chính video đó khi **đảo ngược thứ tự khung hình** sẽ cho ra **hai vector đặc trưng hoàn toàn giống nhau**. Mô hình do đó về mặt nguyên tắc không thể phân biệt hai chuỗi hành động có cùng tập khung hình nhưng khác thứ tự — trong khi thứ tự chính là yếu tố mang thông tin nhân quả của hành vi.

Đây là một hạn chế **mang tính cấu trúc**, không thể khắc phục bằng cách tinh chỉnh siêu tham số hay tăng lượng dữ liệu huấn luyện. Kết quả này cũng phù hợp với các nghiên cứu trước đó về phân loại video, trong đó Yue-Hei Ng và cộng sự [20] đã chỉ ra rằng việc thay thế phép gộp đặc trưng đơn giản bằng LSTM mang lại cải thiện đáng kể trên các tập dữ liệu hành động.

#### c) Định hướng khắc phục

Từ phân tích trên, RNN và LSTM trình bày ở mục 2.3.2 và 2.3.3 chính là công cụ lý thuyết phù hợp để khắc phục hạn chế đã nêu: thay phép tổng hợp cố định (2.15) bằng một lớp hồi quy có khả năng học cách tổng hợp chuỗi đặc trưng theo thời gian. Đây là hướng cải tiến được đề xuất chi tiết ở Chương 5, cùng với việc bổ sung đặc trưng chuyển động (Optical Flow) và thử nghiệm các kiến trúc 3D-CNN đã giới thiệu ở mục 2.3.4.

---

## TÀI LIỆU THAM KHẢO CHO MỤC 2.3

> Nhóm gộp danh sách này vào mục Tài liệu tham khảo chung của báo cáo và đánh số lại cho thống nhất toàn văn.

[1] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.

[2] A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2012.

[3] V. Nair and G. E. Hinton, "Rectified Linear Units Improve Restricted Boltzmann Machines," in *Proceedings of the 27th International Conference on Machine Learning (ICML)*, 2010.

[4] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A Large-Scale Hierarchical Image Database," in *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2009.

[5] M. Lin, Q. Chen, and S. Yan, "Network In Network," in *International Conference on Learning Representations (ICLR)*, 2014.

[6] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks," in *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2018, pp. 4510–4520.

[7] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778.

[8] A. G. Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications," *arXiv preprint arXiv:1704.04861*, 2017.

[9] J. L. Elman, "Finding Structure in Time," *Cognitive Science*, vol. 14, no. 2, pp. 179–211, 1990.

[10] Y. Bengio, P. Simard, and P. Frasconi, "Learning Long-Term Dependencies with Gradient Descent is Difficult," *IEEE Transactions on Neural Networks*, vol. 5, no. 2, pp. 157–166, 1994.

[11] R. Pascanu, T. Mikolov, and Y. Bengio, "On the Difficulty of Training Recurrent Neural Networks," in *Proceedings of the 30th International Conference on Machine Learning (ICML)*, 2013.

[12] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.

[13] K. Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation," in *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2014.

[14] J. Donahue et al., "Long-Term Recurrent Convolutional Networks for Visual Recognition and Description," in *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2015, pp. 2625–2634.

[15] D. Tran, L. Bourdev, R. Fergus, L. Torresani, and M. Paluri, "Learning Spatiotemporal Features with 3D Convolutional Networks," in *IEEE International Conference on Computer Vision (ICCV)*, 2015, pp. 4489–4497.

[16] J. Carreira and A. Zisserman, "Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset," in *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017, pp. 6299–6308.

[17] K. Simonyan and A. Zisserman, "Two-Stream Convolutional Networks for Action Recognition in Videos," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2014.

[18] G. Bertasius, H. Wang, and L. Torresani, "Is Space-Time Attention All You Need for Video Understanding?," in *International Conference on Machine Learning (ICML)*, 2021.

[19] Z. Liu et al., "Video Swin Transformer," in *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022, pp. 3202–3211.

[20] J. Yue-Hei Ng et al., "Beyond Short Snippets: Deep Networks for Video Classification," in *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2015, pp. 4694–4702.

---

## PHỤ LỤC: DANH MỤC HÌNH CẦN CHÈN

| Vị trí | Nội dung hình | Gợi ý nguồn |
|---|---|---|
| Mục 2.3.1 (c) | Sơ đồ kiến trúc CNN tổng quát | Tự vẽ bằng draw.io — **không dùng ảnh AI sinh** |
| Mục 2.3.1 (f) | So sánh tích chập chuẩn vs depthwise separable | Vẽ lại theo Hình 2 trong [8], ghi rõ nguồn |
| Mục 2.3.2 (b) | RNN trải phẳng theo thời gian | Tự vẽ |
| Mục 2.3.3 (b) | Cấu trúc đơn vị LSTM với 3 cổng | Tự vẽ, có chú thích công thức (2.8)–(2.13) |
| Mục 2.3.5 (b) | Minh họa tính bất biến hoán vị: video xuôi và ngược cho cùng vector | Tự vẽ — **đây là hình đắt giá nhất của mục 2.3** |

**Lưu ý về hình ảnh:** mọi hình lấy từ nguồn khác phải ghi rõ nguồn ngay dưới chú thích hình (ví dụ: *"Nguồn: [8]"*). Hình tự vẽ không cần ghi nguồn. Tránh dùng ảnh sinh bằng AI vì dễ chứa lỗi ký hiệu và số liệu không kiểm chứng được.
