# ÔN TẬP BẢO VỆ — PHẦN 2.3: CÁC THUẬT TOÁN DEEP LEARNING

**Người phụ trách:** Trần Văn Hanh (B25CHHT092) — Nhóm 6, M25CQHT01
**Môn:** Thị giác Máy tính — GVHD: PGS.TS. Phạm Văn Cường
**Đề tài:** Phát hiện bạo lực trong video

---

# PHẦN 0. ⚠️ LỖI PHẢI SỬA NGAY TRONG PHẦN CỦA ANH

## 0.1. Lỗi chí mạng: sai tên môn học (mục 2.3.3, đoạn cuối)

Câu hiện tại trong báo cáo:

> "...nhằm phù hợp với mục tiêu **môn học Data Mining** (tập trung vào các thuật toán học máy cổ điển)..."

**Đây là môn Thị giác Máy tính, không phải Data Mining.** Câu này nằm ngay cuối mục 2.3.3 — phần anh trình bày. Nếu thầy đọc tới dòng này, câu hỏi tiếp theo gần như chắc chắn là *"Các em làm bài này cho môn nào?"* và toàn bộ độ tin cậy của báo cáo bị đặt dấu hỏi.

**Câu thay thế (dùng luôn):**

> "Trong phạm vi đồ án hiện tại, nhóm lựa chọn hướng tiếp cận đơn giản hơn — trích đặc trưng CNN rồi tổng hợp bằng trung bình cộng (mean pooling) và phân loại bằng SVM/Random Forest — nhằm thiết lập một **baseline có kiểm soát** cho bài toán, đồng thời phù hợp với giới hạn tài nguyên tính toán (chạy được trên CPU, không yêu cầu GPU). RNN và LSTM được trình bày ở đây như cơ sở lý thuyết để đối chiếu, đồng thời là hướng phát triển được đề xuất ở Chương 5 nhằm cải thiện khả năng nắm bắt thông tin thời gian mà cách tiếp cận hiện tại còn hạn chế."

Cách diễn đạt "baseline có kiểm soát" **mạnh hơn nhiều** so với "cho phù hợp môn học": nó biến một hạn chế thành một lựa chọn thiết kế có chủ đích.

## 0.2. Các lỗi khác cần lưu ý (không thuộc phần anh nhưng thầy sẽ hỏi cả nhóm)

| Lỗi | Vị trí | Mức |
|---|---|---|
| Tên file: `ThiGiacMayTinh_**Nhom2_FaceRecognition**.docx` — nội dung là Nhóm 6, Violence Detection | Tên file | 🔴 |
| Chương 4 vẫn còn placeholder `[...]`, chưa có số liệu thực nghiệm | 4.2, 4.3 | 🔴 |
| Không có mục Tài liệu tham khảo (mục lục có, thân bài không) | Cuối báo cáo | 🔴 |
| MSHV trên bìa bị vỡ dòng ("B25CHHT0 / 91") | Bìa | 🟢 |
| Mục 3.2.2 viết "flight, non - flight" (sai, phải là "Fight/NonFight") | 3.2.2 | 🟠 |

---

# PHẦN 1. BỨC TRANH TỔNG THỂ — 2.3 NẰM Ở ĐÂU?

## 1.1. Mạch lập luận toàn báo cáo

```
Chương 1: Bài toán là gì?
   → Phân loại video nhị phân: Violence / Non-Violence

Chương 2: Có những công cụ lý thuyết nào để giải?
   ├── 2.1  Bài toán phân loại video + thách thức
   │        (Nêu rõ: thông tin quan trọng nằm ở CHUYỂN ĐỘNG theo thời gian)
   ├── 2.2  Machine Learning cổ điển (SVM, Decision Tree, Random Forest)
   │        (Ưu: nhẹ, hiệu quả với dữ liệu ít. Nhược: KHÔNG tự học đặc trưng)
   └── 2.3  Deep Learning  ←←← PHẦN CỦA ANH
            ├── CNN  → giải quyết đặc trưng KHÔNG GIAN (spatial)
            ├── RNN  → giải quyết đặc trưng THỜI GIAN (temporal)
            └── LSTM → khắc phục điểm yếu của RNN với chuỗi dài

Chương 3: Nhóm chọn cách nào?
   → CNN (đóng băng) trích đặc trưng + mean pooling + SVM/RF phân loại

Chương 4: Kết quả ra sao?
Chương 5: Kết luận + hướng phát triển (LSTM, Optical Flow, 3D-CNN)
```

## 1.2. Vai trò của mục 2.3 trong mạch lập luận (RẤT QUAN TRỌNG)

Phần 2.3 của anh **không phải phần lý thuyết trang trí**. Nó giữ 3 vai trò then chốt:

**Vai trò 1 — Giải thích công cụ thực sự đang chạy trong hệ thống.**
Mục 2.3.1 (CNN) mô tả đúng thứ đang chạy: MobileNetV2 pretrained, `include_top=False`, Global Average Pooling, vector 1280 chiều. Đây là "trái tim" của pipeline. Nếu anh không giải thích được CNN, anh không giải thích được hệ thống.

**Vai trò 2 — Chứng minh nhóm HIỂU hạn chế của mình.**
Mục 2.3.2 và 2.3.3 (RNN/LSTM) tồn tại để nói: *"Chúng em biết mean pooling làm mất thông tin thời gian. Đây là công cụ đúng để giải quyết, và đây là lý do chúng em chưa dùng."* Không có phần này, hệ thống trông như được xây một cách ngây thơ.

**Vai trò 3 — Nối vào Chương 5 (Hướng phát triển).**
Hướng phát triển số 1 ở Chương 5 chính là "thay mean pooling bằng LSTM/GRU". Phần 2.3 của anh là nền lý thuyết cho đề xuất đó.

> **Câu chốt nếu thầy hỏi "Phần 2.3 để làm gì?":**
> "Thưa thầy, mục 2.3 có ba nhiệm vụ: một là giải thích CNN — công cụ đang thực sự chạy trong hệ thống của nhóm em ở vai trò trích xuất đặc trưng; hai là trình bày RNN/LSTM như công cụ lý thuyết đúng để xử lý thông tin thời gian mà cách tiếp cận hiện tại của nhóm em còn thiếu; ba là làm cơ sở cho hướng phát triển đề xuất ở Chương 5."

## 1.3. Pipeline thực tế — anh phải thuộc nằm lòng

```
Video (độ dài bất kỳ)
   │
   ├─[1] Frame Sampling: lấy đều 16 frame (np.linspace), resize 224×224, BGR→RGB
   │
   ├─[2] CNN Feature Extraction: MobileNetV2 (ImageNet, đóng băng)
   │      mỗi frame → vector 1280 chiều
   │      → được (16, 1280)
   │
   ├─[3] Feature Aggregation: mean pooling theo trục thời gian
   │      (16, 1280) → (1280,)   ←←← ĐÂY LÀ CHỖ MẤT THÔNG TIN THỜI GIAN
   │
   ├─[4] Phân loại: SVM (RBF kernel) hoặc Random Forest (200 cây)
   │
   └─[5] Kết quả: Violence / Non-Violence + confidence score
```

**Con số phải nhớ:** 16 frame · 224×224 · 1280 chiều · 200 cây · ngưỡng 0.5 · seed 42.

---

# PHẦN 2. CNN — CONVOLUTIONAL NEURAL NETWORK

## 2.1. Vấn đề: vì sao không dùng mạng nơ-ron thường (MLP) cho ảnh?

Ảnh 224×224×3 = **150.528 giá trị đầu vào**. Nếu nối fully-connected vào lớp ẩn 1000 nơ-ron:

```
Số tham số = 150.528 × 1.000 = 150.528.000 tham số  (chỉ riêng lớp đầu tiên!)
```

Ba vấn đề chí mạng:
1. **Quá nhiều tham số** → cần lượng dữ liệu khổng lồ, chắc chắn overfitting.
2. **Mất cấu trúc không gian** — flatten ảnh thành vector 1 chiều làm mất quan hệ "pixel này nằm cạnh pixel kia".
3. **Không bất biến dịch chuyển** — một khuôn mặt ở góc trái và cùng khuôn mặt đó ở góc phải bị coi là hai đầu vào hoàn toàn khác nhau.

## 2.2. Giải pháp của CNN: 3 ý tưởng cốt lõi

### (a) Kết nối cục bộ (Local connectivity)
Mỗi nơ-ron chỉ nhìn một vùng nhỏ của ảnh (ví dụ 3×3), thay vì toàn bộ ảnh. Hợp lý về mặt thị giác: để nhận ra một cạnh, ta chỉ cần nhìn vùng lân cận.

### (b) Chia sẻ trọng số (Parameter sharing)
**Cùng một bộ lọc** được trượt qua toàn bộ ảnh. Một filter phát hiện cạnh dọc thì phát hiện được cạnh dọc ở *mọi vị trí*.
→ Số tham số của 1 filter 3×3 trên ảnh RGB chỉ là `3×3×3 + 1 = 28` tham số (thay vì hàng trăm triệu).

### (c) Phân cấp đặc trưng (Hierarchical features)
```
Lớp nông  →  cạnh, góc, đốm màu
Lớp giữa  →  texture, hoa văn, bộ phận (mắt, bánh xe)
Lớp sâu   →  đối tượng hoàn chỉnh, ngữ nghĩa cấp cao (người, tư thế, hành động)
```

## 2.3. Phép tích chập (Convolution) — công thức

Với ảnh đầu vào `I` và kernel `K` kích thước `m×n`:

```
S(i,j) = (I * K)(i,j) = Σ_a Σ_b  I(i+a, j+b) · K(a,b)  +  b
```

Ví dụ cụ thể — kernel phát hiện cạnh dọc (Sobel):

```
K = [ -1  0  +1 ]
    [ -2  0  +2 ]
    [ -1  0  +1 ]
```
Vùng ảnh bên trái tối, bên phải sáng → tổng dương lớn → phát hiện cạnh dọc.
**Điểm mấu chốt:** trong CNN, các giá trị kernel này **không được thiết kế thủ công** mà được **học tự động** qua backpropagation. Đây chính là khác biệt căn bản với HOG/SIFT (đặc trưng thủ công) đã nêu ở mục 2.2.

### Kích thước đầu ra

```
H_out = (H_in − F + 2P) / S  +  1
```
`F` = kích thước kernel, `P` = padding, `S` = stride.

Ví dụ: `H_in=224, F=3, P=1, S=1` → `H_out = (224−3+2)/1 + 1 = 224` (giữ nguyên kích thước).

## 2.4. Các thành phần còn lại

### ReLU — hàm kích hoạt
```
ReLU(x) = max(0, x)
```
**Vì sao cần?** Nếu không có hàm phi tuyến, chồng nhiều lớp convolution vẫn chỉ tương đương **một** phép biến đổi tuyến tính → mạng sâu vô nghĩa.

**Vì sao ReLU mà không phải sigmoid/tanh?**
- Đạo hàm bằng 1 với x>0 → **không bị vanishing gradient** (sigmoid có đạo hàm tối đa 0.25, nhân qua nhiều lớp → tiêu biến).
- Tính toán cực rẻ (chỉ so sánh với 0).
- Tạo tính thưa (sparse): khoảng 50% nơ-ron xuất 0.

### Pooling
```
Max Pooling 2×2:   [1 3]  →  4
                   [2 4]
```
**Tác dụng:** (1) giảm kích thước feature map → giảm tính toán; (2) tạo **bất biến dịch chuyển cục bộ** — đối tượng dịch 1-2 pixel vẫn cho cùng kết quả; (3) mở rộng receptive field.

### Receptive Field (trường tiếp nhận) — khái niệm thầy hay hỏi
Là **vùng ảnh gốc** mà một nơ-ron ở lớp sâu "nhìn thấy".

```
Lớp 1 (3×3):  receptive field = 3×3
Lớp 2 (3×3):  receptive field = 5×5
Lớp 3 (3×3):  receptive field = 7×7
+ pooling → tăng nhanh hơn nữa
```
Ý nghĩa: nơ-ron ở lớp sâu nhìn được vùng rộng → mới "hiểu" được đối tượng lớn, ngữ cảnh toàn cục.

## 2.5. MobileNetV2 — mô hình nhóm dùng (PHẢI HIỂU KỸ)

Thầy chắc chắn hỏi: *"Tại sao chọn MobileNetV2?"*

### Depthwise Separable Convolution — bí quyết làm nhẹ mạng

Convolution chuẩn làm **2 việc cùng lúc**: lọc không gian + trộn các kênh. MobileNet **tách đôi**:

```
Bước 1 — Depthwise convolution:
   Mỗi kênh đầu vào có riêng 1 filter, KHÔNG trộn kênh
   Chi phí:  D_K² × M × D_F²

Bước 2 — Pointwise convolution (1×1):
   Dùng kernel 1×1 để trộn thông tin giữa các kênh
   Chi phí:  M × N × D_F²
```

So sánh với convolution chuẩn (`D_K² × M × N × D_F²`):

```
Tỉ lệ giảm =  1/N  +  1/D_K²
```
Với kernel 3×3 (`D_K=3`) và N lớn → **giảm khoảng 8–9 lần** số phép tính, độ chính xác chỉ giảm nhẹ.

→ **Đây chính là câu trả lời cho "vì sao chạy được trên CPU không cần GPU"** — luận điểm xuyên suốt báo cáo.

### Inverted Residual + Linear Bottleneck
- **Residual thường:** rộng → hẹp → rộng.
- **Inverted (MobileNetV2):** hẹp → **rộng** → hẹp. Mở rộng kênh ở giữa để depthwise conv có đủ không gian biểu diễn, rồi nén lại.
- **Linear bottleneck:** ở lớp nén cuối **không dùng ReLU**, vì ReLU trên không gian số chiều thấp làm mất mát thông tin không hồi phục được.

### Vì sao vector ra là 1280 chiều?
Đó là số kênh của feature map ở lớp convolution cuối cùng của MobileNetV2. Sau Global Average Pooling, mỗi kênh bị "ép" thành 1 số → vector 1280 chiều.

## 2.6. Transfer Learning — vì sao dùng được?

### Global Average Pooling (GAP) vs Flatten

```
Feature map cuối:  7 × 7 × 1280

Flatten  → 7×7×1280 = 62.720 chiều   (quá lớn, dễ overfit, phụ thuộc kích thước ảnh)
GAP      → lấy trung bình mỗi kênh 7×7 → 1280 chiều  ✓
```
GAP: ít tham số, chống overfitting, và **bất biến với kích thước ảnh đầu vào**.

### `include_top=False` nghĩa là gì?
Bỏ phần fully-connected phân loại 1000 lớp của ImageNet (chó, mèo, ô tô...) — nhóm không cần phân loại 1000 lớp đó, chỉ cần **phần trích xuất đặc trưng** phía dưới.

### ⭐ Câu hỏi khó thầy hay hỏi: "ImageNet là ảnh đồ vật, đề tài là bạo lực — sao dùng được?"

**Trả lời:**
"Thưa thầy, transfer learning hoạt động được vì các lớp CNN học đặc trưng **theo phân cấp**. Các lớp nông học những đặc trưng thị giác rất tổng quát — cạnh, góc, texture, gradient màu — những thứ này **chung cho mọi loại ảnh tự nhiên**, không riêng gì đồ vật ImageNet. Các lớp giữa học các bộ phận và cấu trúc như hình dáng người, tư thế chi thể. Chỉ có lớp phân loại cuối cùng mới thực sự đặc thù cho 1000 lớp của ImageNet — và đó chính là phần nhóm em đã loại bỏ bằng `include_top=False`.

Tuy nhiên em cũng xin nêu rõ đây **là một hạn chế thật**: vẫn tồn tại domain gap giữa ImageNet (ảnh tĩnh, chất lượng cao, vật thể ở trung tâm) và video giám sát (góc camera cao, độ phân giải thấp, nhiễu nén). Nếu pretrain trên **Kinetics-400** — bộ dữ liệu video hành động — thì đặc trưng sẽ phù hợp hơn nhiều vì nó đã học sẵn thông tin chuyển động. Đó là một hướng cải tiến nhóm em ghi nhận."

---

# PHẦN 3. RNN — RECURRENT NEURAL NETWORK

## 3.1. Vì sao cần RNN? — Giới hạn của CNN

CNN xử lý **từng ảnh độc lập**. Nhưng bạo lực là **một chuỗi hành động theo thời gian**.

**Ví dụ kinh điển để trả lời thầy:** Một frame chụp người giơ tay lên — đó là cú đấm, hay đang vẫy chào, hay đang với lấy đồ trên cao? **Không thể biết** nếu chỉ nhìn 1 frame. Phải xem frame trước và sau nó.

## 3.2. Công thức RNN

```
h_t = tanh( W_hh · h_{t−1}  +  W_xh · x_t  +  b_h )
y_t = W_hy · h_t + b_y
```

| Ký hiệu | Ý nghĩa |
|---|---|
| `x_t` | Đầu vào tại bước t (trong đề tài: vector CNN 1280 chiều của frame thứ t) |
| `h_t` | **Hidden state** — "trí nhớ" tóm tắt toàn bộ thông tin từ bước 1 đến t |
| `W_hh` | Ma trận trọng số hồi tiếp — **dùng chung cho mọi bước thời gian** |

**Điểm mấu chốt:** `h_t` phụ thuộc `h_{t−1}`, mà `h_{t−1}` phụ thuộc `h_{t−2}`... → tạo thành chuỗi phụ thuộc, giúp mạng "nhớ" quá khứ.

Sơ đồ trải phẳng theo thời gian:
```
x₁ → [RNN] → h₁ → [RNN] → h₂ → [RNN] → h₃ → ... → h₁₆ → phân loại
              ↑            ↑            ↑
             x₂           x₃           x₄
```

## 3.3. ⭐ Vanishing / Exploding Gradient — PHẢI GIẢI THÍCH ĐƯỢC

Đây là câu thầy **rất hay hỏi** vì báo cáo có nhắc.

### Nguyên nhân toán học

Khi lan truyền ngược qua thời gian (BPTT), gradient từ bước `t` về bước `k` phải nhân qua chuỗi đạo hàm:

```
∂h_t / ∂h_k  =  ∏(i=k+1 → t)  ∂h_i/∂h_{i−1}
             =  ∏  W_hhᵀ · diag(tanh'(·))
```

Đây là phép **nhân lặp lại cùng một ma trận `W_hh`** khoảng `(t−k)` lần. Gọi `λ` là trị riêng lớn nhất của `W_hh`:

```
λ < 1  →  λⁿ → 0    ⇒  VANISHING GRADIENT (gradient tiêu biến)
λ > 1  →  λⁿ → ∞    ⇒  EXPLODING GRADIENT (gradient bùng nổ)
```

Thêm nữa: `tanh'(x) ≤ 1` (tối đa bằng 1 tại x=0), nên nhân thêm nhiều lần nữa càng làm gradient co lại.

### Hệ quả thực tế
- **Vanishing:** mạng **không học được phụ thuộc xa**. Frame 1 và frame 16 có liên quan nhưng gradient từ frame 16 về frame 1 gần như bằng 0 → trọng số không được cập nhật theo mối liên hệ đó.
- **Exploding:** loss nhảy vọt thành NaN, huấn luyện sụp đổ. (Dễ xử lý hơn — chỉ cần **gradient clipping**, cắt ngưỡng gradient.)

> **Cách nói ngắn gọn với thầy:**
> "Vì gradient phải nhân lặp lại cùng một ma trận trọng số qua từng bước thời gian, nếu trị riêng của ma trận đó nhỏ hơn 1 thì sau nhiều bước gradient tiến về 0 — mạng không học được mối liên hệ giữa các frame cách xa nhau. Đây chính là động lực ra đời của LSTM."

---

# PHẦN 4. LSTM — LONG SHORT-TERM MEMORY

## 4.1. Ý tưởng cốt lõi

LSTM (Hochreiter & Schmidhuber, 1997) thêm một **đường truyền thông tin riêng** gọi là **cell state `C_t`** — hoạt động như một "băng chuyền" chạy xuyên suốt chuỗi, thông tin có thể đi qua **gần như nguyên vẹn**.

Ba **cổng (gate)** điều tiết thông tin ra vào băng chuyền này. Mỗi cổng là một lớp sigmoid xuất giá trị trong `[0,1]`:
- `0` = đóng hoàn toàn (chặn hết)
- `1` = mở hoàn toàn (cho qua hết)

## 4.2. Công thức đầy đủ (nên thuộc)

```
① Forget gate  — quên gì từ quá khứ?
   f_t = σ( W_f · [h_{t−1}, x_t] + b_f )

② Input gate   — thêm thông tin mới nào?
   i_t = σ( W_i · [h_{t−1}, x_t] + b_i )
   C̃_t = tanh( W_C · [h_{t−1}, x_t] + b_C )      ← ứng viên thông tin mới

③ Cập nhật cell state  ←←← DÒNG QUAN TRỌNG NHẤT
   C_t = f_t ⊙ C_{t−1}  +  i_t ⊙ C̃_t

④ Output gate  — xuất gì ra ngoài?
   o_t = σ( W_o · [h_{t−1}, x_t] + b_o )
   h_t = o_t ⊙ tanh(C_t)
```

(`σ` = sigmoid, `⊙` = nhân từng phần tử — element-wise)

## 4.3. ⭐ Vì sao LSTM khắc phục được vanishing gradient?

**Đây là câu hỏi hay nhất thầy có thể hỏi về LSTM. Trả lời được câu này = nắm chắc bản chất.**

So sánh hai công thức cập nhật:

```
RNN :  h_t = tanh(W · h_{t−1} + ...)     → gradient NHÂN với W mỗi bước
LSTM:  C_t = f_t ⊙ C_{t−1} + i_t ⊙ C̃_t   → gradient có đường CỘNG
```

Đạo hàm của cell state:
```
∂C_t / ∂C_{t−1}  =  f_t
```

**Không có phép nhân ma trận trọng số ở đây!** Chỉ là nhân với `f_t` — giá trị do mạng **tự học**. Nếu mạng thấy thông tin quan trọng, nó học `f_t ≈ 1`, khi đó:

```
∂C_t/∂C_{t−1} ≈ 1  →  gradient đi qua nguyên vẹn, không tiêu biến
```

Cấu trúc này gọi là **"constant error carousel"** hay **"gradient highway"** — đường cao tốc cho gradient.

> **Cách nói với thầy:**
> "Thưa thầy, khác biệt nằm ở chỗ RNN cập nhật trạng thái bằng phép **nhân** với ma trận trọng số, nên gradient bị nhân lặp lại và tiêu biến theo hàm mũ. LSTM cập nhật cell state bằng phép **cộng**: `C_t = f_t·C_{t−1} + i_t·C̃_t`. Đạo hàm `∂C_t/∂C_{t−1}` chỉ bằng `f_t` — và vì `f_t` là giá trị mạng tự học, nếu thông tin quan trọng mạng sẽ học `f_t` xấp xỉ 1, gradient đi qua gần như nguyên vẹn. Đó gọi là cơ chế constant error carousel."

## 4.4. Ví dụ trực quan trong bài toán bạo lực

```
Frame 1-3:   hai người đứng gần nhau      → input gate mở: ghi nhận "2 người, khoảng cách gần"
Frame 4-8:   một người vung tay nhanh     → input gate mở mạnh: "chuyển động nhanh, biên độ lớn"
Frame 9-12:  background thay đổi (xe chạy qua) → forget gate đóng bớt: bỏ nhiễu không liên quan
Frame 13-16: người thứ hai ngã            → kết hợp với thông tin đã giữ từ frame 4-8
                                          → cell state giữ được chuỗi nhân-quả "vung tay → ngã"
                                          → kết luận: VIOLENCE
```
Mean pooling **không làm được điều này** vì nó cộng tất cả rồi chia đều — mất hoàn toàn thứ tự nhân quả.

## 4.5. GRU — biến thể rút gọn (thầy có thể hỏi so sánh)

| | LSTM | GRU |
|---|---|---|
| Số cổng | 3 (forget, input, output) | 2 (reset, update) |
| Cell state riêng | Có (`C_t` tách khỏi `h_t`) | Không (gộp làm một) |
| Số tham số | Nhiều hơn ~33% | Ít hơn |
| Tốc độ | Chậm hơn | Nhanh hơn |
| Hiệu năng | Tốt hơn với chuỗi rất dài | Tương đương với chuỗi ngắn/vừa |

**Kết luận thực tế:** với video 16 frame (chuỗi ngắn), GRU thường cho kết quả tương đương LSTM nhưng nhanh hơn. Chương 5 của báo cáo đề xuất cả hai là hợp lý.

---

# PHẦN 5. KẾT NỐI 3 THUẬT TOÁN VỚI ĐỀ TÀI

## 5.1. Bảng phân vai

| Thuật toán | Giải quyết | Trong đề tài |
|---|---|---|
| **CNN** | Đặc trưng **không gian** (spatial) — trong 1 frame có gì | ✅ **Đang dùng** (MobileNetV2 đóng băng, 1280-d) |
| **RNN** | Đặc trưng **thời gian** (temporal) — các frame liên hệ ra sao | ❌ Chưa dùng — lý thuyết đối chiếu |
| **LSTM** | Thời gian + phụ thuộc **dài hạn** | ❌ Chưa dùng — đề xuất ở Chương 5 |

## 5.2. ⭐ Vì sao mean pooling làm mất thông tin thời gian? (CHỨNG MINH TOÁN HỌC)

Đây là **luận điểm quan trọng nhất** của toàn bộ phần 2.3. Phải chứng minh được, không chỉ nói suông.

```
v_video = (1/T) · Σ(t=1→T) CNN(frame_t)
```

Phép tổng `Σ` có **tính giao hoán** — đổi thứ tự các số hạng không đổi kết quả:

```
mean(f₁, f₂, ..., f₁₆)  ==  mean(f₁₆, f₁₅, ..., f₁)
```

**Hệ quả:** một video **chiếu xuôi** và chính video đó **chiếu ngược** cho ra **vector đặc trưng giống hệt nhau**.

Ngôn ngữ toán học: mean pooling là phép toán **bất biến với hoán vị (permutation-invariant)** trên trục thời gian.

**Ví dụ đắt giá để nói với thầy:**
- Video A: người giơ tay lên → hạ tay xuống đấm (bạo lực)
- Video B: chiếu ngược video A

Hai video này về mặt ngữ nghĩa **khác nhau**, nhưng mean pooling cho **cùng một vector** → mô hình **không thể** phân biệt.

## 5.3. Nếu thay mean pooling bằng LSTM thì kiến trúc thế nào?

```
HIỆN TẠI:
   16 frame → CNN → (16, 1280) → mean → (1280,) → SVM → nhãn

NẾU DÙNG LSTM (CNN-LSTM):
   16 frame → CNN → (16, 1280) → LSTM(64) → (64,) → Dense → sigmoid → nhãn
                     ↑ giữ nguyên thứ tự    ↑ học cách tổng hợp thay vì cố định
```

**Ưu điểm:** LSTM **học** cách tổng hợp (có trọng số theo thời gian, có nhớ) thay vì trung bình cố định.
**Chi phí:** phải huấn luyện thêm, cần nhiều dữ liệu hơn, không dùng được SVM/RF nữa.

**Lưu ý quan trọng:** vì CNN vẫn đóng băng, phần LSTM này rất nhẹ (chỉ vài chục nghìn tham số) → **vẫn train được trên CPU trong vài phút**. Đây là điểm mạnh khi trả lời thầy: cải tiến này khả thi ngay, không cần GPU.

## 5.4. So sánh 3 hướng xử lý thông tin thời gian

| Hướng | Cách làm | Ưu | Nhược |
|---|---|---|---|
| **Mean pooling** (hiện tại) | Trung bình đặc trưng | Đơn giản, rẻ, dùng được ML cổ điển | Mất hoàn toàn thứ tự thời gian |
| **CNN + LSTM** | CNN từng frame → LSTM chuỗi | Học được thứ tự, vẫn nhẹ nếu đóng băng CNN | Phải huấn luyện, cần nhiều dữ liệu hơn |
| **3D-CNN** (C3D, I3D) | Convolution 3 chiều trên khối video | Học đồng thời không gian + thời gian, mạnh nhất | Rất tốn tính toán, cần GPU |
| **Optical Flow** | Tính vector chuyển động giữa 2 frame | Mã hóa chuyển động tường minh | Tốn thời gian tính flow |

---

# PHẦN 6. NGÂN HÀNG CÂU HỎI + TRẢ LỜI MẪU

## A. Câu hỏi về CNN

**1. CNN khác mạng nơ-ron thường (MLP) ở điểm nào?**
> Ba điểm: (1) **kết nối cục bộ** — mỗi nơ-ron chỉ nhìn một vùng nhỏ thay vì toàn ảnh; (2) **chia sẻ trọng số** — cùng một filter trượt khắp ảnh, giảm tham số từ hàng trăm triệu xuống vài chục; (3) **giữ được cấu trúc không gian** 2D thay vì flatten thành vector làm mất quan hệ lân cận giữa các pixel.

**2. Convolution làm gì? Viết công thức.**
> `S(i,j) = ΣΣ I(i+a, j+b)·K(a,b) + b`. Kernel trượt qua ảnh, tại mỗi vị trí tính tổng có trọng số của vùng lân cận. Kernel được học tự động qua backpropagation, không thiết kế thủ công như HOG/SIFT.

**3. Vì sao dùng ReLU mà không dùng sigmoid?**
> ReLU có đạo hàm bằng 1 khi x>0 nên không gây vanishing gradient, trong khi sigmoid có đạo hàm tối đa chỉ 0.25 — nhân qua nhiều lớp thì gradient tiêu biến. ReLU cũng tính toán rẻ hơn nhiều và tạo tính thưa cho mạng.

**4. Pooling để làm gì? Nếu bỏ pooling thì sao?**
> Pooling giảm kích thước feature map (giảm tính toán), tạo bất biến dịch chuyển cục bộ, và mở rộng receptive field. Nếu bỏ, mạng vẫn chạy được nhưng tốn tính toán hơn nhiều và nhạy cảm hơn với dịch chuyển nhỏ. Một số kiến trúc hiện đại thay pooling bằng convolution stride=2.

**5. Receptive field là gì? Vì sao quan trọng?**
> Là vùng ảnh gốc mà một nơ-ron ở lớp sâu "nhìn thấy". Chồng nhiều lớp 3×3 làm receptive field tăng dần (3→5→7...), cộng thêm pooling thì tăng nhanh hơn. Quan trọng vì nơ-ron phải nhìn đủ rộng mới nhận diện được đối tượng lớn và ngữ cảnh — ví dụ để biết "hai người đang đánh nhau" phải nhìn được cả hai người.

**6. Vì sao chọn MobileNetV2 mà không phải ResNet50?**
> MobileNetV2 dùng depthwise separable convolution, tách convolution chuẩn thành depthwise (lọc không gian) và pointwise 1×1 (trộn kênh), giảm khoảng 8–9 lần số phép tính. Điều này cho phép hệ thống chạy trên CPU không cần GPU — đúng mục tiêu triển khai của nhóm em. Code có hỗ trợ sẵn ResNet50 để so sánh, và đây là một ablation nhóm em đề xuất ở Chương 5.

**7. Depthwise separable convolution là gì?**
> Tách convolution chuẩn (vốn làm 2 việc: lọc không gian + trộn kênh) thành 2 bước riêng: depthwise conv — mỗi kênh 1 filter riêng, không trộn kênh; rồi pointwise conv 1×1 — trộn thông tin giữa các kênh. Tỉ lệ giảm chi phí là `1/N + 1/D_K²`, với kernel 3×3 thì giảm khoảng 8–9 lần.

**8. `include_top=False` nghĩa là gì?**
> Loại bỏ phần fully-connected phân loại 1000 lớp của ImageNet, chỉ giữ phần trích xuất đặc trưng. Nhóm em không cần phân loại chó/mèo/ô tô, chỉ cần vector đặc trưng để đưa vào SVM.

**9. Vì sao vector là 1280 chiều?**
> Đó là số kênh của feature map ở lớp convolution cuối cùng của MobileNetV2. Sau Global Average Pooling, mỗi kênh được lấy trung bình thành 1 số, cho ra vector 1280 chiều.

**10. Global Average Pooling khác Flatten thế nào?**
> Flatten trải phẳng 7×7×1280 thành 62.720 chiều — quá lớn, dễ overfit và phụ thuộc kích thước ảnh. GAP lấy trung bình mỗi kênh 7×7 → chỉ 1280 chiều, ít tham số hơn, chống overfitting, và bất biến với kích thước ảnh đầu vào.

**11. ImageNet là ảnh đồ vật, sao dùng cho bài toán bạo lực được?**
> *(Xem trả lời đầy đủ ở mục 2.6 — nhấn mạnh: đặc trưng phân cấp, lớp nông học cạnh/texture chung cho mọi ảnh; thừa nhận domain gap; đề xuất pretrain Kinetics-400.)*

**12. Nhóm có fine-tune CNN không? Vì sao không?**
> Không, CNN được đóng băng hoàn toàn, chỉ dùng làm feature extractor. Lý do: tập dữ liệu chỉ khoảng 1600 video huấn luyện, trong khi MobileNetV2 có vài triệu tham số — fine-tune toàn bộ có nguy cơ overfitting cao. Ngoài ra fine-tune cần GPU, không phù hợp mục tiêu chạy trên CPU của nhóm em.

## B. Câu hỏi về RNN

**13. RNN khác CNN ở điểm nào?**
> CNN xử lý từng ảnh độc lập, không có khái niệm thứ tự. RNN có hidden state truyền qua từng bước thời gian, cho phép thông tin từ frame trước ảnh hưởng đến việc xử lý frame sau — tức là có "trí nhớ".

**14. Viết công thức RNN và giải thích từng thành phần.**
> `h_t = tanh(W_hh·h_{t−1} + W_xh·x_t + b)`. `x_t` là đầu vào bước t (ở đây là vector CNN 1280 chiều của frame t), `h_t` là hidden state tóm tắt thông tin từ đầu chuỗi đến bước t, `W_hh` là ma trận hồi tiếp dùng chung cho mọi bước.

**15. Vanishing gradient là gì? Giải thích nguyên nhân toán học.**
> *(Xem mục 3.3 — nhấn mạnh: nhân lặp `W_hh` qua BPTT, trị riêng λ<1 → λⁿ→0, cộng thêm tanh'≤1.)*

**16. Exploding gradient xử lý thế nào?**
> Dùng gradient clipping — cắt ngưỡng chuẩn của gradient, nếu vượt ngưỡng thì scale xuống. Đây là kỹ thuật đơn giản và hiệu quả, khác với vanishing gradient vốn cần thay đổi kiến trúc (LSTM).

**17. Vì sao RNN phù hợp cho video?**
> Vì video bản chất là chuỗi frame có thứ tự thời gian. Hành vi bạo lực thể hiện qua trình tự chuyển động — một cú đấm là chuỗi các frame liên tiếp, không thể xác định từ một frame đơn lẻ. RNN mô hình hóa được mối quan hệ theo thời gian đó.

## C. Câu hỏi về LSTM

**18. LSTM có mấy cổng? Chức năng từng cổng?**
> Ba cổng: **Forget gate** quyết định bỏ thông tin nào khỏi cell state cũ; **Input gate** quyết định thêm thông tin mới nào vào; **Output gate** quyết định phần nào của cell state được xuất ra làm hidden state.

**19. ⭐ Vì sao LSTM khắc phục được vanishing gradient?**
> *(Câu quan trọng nhất — xem mục 4.3. Chốt: RNN cập nhật bằng phép NHÂN ma trận, LSTM cập nhật cell state bằng phép CỘNG; `∂C_t/∂C_{t−1} = f_t` do mạng tự học, nếu ≈1 thì gradient đi qua nguyên vẹn — constant error carousel.)*

**20. Cell state khác hidden state thế nào?**
> Cell state `C_t` là "băng chuyền" chạy xuyên suốt chuỗi, mang thông tin dài hạn, ít bị biến đổi. Hidden state `h_t` là đầu ra tại mỗi bước, được lọc từ cell state qua output gate: `h_t = o_t ⊙ tanh(C_t)`.

**21. Viết công thức cập nhật cell state và giải thích ý nghĩa.**
> `C_t = f_t ⊙ C_{t−1} + i_t ⊙ C̃_t`. Số hạng đầu: giữ lại bao nhiêu phần của quá khứ (do forget gate quyết định). Số hạng sau: thêm vào bao nhiêu thông tin mới (do input gate quyết định). Phép cộng này chính là chìa khóa giải quyết vanishing gradient.

**22. LSTM và GRU khác nhau thế nào? Nên dùng cái nào?**
> GRU chỉ có 2 cổng (reset, update), gộp cell state và hidden state làm một, nên ít tham số hơn ~33% và nhanh hơn. Với chuỗi ngắn như 16 frame trong đề tài, hai mô hình cho kết quả tương đương nên GRU có lợi thế về tốc độ. LSTM ưu thế hơn với chuỗi rất dài.

**23. Nếu dùng CNN-LSTM, kiến trúc cụ thể ra sao?**
> *(Xem mục 5.3 — vẽ được sơ đồ, nêu được: giữ nguyên CNN đóng băng, bỏ mean pooling, đưa chuỗi (16,1280) vào LSTM 64 units, rồi Dense + sigmoid. Nhấn mạnh vẫn train được trên CPU vì CNN đóng băng.)*

**24. Bidirectional LSTM là gì? Có lợi gì cho bài toán này?**
> BiLSTM chạy hai LSTM song song — một xuôi thời gian, một ngược thời gian — rồi ghép kết quả. Với video đã quay xong (offline, không phải real-time), ta biết trước toàn bộ chuỗi nên dùng được thông tin từ cả tương lai. Ví dụ frame giữa video sẽ được diễn giải chính xác hơn khi biết chuyện gì xảy ra sau đó.

## D. Câu hỏi nối 2.3 với đề tài (KHÓ NHẤT — hay bị hỏi nhất)

**25. ⭐⭐ Các em viết cả RNN và LSTM nhưng code không dùng. Vì sao?**
> *(Câu bẫy — trả lời trung thực, không né tránh)*
> "Thưa thầy, đúng là hệ thống hiện tại chưa dùng RNN/LSTM. Nhóm em trình bày hai thuật toán này ở mục 2.3 với hai mục đích rõ ràng.
> Thứ nhất, để chỉ ra **chính xác hạn chế** của cách tiếp cận hiện tại: mean pooling là phép toán bất biến với hoán vị, nên về mặt toán học nó không thể phân biệt được thứ tự các frame. RNN/LSTM là công cụ đúng để giải quyết vấn đề này.
> Thứ hai, đây là **cơ sở lý thuyết cho hướng phát triển** nhóm em đề xuất ở Chương 5 — thay mean pooling bằng LSTM/GRU.
> Nhóm em chọn baseline đơn giản trước để có một mốc so sánh có kiểm soát, và vì ràng buộc tài nguyên (chạy trên CPU). Em xin nhận đây là hạn chế của đồ án."

**26. ⭐⭐ Mean pooling mất thông tin gì? Chứng minh.**
> *(Câu chí mạng — xem mục 5.2. Phải nói được: phép cộng có tính giao hoán → video chiếu xuôi và chiếu ngược cho cùng một vector → bất biến hoán vị.)*

**27. Vậy tại sao mô hình vẫn phân loại được (nếu kết quả tốt)?**
> Vì vẫn còn manh mối **không gian** mà CNN bắt được: tư thế người, mật độ người trong khung hình, độ mờ do chuyển động nhanh (motion blur), bối cảnh. Tuy nhiên đây là những manh mối gián tiếp và yếu — đó là lý do dataset RWF-2000 được thiết kế để hai lớp có bối cảnh tương đồng, nhằm làm lộ rõ giới hạn của phương pháp chỉ dùng đặc trưng không gian.

**28. Nếu chỉ được cải tiến 1 điều, các em chọn gì?**
> Thay mean pooling bằng LSTM. Lý do: đây là điểm nghẽn lý thuyết rõ ràng nhất đã chứng minh được ở trên, chi phí cải tiến thấp nhất vì CNN vẫn đóng băng nên LSTM chỉ có vài chục nghìn tham số — train được trên CPU trong vài phút, và tác động kỳ vọng lớn nhất.

**29. 3D-CNN so với CNN+LSTM, cái nào tốt hơn?**
> 3D-CNN (C3D, I3D) học đồng thời đặc trưng không gian và thời gian ngay từ khối video thô nên thường mạnh hơn, nhưng chi phí tính toán cao hơn nhiều, cần GPU. CNN+LSTM tách rời hai giai đoạn nên nhẹ hơn và tận dụng được pretrained 2D-CNN có sẵn. Với ràng buộc CPU của nhóm em thì CNN+LSTM khả thi hơn.

**30. Optical Flow là gì? Vì sao nó giúp bài toán này?**
> Optical Flow là trường vector mô tả chuyển động của từng pixel giữa hai frame liên tiếp. Nó **mã hóa chuyển động một cách tường minh** — đúng thứ mà đặc trưng ngoại hình từ CNN không có. Bạo lực đặc trưng bởi chuyển động nhanh, đột ngột, hỗn loạn — những đặc điểm này hiện rõ trong optical flow. Đây là ý tưởng nền của kiến trúc Two-Stream Network.

**31. Vì sao lấy 16 frame? Sao không nhiều/ít hơn?**
> 16 là lựa chọn theo thông lệ, cân bằng giữa lượng thông tin và chi phí tính toán. Nhóm em nhận thấy đây là con số cần kiểm chứng bằng ablation study (thử 8/16/32/64) — đó là một thí nghiệm nhóm em đề xuất bổ sung.

**32. Uniform sampling có bỏ sót hành vi bạo lực ngắn không?**
> Có nguy cơ. Nếu hành vi chỉ diễn ra trong 0.5 giây của video dài, lấy đều 16 frame có thể bỏ sót. Với RWF-2000 clip chỉ 5 giây nên rủi ro thấp hơn. Hướng khắc phục là dense sampling hoặc lấy mẫu có hướng dẫn bởi cường độ chuyển động — báo cáo đã nêu hạn chế này ở mục 3.3.2.

## E. Câu hỏi mở rộng (thầy hỏi để đánh giá độ sâu)

**33. Transformer có dùng được cho video không?**
> Có — Video Transformer như TimeSformer, Video Swin Transformer áp dụng self-attention lên chuỗi patch không gian-thời gian, hiện đạt SOTA trên các benchmark lớn. Ưu điểm so với LSTM là xử lý song song được (LSTM phải tuần tự) và bắt được phụ thuộc xa tốt hơn. Nhược điểm là cần rất nhiều dữ liệu và tài nguyên tính toán.

**34. Attention khác LSTM thế nào?**
> LSTM nén toàn bộ quá khứ vào một hidden state có kích thước cố định, xử lý tuần tự. Attention cho phép mỗi bước **nhìn trực tiếp** vào mọi bước khác với trọng số học được, không qua trung gian nén — nên không bị nghẽn thông tin và song song hóa được.

**35. Batch Normalization là gì? MobileNetV2 có dùng không?**
> BatchNorm chuẩn hóa đầu ra mỗi lớp về trung bình 0, phương sai 1 theo từng batch, giúp huấn luyện ổn định và nhanh hơn. MobileNetV2 có dùng BatchNorm sau mỗi convolution. Lưu ý khi dùng làm feature extractor đóng băng thì BatchNorm phải ở chế độ inference (dùng thống kê đã học, không cập nhật).

**36. Dropout là gì? Có dùng trong đề tài không?**
> Dropout ngẫu nhiên tắt một tỉ lệ nơ-ron khi huấn luyện để chống overfitting. Đề tài hiện tại không dùng vì CNN đã đóng băng (không huấn luyện) và SVM/RF không có cơ chế dropout. Nếu bổ sung LSTM head thì nên thêm dropout.

**37. Vì sao không train CNN từ đầu (from scratch)?**
> Cần lượng dữ liệu rất lớn (ImageNet có 1.2 triệu ảnh) và tài nguyên GPU lớn. Với 1600 video huấn luyện, train từ đầu chắc chắn overfitting nặng. Transfer learning tận dụng đặc trưng thị giác tổng quát đã học sẵn là lựa chọn đúng cho quy mô dữ liệu này.

**38. Nếu dữ liệu mất cân bằng (ít video bạo lực) thì xử lý sao?**
> Có mấy hướng: class weighting (tăng trọng số lớp thiểu số trong hàm mất mát), oversampling/SMOTE, hoặc điều chỉnh ngưỡng quyết định. Quan trọng là phải đổi chỉ số đánh giá — dùng F1, Precision-Recall curve, Average Precision thay vì chỉ Accuracy, vì Accuracy vô nghĩa khi mất cân bằng nặng. RWF-2000 cân bằng 1:1 nên đề tài chưa gặp vấn đề này, nhưng thực tế triển khai tỉ lệ có thể là 1:1000.

**39. Overfitting trong đề tài này biểu hiện thế nào? Cách phát hiện?**
> Biểu hiện: accuracy trên tập train rất cao nhưng trên tập test thấp. Phát hiện bằng cách so sánh chỉ số hai tập — khoảng cách lớn là dấu hiệu. Với 1600 mẫu mà vector đặc trưng 1280 chiều thì tỉ lệ chiều/mẫu khá cao, rủi ro overfitting thực sự tồn tại. Giảm bằng: augmentation, giảm C của SVM, giới hạn max_depth của Random Forest, hoặc PCA giảm chiều.

**40. Nếu thầy đưa một video mới hoàn toàn khác bối cảnh (ví dụ camera Việt Nam), mô hình có chạy đúng không?**
> Khả năng giảm hiệu năng là cao, vì RWF-2000 thu thập chủ yếu từ nguồn nước ngoài, có độ lệch về bối cảnh, góc camera, điều kiện ánh sáng. Đây gọi là domain shift. Cách kiểm chứng là thí nghiệm cross-dataset — train trên RWF-2000, test trên bộ khác như RLVS — và cách khắc phục là fine-tune trên dữ liệu đích hoặc dùng domain adaptation.

---

# PHẦN 7. CÂU BẪY & CHIẾN THUẬT TRẢ LỜI

## 7.1. Ba câu bẫy nguy hiểm nhất

**Bẫy 1: "Em viết LSTM ở đây, chỉ cho thầy chỗ nào trong code."**
→ **KHÔNG được nói dối.** Trả lời: "Thưa thầy, hệ thống hiện tại chưa hiện thực LSTM. Mục 2.3.3 trình bày LSTM như cơ sở lý thuyết để đối chiếu và làm nền cho hướng phát triển ở Chương 5. Cách tiếp cận hiện tại của nhóm em dừng ở mean pooling, và em đã nêu rõ đây là hạn chế."

**Bẫy 2: "Vậy phần 2.3 của em có ý nghĩa gì nếu không dùng?"**
→ "Thưa thầy, mục 2.3 giải thích CNN — thứ đang thực sự chạy trong hệ thống, và chỉ ra bằng lập luận toán học tại sao mean pooling không đủ, từ đó xác định RNN/LSTM là hướng khắc phục. Em cho rằng việc hiểu và chỉ ra được giới hạn của phương pháp mình chọn cũng quan trọng như việc triển khai nó."

**Bẫy 3: "Chứng minh cho thầy mean pooling mất thông tin thời gian."**
→ Viết ngay lên bảng: `mean(f₁,...,f₁₆) = mean(f₁₆,...,f₁)` vì phép cộng giao hoán → video xuôi và ngược cho cùng vector → bất biến hoán vị.

## 7.2. Nguyên tắc trả lời

| Nên | Không nên |
|---|---|
| Thừa nhận hạn chế thẳng thắn | Nói "đề tài không có hạn chế đáng kể" |
| "Em chưa nắm chắc phần này, em xin phép tìm hiểu thêm" | Bịa số liệu hoặc bịa kiến thức |
| Đưa công thức cụ thể khi giải thích | Nói chung chung "nó học đặc trưng" |
| Nối lý thuyết về đúng đề tài | Trả lời lý thuyết suông không liên hệ |

## 7.3. Chuẩn bị vật lý
- Giấy nháp sẵn để **vẽ** khi giải thích (sơ đồ pipeline, cấu trúc LSTM).
- Thuộc 3 công thức: convolution, RNN recurrence, LSTM cell state update.
- Thuộc các con số: 16 frame, 224×224, 1280 chiều, 200 cây, ngưỡng 0.5.

---

# PHẦN 8. CHEAT SHEET — CÔNG THỨC PHẢI THUỘC

```
■ CONVOLUTION
   S(i,j) = ΣΣ I(i+a, j+b) · K(a,b) + b
   Kích thước ra:  H_out = (H_in − F + 2P)/S + 1

■ ReLU
   ReLU(x) = max(0, x)

■ RNN
   h_t = tanh( W_hh·h_{t−1} + W_xh·x_t + b )

   Vanishing:  ∂h_t/∂h_k = ∏ W_hhᵀ·diag(tanh')  →  λ<1 ⇒ λⁿ→0

■ LSTM
   f_t = σ( W_f·[h_{t−1}, x_t] + b_f )        (forget)
   i_t = σ( W_i·[h_{t−1}, x_t] + b_i )        (input)
   C̃_t = tanh( W_C·[h_{t−1}, x_t] + b_C )     (candidate)
   C_t = f_t ⊙ C_{t−1} + i_t ⊙ C̃_t          ★ KEY: phép CỘNG
   o_t = σ( W_o·[h_{t−1}, x_t] + b_o )        (output)
   h_t = o_t ⊙ tanh(C_t)

   Vì sao hết vanishing:  ∂C_t/∂C_{t−1} = f_t  ≈ 1  (không nhân ma trận W)

■ DEPTHWISE SEPARABLE CONV (MobileNetV2)
   Chuẩn:      D_K²·M·N·D_F²
   Separable:  D_K²·M·D_F²  +  M·N·D_F²
   Tỉ lệ giảm:  1/N + 1/D_K²    (≈ 8–9 lần với kernel 3×3)

■ MEAN POOLING (điểm yếu cốt lõi)
   v = (1/T)·Σ CNN(frame_t)
   ⇒ bất biến hoán vị: mean(f₁..f₁₆) = mean(f₁₆..f₁)
```

---

# PHẦN 9. CHECKLIST TRƯỚC NGÀY BẢO VỆ

**Sửa báo cáo:**
- [ ] Sửa "môn học Data Mining" → bỏ hoặc thay bằng "baseline có kiểm soát" (mục 2.3.3)
- [ ] Sửa "flight, non - flight" → "Fight / NonFight" (mục 3.2.2)
- [ ] Đổi tên file → `ThiGiacMayTinh_Nhom6_ViolenceDetection.docx`
- [ ] Nhắc nhóm: điền số liệu Chương 4, bổ sung Tài liệu tham khảo

**Kiến thức phần 2.3:**
- [ ] Giải thích được convolution + viết công thức
- [ ] Giải thích được vì sao ReLU, vì sao pooling, receptive field là gì
- [ ] Giải thích được depthwise separable convolution (vì dùng MobileNetV2)
- [ ] Giải thích được transfer learning + `include_top=False` + GAP + 1280 chiều
- [ ] Viết được công thức RNN + giải thích vanishing gradient bằng toán
- [ ] Viết được 4 công thức LSTM + giải thích vì sao hết vanishing gradient
- [ ] **Chứng minh được mean pooling bất biến hoán vị** (quan trọng nhất)
- [ ] Vẽ được kiến trúc CNN-LSTM nếu thầy yêu cầu
- [ ] So sánh được LSTM vs GRU, CNN+LSTM vs 3D-CNN

**Luyện nói:**
- [ ] Trả lời trôi chảy câu 25 (vì sao viết LSTM mà không dùng) trong 60 giây
- [ ] Trả lời trôi chảy câu 19 (vì sao LSTM hết vanishing gradient) trong 60 giây
- [ ] Trả lời trôi chảy câu 26 (chứng minh mean pooling mất thông tin) + vẽ bảng
