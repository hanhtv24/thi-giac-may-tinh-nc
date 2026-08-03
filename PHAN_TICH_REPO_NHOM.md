# PHÂN TÍCH REPO `longlouis1222/violence-detection`

**Thời điểm phân tích:** 03/08/2026 · **Commit mới nhất:** `2d0a927` (02/08 21:48)
**Phương pháp:** clone sạch về thư mục riêng, chạy thật test suite + CLI + từng module trên dữ liệu RWF-2000 thật.

---

## 1. TÓM TẮT NHANH

Nhóm đã có **4 commit mới** kể từ lần review nội bộ, và đây là **bước tiến thực chất**, không phải sửa hình thức:

| Commit | Ngày | Nội dung | Đánh giá |
|---|---|---|---|
| `7828b2e` | 02/08 10:09 | Khôi phục `src/data/` + `src/models/` | ✅ Sửa đúng lỗi chí mạng |
| `6940c33` | 02/08 15:47 | Cập nhật `HOW_TO_RUN.md`, `README.md` | ✅ |
| `d00755d` | 02/08 15:56 | Xoá `setup.md` khỏi git | ✅ Sửa đúng rủi ro học thuật |
| `2d0a927` | 02/08 21:48 | **Thêm module `src/cv/` + 5 notebook + test** | ⭐ Đóng góp lớn nhất |

**Kết quả kiểm chứng của tôi (chạy thật, không đoán):**
- ✅ **40/40 test pass**
- ✅ `python main.py explore` chạy đúng trên RWF-2000 thật: 1600 train / 400 test
- ✅ 7/7 module `src/cv` import được và chạy được
- ⚠️ Phát hiện **2 lỗi thật** trong `augmentation.py` (chi tiết mục 4)
- ⚠️ **5/5 notebook mới chưa từng được chạy** (không có output)
- ⚠️ Một vấn đề **khái niệm** ở Grad-CAM (chi tiết mục 5)

---

## 2. BA LỖI CHÍ MẠNG CŨ — ĐÃ SỬA HẾT

Đối chiếu với biên bản phản biện nội bộ trước đây:

| Lỗi cũ | Trạng thái |
|---|---|
| 🔴 Thiếu `src/data/`, `src/models/` → repo không chạy được | ✅ **ĐÃ SỬA** (`7828b2e`) |
| 🔴 `setup.md` (prompt AI 804 dòng) commit công khai | ✅ **ĐÃ XOÁ** (`d00755d`) |
| 🔴 README ghi sai môn học "Data Mining" | ✅ **ĐÃ SỬA** |
| 🔴 Tuyên bố sai "9 tests pass" | ✅ Nay **40 test pass thật** |

Cách nhóm khôi phục `src/data/dataset.py` và `src/models/*` **gần như giống hệt** cách tôi làm độc lập ở nhánh `hanhtv_claude_update` — đây là dấu hiệu tốt: thiết kế hội tụ, chứng tỏ cả hai đều suy ra đúng từ chữ ký hàm mà code gọi.

> **Khác biệt nhỏ cần lưu ý:** nhóm đặt tên bước SVC trong Pipeline là `"classifier"`, tôi đặt là `"svc"`.
> Không sai, nhưng script `scripts/class_activation_map.py` ở nhánh của tôi tra `named_steps["svc"]`
> → nếu merge hai nhánh phải thống nhất tên này.

---

## 3. ĐÓNG GÓP LỚN NHẤT: MODULE `src/cv/`

Đây là phần trả lời trực tiếp cho phê bình *"đề tài thiếu nội dung Thị giác Máy tính, nghiêng về Data Mining"*.

**~2.100 dòng code, 7 module, 1 file test 392 dòng, 5 notebook.**

| Module | Dòng | Chức năng | Giá trị cho báo cáo |
|---|---|---|---|
| `image_preprocessing.py` | 251 | Resize, chuẩn hoá, BGR→RGB, Gaussian blur, **histogram equalization**, **CLAHE** | Bổ sung nội dung xử lý ảnh số — đúng trọng tâm môn CV |
| `augmentation.py` | 293 | Flip, rotate, zoom, brightness, contrast | Khắc phục phê bình "không có augmentation" |
| `feature_visualization.py` | 370 | **PCA, t-SNE, UMAP** + biểu đồ scatter, explained variance | Rất mạnh — trực quan hoá không gian đặc trưng 1280 chiều |
| `gradcam.py` | 254 | Grad-CAM heatmap + overlay | Phân tích định tính (có vấn đề — xem mục 5) |
| `prediction_visualization.py` | 375 | Vẽ dự đoán trên frame, timeline xác suất, báo cáo dự đoán | Phục vụ demo và Chương 4 |
| `report_figures.py` | 352 | Sinh hình cho báo cáo: sơ đồ pipeline, phân bố dataset, kiến trúc CNN, confusion matrix, ROC, PR | **Giải quyết đúng phê bình "báo cáo không có biểu đồ nào"** |
| `video_analysis.py` | 184 | Trích metadata video, thống kê toàn bộ thư mục, xuất DataFrame | Phục vụ mục 4.2 (thống kê dataset) |

**Nhận xét:** thiết kế API sạch, mỗi module một class, có docstring, type hints, `__init__.py` export gọn gàng. `configs/config.yaml` được mở rộng thêm khối `cv_preprocessing` để cấu hình tập trung — đúng thông lệ tốt.

Đây là công việc **đáng ghi nhận** và nâng rõ rệt chất lượng đề tài về mặt "đúng môn học".

---

## 4. ⚠️ HAI LỖI THẬT TRONG `augmentation.py`

Tôi phát hiện bằng cách chạy thật, không phải đọc code.

### Lỗi 1 — `random_rotate()` làm **đổi chiều ảnh**

```python
# src/cv/augmentation.py, dòng 109-120
rotated = tf.image.rot90(image_tf, k=tf.random.uniform(..., minval=0, maxval=4, ...))
```

`rot90` với `k = 1` hoặc `3` **hoán đổi chiều cao ↔ chiều rộng**. Bằng chứng chạy thật với ảnh đầu vào `(360, 640, 3)`:

```
lần 0 -> (640, 360, 3)   ← ĐÃ ĐỔI CHIỀU
lần 1 -> (640, 360, 3)
lần 2 -> (640, 360, 3)
lần 3 -> (640, 360, 3)
lần 4 -> (360, 640, 3)   ← giữ nguyên
lần 5 -> (640, 360, 3)
```

### Lỗi 2 — `augment_batch()` **crash**

Hệ quả trực tiếp của lỗi 1: các ảnh trong batch có shape khác nhau nên không xếp chồng được.

```
CRASH: ValueError — setting an array element with a sequence.
       The requested array has an inhomogeneous shape...
```

### Lỗi 3 (thiết kế) — xoay 90° **sai về mặt bài toán**

Docstring ghi *"rotation_factor: Maximum rotation factor **in radians**"* nhưng code **hoàn toàn bỏ qua** `self.rotation_factor` và chỉ xoay theo bội số 90°.

Với video giám sát, xoay 90°/270° tạo ra cảnh **nằm ngang không bao giờ tồn tại trong thực tế** → augmentation này không những vô ích mà còn **đưa nhiễu có hại** vào tập huấn luyện. Chuẩn mực cho video là xoay **góc nhỏ ±10–15°**.

### 👉 Cách sửa đề xuất

```python
def random_rotate(self, image: np.ndarray) -> np.ndarray:
    """Xoay góc nhỏ, GIỮ NGUYÊN kích thước ảnh."""
    if not self.random_rotation:
        return image
    max_deg = np.degrees(self.rotation_factor)        # dùng đúng tham số đã khai báo
    angle = np.random.uniform(-max_deg, max_deg)
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
```

Sửa xong thì `augment_batch()` tự hết crash.

> **Vì sao test không bắt được lỗi này?** Vì `tests/test_cv_modules.py` chỉ kiểm tra ảnh **vuông**
> (224×224) — với ảnh vuông thì xoay 90° không đổi shape nên lỗi bị che. Nên bổ sung một test
> dùng ảnh **chữ nhật** để chặn hồi quy.

---

## 5. ⚠️ VẤN ĐỀ KHÁI NIỆM Ở GRAD-CAM

Đây là điểm **hội đồng rất dễ hỏi** và cần chuẩn bị câu trả lời.

`gradcam.py` dòng 51 nạp mô hình với `include_top=True`:

```python
self.model = MobileNetV2(weights="imagenet", include_top=True)
```

Nghĩa là Grad-CAM đang tính gradient theo **lớp phân loại 1000 lớp của ImageNet**, chứ **không phải** theo bộ phân loại Violence/Non-Violence của đề tài.

**Bằng chứng chạy thật** — lấy 1 frame từ video bạo lực thật trong tập test:

```
Grad-CAM đang giải thích cho lớp ImageNet:
   [('restaurant', 0.369), ('dining_table', 0.088), ('lumbermill', 0.032)]
```

Heatmap sinh ra trả lời câu hỏi *"MobileNetV2 nhìn vào đâu để đoán đây là **nhà hàng**?"* — **không phải** *"hệ thống nhìn vào đâu để kết luận đây là bạo lực?"*.

### Vì sao lại xảy ra?

Kiến trúc đề tài là: **CNN đóng băng → trích đặc trưng → SVM/RF phân loại**. Bộ phân loại thật (SVM/RF của scikit-learn) **nằm ngoài đồ thị tính toán TensorFlow**, nên không thể lan truyền gradient qua nó → Grad-CAM chuẩn **không áp dụng trực tiếp được**.

### 👉 Hai hướng xử lý

**(a) Dùng CAM thay vì Grad-CAM.** Kiến trúc GAP + bộ đọc tuyến tính chính là bối cảnh mà bài báo CAM gốc (Zhou et al., CVPR 2016) thiết kế:

```
CAM(x, y) = Σₖ wₖ · Aₖ(x, y)
```
với `Aₖ` là feature map cuối, `wₖ` là trọng số mà SVM **tuyến tính** gán cho kênh k. Chính xác về mặt toán học khi dùng kernel `linear`; với RBF/Random Forest thì phải xấp xỉ bằng `feature_importances_` và **nêu rõ là xấp xỉ**.

*Tôi đã hiện thực sẵn hướng này ở nhánh `hanhtv_claude_update`: `scripts/class_activation_map.py`, có docstring giải thích đầy đủ vì sao chọn CAM.*

**(b) Giữ nguyên nhưng ghi chú trung thực** trong báo cáo: nêu rõ heatmap phản ánh vùng chú ý của **backbone ImageNet**, dùng để kiểm tra *chất lượng đặc trưng đầu vào*, không phải *quyết định của bộ phân loại*.

**Tuyệt đối tránh:** chú thích hình là *"vùng mô hình cho là bạo lực"* — đó là mô tả sai.

---

## 6. ⚠️ NĂM NOTEBOOK MỚI CHƯA TỪNG CHẠY

| Notebook | Số cell | Đã chạy | Có output |
|---|---|---|---|
| `06_video_analysis.ipynb` | 13 | **0** | **0** |
| `07_image_preprocessing.ipynb` | 15 | **0** | **0** |
| `08_data_augmentation.ipynb` | 14 | **0** | **0** |
| `09_feature_visualization.ipynb` | 12 | **0** | **0** |
| `10_gradcam.ipynb` | 11 | **0** | **0** |

Đây **đúng vấn đề cũ lặp lại**: notebook viết ra nhưng chưa chạy nên chưa có hình/kết quả nào để đưa vào báo cáo. Giá trị thật của `src/cv/` chỉ hiện ra khi các notebook này chạy và sinh hình.

### Xung đột tên file

Có **hai** notebook cùng đánh số 06:
- `06_continue_workflow.ipynb` (cũ)
- `06_video_analysis.ipynb` (mới)

Nên đổi tên để tránh nhầm khi trình bày, ví dụ `11_continue_workflow.ipynb`.

---

## 7. VẤN ĐỀ `.gitignore` VÀ MODEL TRONG GIT

`.gitignore` hiện tại:

```gitignore
data/raw/
data/features/
data/frames/
data/processed/
./models/          ← DÒNG NÀY KHÔNG HOẠT ĐỘNG
results/
```

**Hai vấn đề:**

**(a) `./models/` là cú pháp sai trong `.gitignore`.** Git không hiểu tiền tố `./`. Muốn neo ở gốc repo phải viết `/models/`. Bằng chứng: hai file model **vẫn nằm trong git**:

```
models/random_forest.joblib   126 KB
models/svm_pipeline.joblib     84 KB
```

**(b) Không nên commit file model vào git.** Chúng là **sản phẩm sinh ra**, không phải mã nguồn; mỗi lần huấn luyện lại sẽ tạo diff nhị phân làm phình repo. Ngoài ra hai file này (126 KB / 84 KB) được huấn luyện trên **tập dữ liệu nhỏ nào đó**, không khớp với model huấn luyện trên RWF-2000 đầy đủ (**6,5 MB / 11,6 MB** — theo kết quả tôi vừa chạy) → **dễ gây nhầm lẫn nghiêm trọng** khi ai đó clone về và tưởng đó là model cuối cùng.

**Sửa:**
```gitignore
/models/
```
rồi `git rm --cached models/*.joblib`.

> **Ghi chú:** đây cũng chính là loại lỗi tôi đã phát hiện ở nhánh của mình — mẫu `data/`
> và `models/` **không neo** sẽ khớp cả `src/data/` và `src/models/`, âm thầm giấu mã nguồn
> khỏi git. Nhóm đã tránh được bằng cách liệt kê cụ thể `data/raw/`, `data/features/`... nhưng
> vẫn vấp ở dòng `./models/`.

---

## 8. SO SÁNH VỚI NHÁNH `hanhtv_claude_update`

Hai nhánh **bổ trợ nhau**, không chồng chéo nhiều:

| Hạng mục | Nhánh nhóm (`main`) | Nhánh của anh (`hanhtv_claude_update`) |
|---|---|---|
| Khôi phục `src/data`, `src/models` | ✅ | ✅ (trùng nhau) |
| Xoá `setup.md` | ✅ | ✅ (trùng nhau) |
| **Module CV** (preprocessing, augmentation, PCA/t-SNE, Grad-CAM, report figures) | ✅ **Chỉ có ở nhánh nhóm** | ❌ |
| **Sửa train/inference mismatch** | ❌ **Chưa sửa** | ✅ Chỉ có ở nhánh anh |
| **Nhánh chuyển động** (frame-diff + optical flow, two-stream) | ❌ | ✅ Chỉ có ở nhánh anh |
| **BiLSTM temporal head** | ❌ | ✅ Chỉ có ở nhánh anh |
| Tách tập validation (chống rò rỉ test) | ❌ | ✅ |
| Đo train-vs-test (chẩn đoán overfitting) | ❌ | ✅ |
| ROC/PR curve, threshold analysis, McNemar test | ❌ | ✅ |
| Script ablation / benchmark latency / cross-dataset | ❌ | ✅ |
| Demo Streamlit + FastAPI + Docker | ❌ | ✅ |
| Báo cáo/slide/Q&A trong `docs/` | ❌ | ✅ |
| Số test | 40 | 35 |

### ⚠️ Lỗi cũ **vẫn còn** trên nhánh `main` của nhóm

Kiểm tra `src/pipeline/predict.py` trên nhánh nhóm: **train/inference mismatch chưa được sửa**.
Mô hình được `fit` trên vector đã mean-pool (1 vector/video), nhưng lúc dự đoán vẫn đưa **vector từng frame riêng lẻ** vào `predict_proba`. Chiều khớp (1280) nên không crash — chỉ âm thầm cho kết quả sai lệch.

Đây là lỗi **phương pháp luận**, và chính báo cáo Word (mục 3.1 và 5.1) đã tự nêu là hạn chế. Nên sửa trước khi bảo vệ.

---

## 9. VIỆC CẦN LÀM — XẾP THEO ƯU TIÊN

### 🔴 Ưu tiên 1 (trước khi bảo vệ)

1. **Chạy 5 notebook mới** để sinh hình thật đưa vào báo cáo — đây là việc mang lại giá trị lớn nhất so với công sức bỏ ra, vì code đã viết xong rồi.
2. **Sửa `random_rotate()`** (mục 4) — hiện đang crash `augment_batch` và tạo dữ liệu sai bản chất.
3. **Quyết định hướng xử lý Grad-CAM** (mục 5) và ghi chú trung thực trong báo cáo.
4. **Merge nhánh `hanhtv_claude_update`** để lấy: sửa train/inference mismatch, tách validation, đo overfitting, ROC/PR curve.

### 🟠 Ưu tiên 2

5. Sửa `.gitignore`: `./models/` → `/models/`, rồi `git rm --cached models/*.joblib`.
6. Đổi tên `06_continue_workflow.ipynb` → `11_continue_workflow.ipynb` (tránh trùng số).
7. Bổ sung test augmentation dùng **ảnh chữ nhật** để chặn hồi quy lỗi mục 4.
8. Thống nhất tên bước Pipeline SVM (`"classifier"` vs `"svc"`) giữa hai nhánh.

### 🟢 Ưu tiên 3

9. Pin phiên bản trong `requirements.txt` (hiện chỉ có tên thư viện trần).
10. `umap-learn` đã thêm vào requirements nhưng nếu không cài được thì `feature_visualization` tự bỏ qua UMAP — cần nêu rõ trong báo cáo là dùng PCA/t-SNE hay UMAP.

---

## 10. ĐÁNH GIÁ TỔNG THỂ

**Nhóm đã tiến bộ rõ rệt.** Ba lỗi chí mạng cũ (repo không chạy, lộ prompt AI, sai tên môn) đã được sửa hết. Module `src/cv/` là đóng góp thực chất, đúng trọng tâm môn Thị giác Máy tính, và chất lượng code tốt (có docstring, type hints, test).

**Nhưng vẫn lặp lại đúng thói quen cũ:** *viết code nhưng không chạy*. 5 notebook mới đều trống output, giống hệt tình trạng 6 notebook cũ ở lần review trước. Code không chạy thì không sinh ra hình, không có hình thì báo cáo vẫn thiếu — công sức viết 2.100 dòng chưa chuyển hoá thành giá trị cho bài bảo vệ.

**Ba lỗi tôi phát hiện** (rotation làm đổi chiều ảnh, `augment_batch` crash, Grad-CAM giải thích sai mô hình) đều là loại lỗi **chỉ lộ ra khi chạy thật** — càng củng cố nhận định trên.

**Khuyến nghị quan trọng nhất:** dành 1 buổi chạy hết notebook 06→10, xuất hình, đưa vào báo cáo. Đó là việc có tỉ lệ giá trị/công sức cao nhất lúc này.

---

*Phân tích thực hiện bằng cách clone sạch, chạy `pytest` (40/40 pass), chạy `main.py explore` trên RWF-2000 thật (1600/400), và kiểm thử từng module trên dữ liệu thật. Dataset và toàn bộ artifact đã huấn luyện được xác nhận nguyên vẹn sau khi phân tích.*
