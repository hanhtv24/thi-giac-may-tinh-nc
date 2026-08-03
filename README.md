# Thị giác Máy tính Nâng cao — Phát hiện bạo lực trong video

Đồ án môn **Thị giác Máy tính**, chương trình Thạc sĩ Hệ thống Thông tin — Học viện Công nghệ Bưu chính Viễn thông.
Nhóm 06, lớp M25CQHT01. GVHD: PGS.TS. Phạm Văn Cường.

---

## Cấu trúc repository

Repo có **hai nhánh với nội dung khác nhau**:

| Nhánh | Nội dung |
|---|---|
| `main` | Tài liệu: báo cáo Word, slide, tài liệu ôn tập và phản biện |
| `hanhtv_claude_update` | **Toàn bộ mã nguồn** của hệ thống |

Xem mã nguồn:

```bash
git clone https://github.com/hanhtv24/thi-giac-may-tinh-nc.git
cd thi-giac-may-tinh-nc
git checkout hanhtv_claude_update
```

## Tài liệu trên nhánh `main`

| File | Nội dung |
|---|---|
| `ThiGiacMayTinh_Nhom2_FaceRecognition.docx` | Báo cáo chính (5 chương + tài liệu tham khảo) |
| `BaoCao_Nhom06_PhatHienBaoLuc.pptx` | Slide thuyết trình (26 slide, có speaker notes) |
| `MUC_2.3_VIET_LAI.md` | Mục 2.3 — Các thuật toán Deep Learning (bản viết lại, có công thức và trích dẫn) |
| `ON_TAP_2.3_DeepLearning_TranVanHanh.md` | Tài liệu ôn tập CNN/RNN/LSTM + 40 câu hỏi hội đồng |
| `PHAN_BIEN_NOI_BO_ViolenceDetection.md` | Biên bản phản biện nội bộ |
| `KE_HOACH_TRIEN_KHAI_ViolenceDetection.md` | Kế hoạch triển khai theo tuần |
| `PHAN_TICH_REPO_NHOM.md` | Phân tích mã nguồn nhánh chính của nhóm |

## Tóm tắt đề tài

Phân loại video nhị phân **Violence / Non-Violence** trên bộ dữ liệu RWF-2000.

```
Video → lấy đều 16 khung hình → MobileNetV2 (đóng băng, ImageNet)
      → 1280 chiều/khung hình → mean pooling → 1280 chiều/video
      → SVM / Random Forest → nhãn + độ tin cậy
```

## Kết quả thực nghiệm

Chạy trên RWF-2000 theo split gốc (1600 train / 400 test):

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| SVM (RBF) | 0,7175 | 0,7843 | 0,6000 | 0,6799 | 0,8261 |
| Random Forest | **0,7475** | **0,8153** | **0,6400** | **0,7171** | **0,8451** |

Hai điểm cần lưu ý khi đọc bảng trên:

- **Quá khớp rõ rệt.** Random Forest đạt 1,0000 trên tập train so với 0,7475 trên test (chênh 0,25); SVM là 0,9500 so với 0,7175 (chênh 0,23). Với 1280 chiều đặc trưng trên 1600 video huấn luyện thì đây là điều dự đoán được.
- **Recall lớp Violence thấp** (0,60 / 0,64) — mô hình bỏ sót 36–40% số clip bạo lực thật. Trong bài toán an ninh, bỏ sót nguy hiểm hơn báo động giả, nên ngưỡng quyết định 0,5 chưa phải điểm vận hành phù hợp. ROC-AUC 0,83–0,85 cao hơn hẳn Accuracy, cho thấy khả năng xếp hạng của mô hình là khá — chỉ cần điều chỉnh ngưỡng là cải thiện được mà không phải huấn luyện lại.

Kết quả thấp hơn **12,5 điểm %** so với baseline gốc của bộ dữ liệu (Flow Gated Network, 87,25%, Cheng et al., ICPR 2020) trên cùng split. Khoảng cách này phù hợp với phân tích lý thuyết trong báo cáo: phép lấy trung bình đặc trưng **bất biến với hoán vị**, nên thông tin thứ tự thời gian bị loại bỏ hoàn toàn.

## Dữ liệu

Bộ **RWF-2000** không được đưa vào repository. Dataset yêu cầu đăng ký sử dụng cho mục đích nghiên cứu và không được phát hành lại — xem [repository chính thức](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection).

Sau khi có dữ liệu, đặt theo cấu trúc:

```
violence-detection/data/raw/
├── train/{Fight,NonFight}/     ← 800 + 800 video
└── test/{Fight,NonFight}/      ← 200 + 200 video (thư mục val/ của RWF-2000)
```

## Bắt đầu từ đâu

Trên nhánh `hanhtv_claude_update`:

- `notebooks/00_HUONG_DAN_TUNG_BUOC.ipynb` — hướng dẫn từng bước, in rõ đầu vào/đầu ra của mỗi giai đoạn. Notebook tự sinh video mẫu nên **chạy được ngay khi chưa có RWF-2000**.
- `HOW_TO_RUN.md` — hướng dẫn cài đặt và chạy pipeline.
- `docs/EXPERIMENTS_RUNBOOK.md` — lệnh nào sinh ra bảng/hình nào trong báo cáo.
