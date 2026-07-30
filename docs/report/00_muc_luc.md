# Mục lục

**Đề tài:** Phát hiện bạo lực trong video sử dụng trích xuất đặc trưng CNN kết hợp dòng chuyển
động và học máy (Violence Detection in Videos Using CNN-based Appearance-Motion Feature Fusion
and Machine Learning)

**Môn học:** Thị giác Máy tính Nâng cao — Chương trình Thạc sĩ Hệ thống Thông tin

---

- **LỜI MỞ ĐẦU**
- **CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI** — [01_tong_quan.md](01_tong_quan.md)
  - 1.1. Đặt vấn đề
  - 1.2. Mục tiêu nghiên cứu
  - 1.3. Đóng góp của đề tài
  - 1.4. Phạm vi nghiên cứu
  - 1.5. Cấu trúc báo cáo
- **CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ CÁC NGHIÊN CỨU LIÊN QUAN** — [02_co_so_ly_thuyet.md](02_co_so_ly_thuyet.md)
  - 2.1. Bài toán phân loại video và các thách thức
  - 2.2. Các nghiên cứu liên quan (Related Work)
  - 2.3. Thuật toán Machine Learning cổ điển (SVM, Decision Tree, Random Forest)
  - 2.4. Kiến trúc Deep Learning cho video (CNN, 3D-CNN, Two-stream, Video Transformer)
  - 2.5. Khoảng trống nghiên cứu và định vị đề tài
- **CHƯƠNG 3: PHƯƠNG PHÁP ĐỀ XUẤT** — [03_phuong_phap_de_xuat.md](03_phuong_phap_de_xuat.md)
  - 3.1. Kiến trúc tổng thể hệ thống
  - 3.2. Thu thập và tổ chức dữ liệu
  - 3.3. Tiền xử lý video
  - 3.4. Trích xuất đặc trưng: dòng ngoại hình (appearance) và dòng chuyển động (motion)
  - 3.5. Mô hình phân loại
  - 3.6. Pseudocode toàn bộ pipeline
- **CHƯƠNG 4: THỰC NGHIỆM VÀ ĐÁNH GIÁ** — [04_thuc_nghiem.md](04_thuc_nghiem.md)
  - 4.1. Môi trường thực nghiệm
  - 4.2. Dataset và thiết lập split
  - 4.3. Thiết kế thực nghiệm (baseline, ablation, so sánh SOTA)
  - 4.4. Kết quả thực nghiệm
  - 4.5. Phân tích và thảo luận (Discussion)
  - 4.6. Phân tích lỗi định tính
  - 4.7. Chi phí tính toán và khả năng triển khai
  - 4.8. Đạo đức và quyền riêng tư
- **CHƯƠNG 5: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN** — [05_ket_luan.md](05_ket_luan.md)
  - 5.1. Kết luận
  - 5.2. Hạn chế
  - 5.3. Hướng phát triển
- **TÀI LIỆU THAM KHẢO** — [tai_lieu_tham_khao.md](tai_lieu_tham_khao.md)

---

## Ghi chú về tình trạng số liệu thực nghiệm

Chương 4 chứa các **bảng kết quả placeholder** (đánh dấu `[CHỜ CHẠY THẬT]`) thay vì số liệu bịa.
Toàn bộ script cần thiết để sinh ra số liệu thật đã được viết, kiểm thử cú pháp, và một phần được
kiểm thử logic bằng fake backend (35/35 unit test pass — xem `HOW_TO_RUN.md`). Xem
[`docs/EXPERIMENTS_RUNBOOK.md`](../EXPERIMENTS_RUNBOOK.md) để biết chính xác lệnh nào sinh ra bảng
nào, và điền số liệu thật vào trước khi nộp báo cáo cuối cùng.

Đây là quyết định có chủ đích: đưa số liệu chưa từng chạy vào một báo cáo Thạc sĩ thật, có tên
giảng viên hướng dẫn và thành viên thật, là gian lận học thuật. Phần còn thiếu duy nhất trước khi
nộp là **chạy các script trên máy có dataset RWF-2000 thật và dán kết quả vào**.
