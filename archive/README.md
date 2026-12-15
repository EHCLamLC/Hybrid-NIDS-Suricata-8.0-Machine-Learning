# Thư Mục archive: Lưu Trữ Lịch Sử Nghiên Cứu & Các Phiên Bản Kế Thừa (Legacy Archives)

Thư mục `archive/` là không gian lưu trữ toàn bộ các phiên bản mã nguồn cũ, các nhánh nghiên cứu tiền đề, các kịch bản thăm dò dữ liệu và bản ghi thực nghiệm lịch sử của dự án.

> [!NOTE]
> Các tệp trong thư mục này **không tham gia** vào quá trình vận hành chính thức của hệ thống Hybrid NIDS hiện tại. Tuy nhiên, chúng được lưu giữ nguyên vẹn để phục vụ mục đích kiểm chứng lịch sử nghiên cứu, truy vết quá trình phát triển thuật toán và đối chứng thực nghiệm cho bài báo cáo khoa học.

---

## 1. Cấu Trúc Các Thư Mục Lưu Trữ Con

```text
archive/
├── tabular_branch/       # Nhánh nghiên cứu mô hình bảng NSL-KDD truyền thống
├── legacy_trainer/       # Kịch bản huấn luyện thế hệ cũ (chỉ học trên CIC-IDS2017)
├── probes/               # Các kịch bản chẩn đoán dữ liệu, thăm dò trường đặc trưng
├── legacy_metrics/       # Kết quả đo đạc và báo cáo của các phiên bản thử nghiệm cũ
├── legacy_project_copy/  # Bản sao lưu toàn bộ project ở giai đoạn đầu
└── misc/                 # Các kịch bản nháp và thử nghiệm phụ trợ
```

---

## 2. Chi Tiết Từng Phân Khu Nghiên Cứu

### 1. `tabular_branch/` (Nhánh Nghiên Cứu Tiền Đề Trên Dữ Liệu Bảng NSL-KDD)
* **Ý nghĩa lịch sử**:
  * Giai đoạn đầu của dự án tập trung nghiên cứu và đánh giá tính khả thi của các thuật toán học máy (Decision Tree, Logistic Regression, Random Forest, HistGradientBoosting) trên tập dữ liệu bảng chuẩn kinh điển **NSL-KDD** (`KDDTrain+.txt`, `KDDTest+.txt`, `KDDTest-21.txt`) và chuyển đổi tập **UNSW-NB15**.
  * Sau khi làm chủ các thuật toán phân loại và xác định được các hạn chế cố hữu của dữ liệu bảng tổng hợp (không phản ánh đúng bản chất luồng gói tin thực tế), nhóm nghiên cứu đã chuyển hướng thành công sang xây dựng kiến trúc phân tích luồng mạng thực tế dựa trên **Suricata 8.0 + 41 đặc trưng động**.
* **Các file tiêu biểu**: `train_nsl_tabular.py`, `eval_nsl_test.py`, `convert_unsw_to_nsl.py`, các file weights `.joblib` cũ.

### 2. `legacy_trainer/` (Huấn Luyện Đơn Nguồn Thế Hệ Cũ)
* **Ý nghĩa kỹ thuật**:
  * Chứa script `train_flow_ids.py` - phiên bản huấn luyện thế hệ 1 chỉ sử dụng duy nhất tập dữ liệu CIC-IDS2017.
  * **Hạn chế đã phát hiện**: Khi mô hình chỉ học trên CIC-IDS2017, nó ghi nhớ đặc trưng môi trường của phòng thí nghiệm CIC và đạt Recall tới 99% trên CIC. Tuy nhiên, khi đưa vào môi trường kiểm thử thực tế với mã độc lạ (như Botnet Neris của CTU-13), tỷ lệ phát hiện bị tụt dốc thảm hại chỉ còn **1.5%**.
  * **Giải pháp khắc phục**: Kịch bản này đã được nâng cấp toàn diện và thay thế bằng [`1_training/train_hybrid_ids.py`](file:///C:/Users/tom/Desktop/đè%20tem/1_training/train_hybrid_ids.py) (kết hợp dữ liệu lai đa nguồn, đưa tỷ lệ phát hiện trên Neris lên trên 70% với FPR dưới 2.1%).

### 3. `probes/` (Kịch Bản Thăm Dò & Chẩn Đoán Lỗi Thực Nghiệm)
* Chứa hơn 15 kịch bản chuyên dụng được dùng trong giai đoạn gỡ lỗi chuyên sâu:
  * `diagnose_domain_shift.py`: Phân tích nguyên nhân trôi dạt phân phối giữa các môi trường mạng.
  * `check_benign_leakage.py`: Rà soát xem lưu lượng sạch có bị rò rỉ giữa tập train và test hay không.
  * `donbot_separability.py`: Khảo sát khả năng phân tách của cụm tấn công Donbot trong không gian đặc trưng.
  * `ablation_features.py`: Phân tích suy giảm hiệu năng (ablation study) khi loại bỏ từng nhóm đặc trưng.

### 4. `legacy_project_copy/` (Bản Sao Lưu Lịch Sử Dự Án)
* Chứa nguyên trạng thư mục mã nguồn `suricata_ml_ids` ở mốc thời gian trước khi tái cấu trúc lại cây thư mục thành định dạng 3 tầng chuẩn mực (`1_training/`, `2_detection/`, `3_monitoring/`).

---

## 3. Có Nên Xóa Thư Mục Này Không?
* Thư mục `archive/` chiếm dung lượng khoảng **190 MB**.
* Bạn có thể lưu giữ thư mục này nếu muốn nộp kèm đầy đủ nhật ký phát triển cho giảng viên xem bằng chứng nghiên cứu.
* Nếu muốn tối ưu dung lượng nộp bài tối đa, bạn hoàn toàn có thể di chuyển hoặc nén riêng thư mục `archive/` ra ngoài mà **không gây ra bất kỳ lỗi nào** cho hệ thống chính đang chạy (`main.py`, `dashboard/server.py`, `1_training/`, `2_detection/`, `3_monitoring/`).
