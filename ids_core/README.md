# Thư Mục ids_core: Lõi Kiến Trúc Hệ Thống (Core Engine & Library)

Thư mục `ids_core` là hạt nhân kỹ thuật của toàn bộ dự án, chứa các module nền tảng xử lý dữ liệu, trích xuất đặc trưng, điều khiển Suricata, phát hiện bất thường và đánh giá độ trôi dạt phân phối mạng.

---

## 1. Kiến Trúc & Danh Sách Các Module

| Tên Module | Vai trò & Chức năng kỹ thuật |
| :--- | :--- |
| [`config.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/config.py) | **Cấu hình tập trung**: Định nghĩa toàn bộ đường dẫn thư mục, danh mục 41 đặc trưng kết nối, ánh xạ phân loại 5 lớp tấn công, và các hằng số vận hành hệ thống. |
| [`suricata_engine.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/suricata_engine.py) | **Điều phối Suricata qua WSL**: Giao tiếp trực tiếp giữa Python trên Windows và Suricata 8.0 chạy trong WSL Kali Linux; tự động hóa việc khởi chạy, nạp tập luật (Suricata Rules), phân tích file PCAP và xuất nhật ký `eve.json`. |
| [`suricata_parser.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/suricata_parser.py) | **Bộ trích xuất đặc trưng cửa sổ trượt (`SuricataFlowAggregator`)**: Đọc từng dòng sự kiện `eve.json`, duy trì bộ đệm luồng theo thời gian thực và trích xuất đúng 41 đặc trưng chuẩn theo định dạng NSL-KDD. |
| [`features.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/features.py) | **Tiền xử lý đặc trưng (`ColumnTransformer`)**: Mã hóa One-Hot cho giao thức/dịch vụ/cờ TCP; chuẩn hóa các biến đếm có phân phối lệch đuôi dài (heavy-tailed) bằng phép biến đổi `log1p` và `StandardScaler`. |
| [`bundle.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/bundle.py) | **Đóng gói hiện vật triển khai (Model Bundle)**: Lưu trữ đồng nhất pipeline tiền xử lý, mô hình học máy, ngưỡng cắt tối ưu và hồ sơ dữ liệu chuẩn vào một tệp `.joblib` duy nhất; cung cấp hàm giải thích cảnh báo (`explain_record`). |
| [`calibrated_model.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/calibrated_model.py) | **Hiệu chuẩn phân phối xác suất**: Áp dụng lý thuyết quyết định Bayes (Bayesian class-prior scaling) giúp mô hình thích nghi tốt với các hình thái tấn công mới ngoài miền dữ liệu huấn luyện. |
| [`hybrid_detector.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/hybrid_detector.py) | **Động cơ hợp nhất quyết định (Decision Fusion)**: Kết hợp tín hiệu phát hiện giữa chữ ký luật Suricata (Signature-based) và dị thường học máy (Anomaly-based) thành các cấp độ cảnh báo chính xác (`DUAL_CONFIRMED`, `ML_ONLY`, `SIGNATURE_ONLY`). |
| [`dataset.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/dataset.py) | **Xử lý tập dữ liệu chuẩn hóa**: Tải các luồng trích xuất từ cache, loại bỏ nhãn sai lệch, khử trùng lặp và phân chia tập dữ liệu đảm bảo không rò rỉ thông tin (leakage-free). |
| [`hybrid_dataset.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/hybrid_dataset.py) | **Bộ ghép dữ liệu đa nguồn**: Kết hợp dữ liệu CIC-IDS2017, CTU-13 Donbot, CTU-13 Benign và Exploit Kits; gom nhóm phân chia theo 5-Tuple chung. |
| [`drift.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/drift.py) | **Giám sát trôi dạt dữ liệu (Data Drift)**: Tính toán chỉ số ổn định quần thể (Population Stability Index - PSI) trên các phân vị xác suất của luồng mạng mà không cần nhãn xác thực. |
| [`metrics.py`](file:///C:/Users/tom/Desktop/đè%20tem/ids_core/metrics.py) | **Hệ thống chỉ số đánh giá**: Cung cấp các hàm đo đạc độ chính xác: Confusion Matrix 5x5, Macro/Weighted F1, Detection Rate (Recall), False Positive Rate (FPR), Matthews Correlation Coefficient (MCC). |

---

## 2. Cách Sử Dụng Trong Code Python
Tất cả các script trong dự án đều có thể import trực tiếp từ package `ids_core`:

```python
from ids_core import config as C
from ids_core.bundle import load_bundle, score_records
from ids_core.suricata_engine import SuricataEngine
from ids_core.suricata_parser import SuricataFlowAggregator
from ids_core.hybrid_detector import HybridDetector

# Ví dụ nạp mô hình bundle đã huấn luyện
bundle = load_bundle(C.MODEL_DIR / "system_traffic_ids.joblib")
print(f"Ngưỡng cảnh báo: {bundle['threshold']}")
```

---

## 3. Nguyên Tắc Thiết Kế Của ids_core
1. **Tính Nhất Quán Giữa Train và Serve**: Toàn bộ các bước chuyển đổi dữ liệu khi huấn luyện và khi phân tích luồng mạng thực tế đều đi qua chung một pipeline trong `features.py` và `suricata_parser.py`, triệt tiêu hoàn toàn lỗi lệch cột đặc trưng.
2. **Khách Quan Khoa Học**: Tuyệt đối không tinh chỉnh tham số trên tập kiểm tra độc lập (Out-of-Distribution Test Set). Mọi ngưỡng quyết định đều được chốt trên tập kiểm định (Validation Set).
