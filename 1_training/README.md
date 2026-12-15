# Thư Mục 1_training: Pipeline Trích Xuất & Huấn Luyện Mô Hình

Thư mục này chứa toàn bộ mã nguồn phục vụ quy trình trích xuất đặc trưng mạng từ lưu lượng gói tin (PCAP) thô và huấn luyện mô hình học máy phát hiện xâm nhập mạng lai (**Hybrid NIDS Pipeline**).

---

## 1. Danh Sách & Chức Năng Các File

### `pcap_to_train.py` (Trích xuất đặc trưng dòng mạng từ PCAP)
* **Chức năng**:
  * Đóng vai trò là Bước 1 trong pipeline xử lý dữ liệu.
  * Tự động gọi **Suricata 8.0** (chạy trong WSL Kali Linux) để phân tích gói tin PCAP thô và xuất nhật ký dòng sự kiện `eve.json`.
  * Sử dụng bộ chuyển đổi [`SuricataFlowAggregator`](../ids_core/suricata_parser.py) để trích xuất đủ **41 đặc trưng tiêu chuẩn mạng** (tương thích NSL-KDD: nhóm đặc trưng cơ bản, nhóm nội dung, nhóm lưu lượng theo cửa sổ thời gian và máy đích).
  * Đối chiếu IP nguồn/đích với danh sách tấn công đã biết để gán nhãn chuẩn 5 lớp (`normal`, `DoS`, `Probe`, `R2L`, `U2R`).
  * Lưu kết quả đã trích xuất dưới dạng nén vào `outputs/extracted_flows/<tên_file>_flows.joblib` để tái sử dụng nhanh chóng cho các lần huấn luyện tiếp theo mà không phải chạy lại Suricata.

### `train_hybrid_ids.py` (Huấn luyện mô hình Hybrid Machine Learning)
* **Chức năng**:
  * Đóng vai trò là Bước 2 trong pipeline huấn luyện.
  * Tải dữ liệu lai đa nguồn từ cache: kết hợp lưu lượng CIC-IDS2017 với lưu lượng thực tế CTU-13 (Benign và Donbot Botnet) cùng các mẫu Exploit Kits nhằm khắc phục triệt để hiện tượng quá khớp (overfitting) trên một nguồn dữ liệu duy nhất.
  * **Chống rò rỉ thông tin (Data Leakage)**: Thực hiện gom nhóm và phân chia tập Train / Validation / Test theo địa chỉ định danh 5-Tuple (`(src_ip, src_port, dst_ip, dst_port, proto)`), đảm bảo các luồng cùng phiên giao dịch không bao giờ xuất hiện đồng thời ở cả tập huấn luyện và kiểm thử.
  * Huấn luyện bộ phân loại **Random Forest Classifier** kết hợp cùng tiền xử lý `ColumnTransformer` (One-Hot Encoding cho protocol/service/flag, Log1p + StandardScaler cho các trường đếm phân phối đuôi dài).
  * **Tối ưu hóa ngưỡng phân loại (Threshold Tuning)**: Xác định ngưỡng cảnh báo tối ưu trên tập Validation dựa trên ràng buộc ngân sách cảnh báo giả (`FPR budget <= 2%`), sau đó đánh giá khách quan duy nhất một lần trên tập Test.
  * Đóng gói toàn bộ pipeline, ngưỡng quyết định và thống kê tham chiếu vào tệp `outputs/models/system_traffic_ids.joblib`.

---

## 2. Hướng Dẫn Sử Dụng Chi Tiết

### Bước 1: Trích xuất đặc trưng từ file PCAP mới
```powershell
# Trích xuất 1 file PCAP đơn lẻ
python 1_training/pcap_to_train.py "samples_pcap/02-ssh-bruteforce.pcap"

# Trích xuất toàn bộ các file PCAP trong một thư mục
python 1_training/pcap_to_train.py "samples_pcap/"
```
*Kết quả đầu ra sẽ được lưu tại:* `outputs/extracted_flows/<tên_pcap>_flows.joblib`.

### Bước 2: Huấn luyện mô hình
```powershell
# Chạy huấn luyện chuẩn (khuyến nghị cho kết quả tối ưu)
python 1_training/train_hybrid_ids.py

# Chạy chế độ nhanh (lấy mẫu con để kiểm tra logic pipeline)
python 1_training/train_hybrid_ids.py --fast

# Huấn luyện với ngưỡng FPR tùy biến (ví dụ: siết chặt FPR <= 0.5%)
python 1_training/train_hybrid_ids.py --max-fpr 0.005 --suffix _fpr05
```

---

## 3. Lưu Ý Kỹ Thuật
1. **Yêu cầu WSL Suricata**: `pcap_to_train.py` yêu cầu WSL Kali Linux cài sẵn Suricata 8.0. Nếu chạy từ dữ liệu đã trích xuất sẵn trong `outputs/extracted_flows/`, bạn chỉ cần chạy trực tiếp `train_hybrid_ids.py` mà không cần bật WSL.
2. **Khái niệm Bundle**: File model `.joblib` xuất ra chứa đầy đủ cả transformer tiền xử lý, mô hình học máy, ngưỡng cắt tối ưu và hồ sơ dữ liệu chuẩn (baseline profile) để phục vụ kiểm tra Data Drift.
