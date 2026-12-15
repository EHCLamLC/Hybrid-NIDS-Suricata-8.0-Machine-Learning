# Thư Mục dashboard: Trung Tâm Điều Hành An Ninh Mạng (SOC Web Dashboard)

Thư mục này chứa toàn bộ mã nguồn của giao diện Web SOC phục vụ việc theo dõi trực quan, phân tích tệp PCAP theo yêu cầu và quản trị hệ thống Hybrid NIDS.

---

## 1. Danh Sách & Chức Năng Các File

### `server.py` (Máy Chủ Backend API & Điều Phối Tác Vụ)
* **Chức năng**:
  * Được thiết kế gọn nhẹ, xây dựng hoàn toàn trên thư viện mạng chuẩn của Python (`http.server.ThreadingHTTPServer`), không phụ thuộc vào các framework bên ngoài như Flask hay Django.
  * Tự động quét và lập danh mục các mẫu PCAP sẵn có trong thư mục `samples_pcap/`.
  * **Hàng đợi tác vụ bất đồng bộ (Async Job Worker)**: Khi người dùng chọn phân tích hoặc tải lên tệp PCAP, máy chủ phân bổ một tác vụ nền (`job_id`), gọi Suricata 8.0 trong WSL Kali để sinh `eve.json`, phân tích 41 đặc trưng, chạy mô hình học máy và hợp nhất kết quả cảnh báo.
  * Cung cấp các điểm cuối REST API chuẩn:
    * `GET /`: Trả về giao diện người dùng `index.html`.
    * `GET /api/status`: Kiểm tra trạng thái hoạt động của Suricata và mô hình đang nạp.
    * `GET /api/models`: Danh sách các phiên bản mô hình trong `outputs/models/`.
    * `GET /api/samples`: Danh mục toàn bộ các mẫu PCAP sẵn sàng phân tích.
    * `POST /api/upload_pcap`: Tiếp nhận tệp PCAP tải lên từ máy trạm (hỗ trợ tới 200 MB).
    * `POST /api/analyze_sample`: Kích hoạt quy trình phân tích một mẫu PCAP có sẵn.
    * `GET /api/job/<id>`: Trả về trạng thái tiến trình (0% - 100%) và kết quả chi tiết của job.
    * `GET /api/alerts`: Danh sách cảnh báo thời gian thực từ `outputs/hybrid_alerts.jsonl`.
    * `GET /api/stats`: Thống kê tổng hợp số lượng cảnh báo theo mức độ và nhóm tấn công.
    * `POST /api/trigger_traffic`: Lệnh kích hoạt sinh lưu lượng mô phỏng demo.

### `index.html` (Giao Diện Người Dùng Web SOC)
* **Chức năng**:
  * Được xây dựng theo phong cách giao diện SOC hiện đại với tông màu tối chuyên nghiệp (Dark Cybersecurity Theme).
  * Hiển thị bảng điều khiển trực quan:
    * **Thống kê tổng quan**: Số lượng luồng mạng, số luồng an toàn, số tấn công phát hiện, tỷ lệ phát hiện.
    * **Ma trận phân loại**: Phân loại theo hình thái tấn công (DoS, Probe, R2L, U2R) và cơ chế phát hiện (`DUAL_CONFIRMED`, `ML_ONLY`, `SIGNATURE_ONLY`).
    * **Bộ chọn mẫu & Tải lên**: Hỗ trợ chọn nhanh 30 mẫu PCAP có sẵn hoặc kéo thả file PCAP từ máy tính.
    * **Thanh tiến trình thời gian thực**: Cập nhật từng giai đoạn: Chạy Suricata -> Trích xuất đặc trưng -> Suy luận ML -> Hoàn tất.
    * **Bảng chi tiết luồng (Flow Table)**: Hiển thị IP nguồn, IP đích, cổng, giao thức, nhãn dự đoán, xác suất bất thường và giải thích lý do cảnh báo.

---

## 2. Hướng Dẫn Khởi Chạy & Sử Dụng

### Khởi động máy chủ Web SOC
Từ thư mục gốc của dự án, chạy lệnh:
```powershell
python dashboard/server.py
```
Mặc định máy chủ sẽ lắng nghe tại cổng `8088`.

### Truy cập giao diện
Mở trình duyệt web bất kỳ (Chrome, Edge, Firefox) và truy cập đường dẫn:
```text
http://localhost:8088
```

### Các thao tác chính trên giao diện:
1. **Phân tích mẫu có sẵn**: Chọn một file trong mục **"Mẫu PCAP có sẵn"** (ví dụ: `eternalblue-success-unpatched-win7.pcap`) rồi bấm **"Phân Tích PCAP"**.
2. **Kiểm tra tệp bất kỳ**: Kéo thả file `.pcap` hoặc `.pcapng` vào khung **"Tải lên PCAP của bạn"** và bấm phân tích.
3. **Đổi mô hình**: Trong thanh điều khiển trên cùng, chọn giữa các mô hình học máy (`system_traffic_ids.joblib`, phiên bản tối ưu `v5_optimal`, hoặc các phiên bản FPR khác).
