# Thư Mục 3_monitoring: Giám Sát Thời Gian Thực & Sinh Lưu Lượng Kiểm Thử

Thư mục này phục vụ việc vận hành hệ thống phát hiện xâm nhập mạng trong môi trường hoạt động thời gian thực (Live Stream Monitoring) và sinh lưu lượng thử nghiệm tự động.

---

## 1. Danh Sách & Chức Năng Các File

### `monitor.py` (CLI Giám Sát Thời Gian Thực)
* **Chức năng**:
  * Đọc liên tục (tailing/streaming) nhật ký sự kiện `eve.json` do Suricata 8.0 ghi ra trong thời gian thực.
  * Tự động tổng hợp các gói tin thành các luồng kết nối mạng (Network Flows) và tính toán 41 đặc trưng số hóa tương ứng bằng kỹ thuật cửa sổ trượt (sliding window).
  * Chạy suy luận học máy (Machine Learning Inference) với mô hình Random Forest để phát hiện các dị thường mạng không có trong chữ ký luật.
  * **Hợp nhất quyết định (Decision Fusion)**: Kết hợp cảnh báo dựa trên luật của Suricata với điểm số bất thường của mô hình học máy:
    * **DUAL_CONFIRMED**: Cả Suricata và ML đều khẳng định có tấn công (Mức nghiêm trọng: CRITICAL).
    * **ML_ONLY**: Chỉ có ML phát hiện hành vi bất thường (phát hiện tấn công mới / Zero-Day / biến thể).
    * **SIGNATURE_ONLY**: Chỉ có Suricata khớp chữ ký luật.
    * **BENIGN**: Lưu lượng an toàn.
  * Ghi nhật ký cảnh báo trực tiếp vào `outputs/hybrid_alerts.jsonl` để Dashboard SOC hiển thị và in cảnh báo có màu ra terminal.
* **Cách dùng**:
  ```powershell
  # Chế độ theo dõi live file eve.json đang chạy
  python 3_monitoring/monitor.py --live

  # Chế độ đọc phân tích tệp eve.json có sẵn
  python 3_monitoring/monitor.py --file "outputs/suricata_logs/pcap_02-ssh-bruteforce/eve.json"

  # Tùy biến ngưỡng cảnh báo (ví dụ: 0.72)
  python 3_monitoring/monitor.py --file "eve.json" --threshold 0.72
  ```

### `traffic_generator.py` (Bộ Sinh Lưu Lượng Mạng Mô Phỏng)
* **Chức năng**:
  * Tự động phát hiện địa chỉ IP của giao diện mạng WSL Kali Linux (`eth0`) nơi Suricata đang lắng nghe.
  * Sinh luân phiên các luồng lưu lượng truy cập mạng thực tế để kiểm tra khả năng phản ứng của hệ thống IDS:
    * **Lưu lượng hợp lệ (Benign)**: Truy vấn HTTP, HTTPS, DNS, Ping ICMP định kỳ.
    * **Tấn công dò quét (Probe)**: Quét cổng TCP liên tục (Port Scanning).
    * **Tấn công từ chối dịch vụ (DoS)**: Gửi dồn dập các gói tin TCP SYN / UDP flood.
    * **Tấn công xâm nhập (R2L)**: Mô phỏng vét cạn mật khẩu (Brute-force) qua các cổng dịch vụ.
* **Cách dùng**:
  ```powershell
  # Sinh lưu lượng tấn công ngẫu nhiên liên tục
  python 3_monitoring/traffic_generator.py

  # Chỉ sinh lưu lượng bình thường (Benign) để kiểm tra cảnh báo giả
  python 3_monitoring/traffic_generator.py --mode benign

  # Sinh tấn công cụ thể (ví dụ: portscan hoặc dos)
  python 3_monitoring/traffic_generator.py --mode scan
  ```

---

## 2. Kịch Bản Demo Trực Quan (Live Demonstration)
Để thực hiện một buổi demo hoàn chỉnh cho giảng viên hoặc hội đồng xem:
1. **Cửa sổ 1 (Terminal)**: Chạy `python 3_monitoring/monitor.py --live` để bắt đầu lắng nghe luồng sự kiện.
2. **Cửa sổ 2 (Terminal)**: Chạy `python 3_monitoring/traffic_generator.py` để bắn các luồng lưu lượng thử nghiệm.
3. **Cửa sổ 3 (Trình duyệt)**: Mở giao diện Web SOC Dashboard tại `http://localhost:8088` để xem biểu đồ, bảng cảnh báo và chỉ số tài nguyên hệ thống cập nhật tức thì theo thời gian thực.
