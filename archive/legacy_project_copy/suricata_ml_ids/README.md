# Hệ Thống Giám Sát Lưu Lượng Mạng Hybrid IDS (Suricata + Machine Learning)

Hệ thống phát hiện xâm nhập mạng (IDS) đa tầng kết hợp:
1. **Động cơ Chữ ký (Signature-based)**: [OISF Suricata 8.0](https://github.com/oisf/suricata) chạy trên WSL Kali Linux với hơn 53.000 luật Emerging Threats Open.
2. **Học máy Phát hiện Bất thường (Anomaly/Zero-Day ML)**: Kế thừa toàn bộ phương pháp tiền xử lý, trích xuất đặc trưng và mô hình Random Forest từ bài học **Chương 9 AIC211 (`ch9_ids_system`)**.

---

## 🏗️ Kiến Trúc Hệ Thống (Hybrid Correlation Architecture)

```
                    +------------------------------------+
                    |  Lưu Lượng Mạng Cần Giám Sát       |
                    |  (Gói tin Live NIC eth0 hoặc PCAP) |
                    +-----------------+------------------+
                                      |
                                      v
                    +------------------------------------+
                    |  Suricata 8.0 Engine (WSL Kali)    |
                    |  - Giải mã giao thức (DPI)         |
                    |  - Khớp luật Signature (53.230 ET) |
                    |  - Tái cấu trúc luồng kết nối TCP  |
                    +-----------------+------------------+
                                      |
                              eve.json (JSON Lines)
                                      |
           +--------------------------+--------------------------+
           |                                                     |
           v                                                     v
   [Suricata Alerts]                                   [Suricata Flow Events]
   - Bắt theo luật CVE, Exploit, Scan                  - 5-tuple: IP nguồn/đích, Cổng
   - Cảnh báo tức thì cho mối đe dọa đã biết           - Dung lượng bytes gửi/nhận
           |                                           - Cờ TCP (SYN, ACK, FIN, RST)
           |                                           - Thời lượng kết nối (duration)
           |                                                     |
           |                                                     v
           |                                       +-----------------------------+
           |                                       | Flow Aggregator             |
           |                                       | (Cửa sổ trượt 2s & 100 pkt) |
           |                                       +--------------+--------------+
           |                                                     |
           |                                                     v
           |                                       Vector 41 Đặc Trưng (NSL-KDD):
           |                                       duration, protocol, service,
           |                                       flag, src/dst_bytes, rates...
           |                                                     |
           |                                                     v
           |                                       +-----------------------------+
           |                                       | ML Detector (ch9 Pipeline)  |
           |                                       | (RandomForest / GradientB)  |
           |                                       +--------------+--------------+
           |                                                     |
           |                                            Điểm bất thường P(attack),
           |                                            Phân lớp: DoS, Probe, R2L, U2R,
           |                                            Giải thích lý do cảnh báo
           |                                                     |
           +--------------------------+--------------------------+
                                      |
                                      v
                     +----------------------------------+
                     |  Bộ Tương Quan Cảnh Báo (Fusion) |
                     |  - [!] CORROBORATED (Cực nguy cấp|
                     |  - [*] ZERO-DAY ANOMALY (ML bắt) |
                     |  - [#] SIGNATURE MATCH (Luật bắt)|
                     |  - [v] CLEAN FLOW (Bình thường)  |
                     +----------------+-----------------+
                                      |
                 +--------------------+--------------------+
                 |                                         |
                 v                                         v
        Console Monitor CLI                     Web Dashboard Trực Quan
      (python monitor.py)                     (http://localhost:8088)
```

---

## 🚀 Hướng Dẫn Sử Dụng Nhanh

### 1. Huấn luyện Mô hình Học máy cho Hệ thống
Bạn có thể huấn luyện nhanh mô hình dựa trên luồng đặc trưng kết nối:
```bash
cd C:\Users\tom\.gemini\antigravity\scratch\suricata_ml_ids
python train_system_ids.py --fast      # Huấn luyện nhanh (~3 giây)
python train_system_ids.py             # Huấn luyện đầy đủ trên toàn bộ tập train
```
Mô hình hoàn chỉnh kèm Preprocessor (One-Hot + StandardScaler + log1p) và Baseline chuẩn sẽ được lưu tại `outputs/models/system_traffic_ids.joblib`.

### 2. Chạy Trình Giám Sát Thời Gian Thực (CLI Monitor)
```bash
# Chế độ Demo: Tự động khởi động Suricata, tạo lưu lượng và in bảng cảnh báo trực tiếp
python monitor.py --mode demo

# Chế độ Live: Giám sát trực tiếp card mạng eth0 trên máy qua Suricata
python monitor.py --mode live --interface eth0

# Chế độ Phân tích File PCAP:
python monitor.py --mode pcap --pcap path/to/capture.pcap
```

### 3. Mở Web Dashboard Trực Quan
```bash
python dashboard/server.py
```
Mở trình duyệt truy cập: **[http://localhost:8088](http://localhost:8088)**
- Theo dõi số lượng cảnh báo thời gian thực.
- Phân loại tấn công theo danh mục (DoS, Probe/PortScan, R2L/Brute-force, U2R/C2).
- Thử nghiệm nhanh các kịch bản tấn công bằng các nút bấm trực tiếp trên giao diện.

### 4. Phát Sinh Lưu Lượng Thử Nghiệm (Traffic Generator)
```bash
python traffic_generator.py benign    # Lưu lượng HTTP, DNS bình thường
python traffic_generator.py probe     # Mô phỏng quét cổng (Port Scan)
python traffic_generator.py dos       # Mô phỏng quá tải kết nối (SYN Flood)
python traffic_generator.py r2l       # Mô phỏng dò mật khẩu SSH (Brute Force)
python traffic_generator.py all       # Chạy toàn bộ chuỗi kịch bản
```

---

## 📊 Ánh Xạ Đặc Trưng: Từ Suricata sang Mô hình Học Máy

| Đặc Trưng ML (NSL-KDD) | Ý Nghĩa Trong Giám Sát Mạng | Nguồn Dữ Liệu Từ Suricata `eve.json` |
|---|---|---|
| `duration` | Thời gian kéo dài kết nối (giây) | `flow.age` |
| `protocol_type` | Giao thức tầng mạng (tcp, udp, icmp) | `proto` (chữ thường) |
| `service` | Dịch vụ ứng dụng đích (http, ssh, dns...) | `app_proto` hoặc phân giải `dest_port` |
| `flag` | Trạng thái cờ kết nối (SF, S0, REJ, RSTO) | Phân tích tổ hợp `tcp.flags`, `tcp.state`, `pkts_toclient` |
| `src_bytes` | Byte gửi từ máy nguồn lên máy đích | `flow.bytes_toserver` |
| `dst_bytes` | Byte máy đích phản hồi về máy nguồn | `flow.bytes_toclient` |
| `count` | Số kết nối đến cùng IP đích trong 2 giây | Bộ đếm cửa sổ trượt thời gian 2 giây |
| `srv_count` | Số kết nối đến cùng cổng dịch vụ trong 2 giây | Bộ đếm cửa sổ trượt thời gian 2 giây |
| `serror_rate` | Tỷ lệ kết nối không có phản hồi SYN (S0) | Cửa sổ trượt 2 giây |
| `diff_srv_rate` | Tỷ lệ quét nhiều dịch vụ khác nhau | Cửa sổ trượt 2 giây (Dấu hiệu Port Scan) |
| `dst_host_count` | Số kết nối đến máy đích trong 100 pkt gần nhất | Cửa sổ trượt 100 kết nối |

---

## 📁 Cấu Trúc Thư Mục Dự Án

```
suricata_ml_ids/
├── monitor.py                 # CLI giám sát và tích hợp tương quan cảnh báo
├── train_system_ids.py        # Kịch bản huấn luyện mô hình ML giám sát mạng
├── traffic_generator.py       # Bộ phát sinh lưu lượng kiểm thử (Benign & Attacks)
├── README.md                  # Tài liệu kiến trúc và hướng dẫn vận hành
├── ids_core/                  # Nhân thư viện xử lý và phát hiện
│   ├── config.py              # Cấu hình tham số, nhãn, schema đặc trưng
│   ├── suricata_parser.py     # Bộ phân tích eve.json & tính toán cửa sổ trượt
│   ├── suricata_engine.py     # Điều khiển Suricata 8.0 trong WSL Kali
│   ├── hybrid_detector.py     # Bộ tương quan hợp nhất (Suricata + ML)
│   ├── bundle.py              # Đóng gói và tải model pipeline
│   ├── features.py            # Tiền xử lý (One-Hot, Scaler, log1p)
│   ├── models.py              # Khởi tạo thuật toán phân lớp
│   ├── drift.py               # Kiểm soát concept drift theo chỉ số PSI
│   └── metrics.py             # Đánh giá độ chính xác và tối ưu ngưỡng FPR
├── dashboard/                 # Giao diện Web Dashboard thời gian thực
│   ├── server.py              # Server API nhẹ (Python standard http.server)
│   └── index.html             # Giao diện giám sát Dark-Theme trực quan
├── data/nsl-kdd/              # Tập dữ liệu huấn luyện mẫu
└── outputs/                   # Kết quả mô hình và log cảnh báo
    ├── models/                # File joblib model đã đóng gói
    └── hybrid_alerts.jsonl    # Log cảnh báo thời gian thực dạng JSON Lines
```
