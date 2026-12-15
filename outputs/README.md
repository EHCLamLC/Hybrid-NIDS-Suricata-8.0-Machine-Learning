# Thư Mục outputs: Kho Lưu Trữ Dữ Liệu Đầu Ra & Hiện Vật Mô Hình (System Outputs)

Thư mục này là nơi lưu trữ tập trung toàn bộ các hiện vật sinh ra trong suốt vòng đời hoạt động của hệ thống Hybrid NIDS: từ bộ đệm trích xuất đặc trưng, mô hình học máy đã huấn luyện, nhật ký Suricata, đến các biểu đồ phân tích và bảng số liệu thực nghiệm.

---

## 1. Cấu Trúc Các Thư Mục Con & Chức Năng

```text
outputs/
├── exports/             # Kết quả phân tích xuất ra từ giao diện Web SOC
├── extracted_flows/     # Bộ đệm (cache) 41 đặc trưng dòng mạng dạng .joblib
├── figures/             # Biểu đồ trực quan hóa (Confusion Matrix, ROC, Drift,...)
├── metrics/             # Báo cáo định lượng JSON/TXT về các chỉ số độ chính xác
├── models/              # Các tệp mô hình học máy đã huấn luyện (Model Bundles)
├── reports/             # Báo cáo đánh giá chuyên sâu (HTML / Markdown)
├── suricata_logs/       # Thư mục nhật ký Suricata (eve.json, fast.log, stats.log)
├── tables/              # Bảng số liệu đối sánh thực nghiệm dạng CSV / LaTeX
├── uploads/             # Tệp PCAP do người dùng tải lên qua giao diện Web SOC
└── hybrid_alerts.jsonl  # Tệp nhật ký cảnh báo an ninh mạng thời gian thực
```

### Chi tiết vai trò từng thành phần:

1. **`models/` (Hiện vật mô hình)**:
   * Chứa các file bundle học máy hoàn chỉnh được huấn luyện bởi [`1_training/train_hybrid_ids.py`](file:///C:/Users/tom/Desktop/đè%20tem/1_training/train_hybrid_ids.py).
   * File quan trọng nhất:
     * `system_traffic_ids.joblib`: Mô hình mặc định phục vụ Web SOC và CLI Monitor.
     * `system_traffic_ids_v5_optimal.joblib`: Phiên bản mô hình tối ưu đã cân bằng ngưỡng xác suất Bayes và chọn ngưỡng tại ngân sách FPR khắt khe.
     * Các phiên bản kiểm chứng ngưỡng khác: `system_traffic_ids_fpr02.joblib` (FPR 2%), `system_traffic_ids_fpr05.joblib` (FPR 5%).

2. **`extracted_flows/` (Bộ nhớ đệm đặc trưng)**:
   * Lưu trữ các dòng mạng 41 đặc trưng đã được trích xuất từ PCAP dưới dạng nén `*_flows.joblib`.
   * Giúp việc huấn luyện lại hoặc kiểm thử mô hình chỉ mất vài giây thay vì phải chạy lại Suricata tốn hàng giờ đồng hồ.

3. **`suricata_logs/` (Nhật ký thực thi Suricata)**:
   * Mỗi khi một tệp PCAP được đưa vào phân tích, Suricata tạo một thư mục con `pcap_<tên_file>/` chứa:
     * `eve.json`: Dòng sự kiện chi tiết dạng JSON (chuẩn Extensible Event Format) gồm thông tin luồng mạng (flow), cảnh báo luật (alert), và thống kê giao thức.
     * `fast.log`: Nhật ký ngắn gọn về các luật cảnh báo đã kích hoạt.
     * `stats.log`: Thống kê tài nguyên, số gói tin xử lý và tỷ lệ rớt gói tin.

4. **`figures/` & `tables/` (Hiện vật trực quan cho báo cáo)**:
   * Chứa các hình ảnh biểu đồ độ phân giải cao phục vụ cho báo cáo khóa luận: Ma trận nhầm lẫn 5 lớp, biểu đồ phân bố xác suất bất thường, biểu đồ so sánh độ trôi dạt dữ liệu (PSI).
   * Chứa các bảng dữ liệu CSV tổng hợp kết quả của các đợt chạy benchmark.

5. **`uploads/` (Vùng đệm người dùng)**:
   * Lưu trữ tạm thời các file PCAP/PCAPNG được tải lên từ nút **"Tải lên PCAP của bạn"** trên Web SOC Dashboard.

6. **`exports/`**:
   * Chứa các tệp kết quả JSON/CSV khi người dùng bấm nút trích xuất dữ liệu sau khi phân tích xong một luồng lưu lượng trên giao diện web.

7. **`hybrid_alerts.jsonl` (Nhật ký cảnh báo tập trung)**:
   * Tệp dòng sự kiện JSON Lines ghi lại toàn bộ các phát hiện bất thường của hệ thống. Mỗi dòng lưu thông tin 5-Tuple, nhãn tấn công, xác suất ML, tín hiệu luật Suricata, và mức độ nghiêm trọng (SEVERITY).

---

## 2. Lưu Ý Quản Trị Hệ Thống
* Thư mục `outputs/` là thư mục sinh dữ liệu tự động (auto-generated).
* Có thể xóa dọn dẹp các thư mục con tạm như `suricata_logs/` hoặc `uploads/` mà không làm ảnh hưởng đến mã nguồn logic của dự án.
* Tuyệt đối **không xóa** thư mục `models/` vì đây là nơi chứa các mô hình học máy đã huấn luyện.
