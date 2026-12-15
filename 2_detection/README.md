# Thư Mục 2_detection: Đánh Giá & Phân Tích Phát Hiện Tấn Công

Thư mục này chứa các kịch bản thực thi suy luận học máy (inference), thẩm định chéo ngoại mạng (cross-dataset validation), và kiểm tra độ chính xác theo các tiêu chuẩn thực nghiệm khoa học.

---

## 1. Danh Sách & Chức Năng Các File

### `classify_raw_log.py` (Phân loại trực tiếp từ tệp nhật ký thô)
* **Chức năng**:
  * Nhận đầu vào là file log mạng thô (chẳng hạn như `eve.json` của Suricata hoặc log luồng Zeek).
  * Trích xuất các đặc trưng dòng mạng on-the-fly mà không cần lưu trung gian.
  * Nạp mô hình học máy đã huấn luyện để phân loại từng luồng và in ra danh sách cảnh báo thời gian thực kèm nhãn tấn công và điểm số bất thường (anomaly score).
* **Cách dùng**:
  ```powershell
  python 2_detection/classify_raw_log.py "outputs/suricata_logs/pcap_02-ssh-bruteforce/eve.json"
  python 2_detection/classify_raw_log.py "eve.json" --threshold 0.72
  ```

### `eval_benchmark.py` (Chấm điểm phân rã theo từng miền dữ liệu)
* **Chức năng**:
  * Khắc phục hiện tượng "số liệu ảo" khi gộp chung tập kiểm tra: Nếu tính chung, các đòn tấn công áp đảo (như DoS/Probe của CIC-IDS2017) sẽ kéo độ chính xác lên trên 99%, che giấu việc mô hình hoạt động thế nào trên dữ liệu mới.
  * Tách bạch và báo cáo độc lập các chỉ số (Accuracy, Precision, Recall, F1) theo từng nguồn dữ liệu: **CIC**, **CTU Benign**, và **CTU Donbot**.
* **Cách dùng**:
  ```powershell
  python 2_detection/eval_benchmark.py
  ```

### `eval_ctu13_botnet.py` (Thẩm định khoa học nghiêm ngặt trên CTU-13 Botnet)
* **Chức năng**:
  * Đánh giá khả năng tổng quát hóa của mô hình trên lưu lượng botnet ngoại mạng CTU-13 (Neris / Donbot) theo 5 tiêu chuẩn thực nghiệm khắt khe:
    1. Kiểm tra mã băm SHA256 xác thực tính toàn vẹn của tệp capture.
    2. Khớp luồng 1-kèm-1 duy nhất (1-to-1 flow matching), tính đúng chiều luồng, loại bỏ va chạm mơ hồ.
    3. Ánh xạ nhãn chuẩn hóa theo đặc tả chính thức CTU-13 (`From-Botnet`, `From-Normal`).
    4. Xuất ma trận nhầm lẫn 5 lớp (5-Class Confusion Matrix: Normal, DoS, Probe, R2L, U2R).
    5. Tính toán Macro F1, Weighted F1 song song với đánh giá phân loại nhị phân.
* **Cách dùng**:
  ```powershell
  python 2_detection/eval_ctu13_botnet.py --pcap "samples_pcap/ctu13_donbot_attack.pcap"
  ```

### `eval_external.py` (Công cụ kiểm tra chéo ngoại mạng đa năng)
* **Chức năng**:
  * Đánh giá mô hình trên bất kỳ tệp PCAP, `eve.json` hoặc CSV dòng mạng nào từ bên ngoài.
  * Hỗ trợ 2 chế độ đối chiếu nhãn chuẩn (Ground Truth):
    * **Chế độ 1**: Đối chiếu 5-Tuple và Timestamp với file nhãn chi tiết (`--ground-truth file.binetflow` hoặc `.csv`).
    * **Chế độ 2**: Đối chiếu nhãn mức capture (`--label benign`, `--label dos`, `--label r2l`,...).
* **Cách dùng**:
  ```powershell
  # Đánh giá trên capture lưu lượng sạch của ĐH Séc (CTU Benign)
  python 2_detection/eval_external.py samples_pcap/ctu13_normal_benign.pcap --label normal

  # Đánh giá capture tấn công EternalBlue
  python 2_detection/eval_external.py samples_pcap/eternalblue-success-unpatched-win7.pcap --label r2l
  ```

### `test_accuracy_gate.py` (Kiểm thử ngưỡng đảm bảo chất lượng hệ thống)
* **Chức năng**:
  * Bộ kiểm thử cổng chất lượng tự động (Accuracy Quality Gate).
  * Kiểm tra mô hình có vượt qua ngưỡng phát hiện tối thiểu trên dữ liệu hoàn toàn mới hay không:
    * **Khối A (Donbot held-out)**: Cùng họ botnet, khác host (độ khó vừa).
    * **Khối B (Neris botnet)**: Khác họ botnet, khác năm ghi, khác cấu trúc mạng (độ khó cao).
  * Tích hợp mượt mà với framework kiểm thử phần mềm `pytest`.
* **Cách dùng**:
  ```powershell
  python 2_detection/test_accuracy_gate.py
  python -m pytest 2_detection/test_accuracy_gate.py
  ```

---

## 2. Lưu Ý Khi Đánh Giá
* **Không nhìn duy nhất một chỉ số**: Trong an ninh mạng, một mô hình có Recall 99% nhưng False Positive Rate (FPR) cao sẽ gây ra "bão cảnh báo" (alert fatigue). Các script trong thư mục này luôn đối chiếu song song giữa **Detection Rate** và **FPR**.
* **Mô hình mặc định sử dụng**: Các kịch bản tự động tải mô hình tối ưu `outputs/models/system_traffic_ids.joblib`. Có thể truyền tham số `--model <đường_dẫn>` để kiểm tra các phiên bản mô hình khác.
