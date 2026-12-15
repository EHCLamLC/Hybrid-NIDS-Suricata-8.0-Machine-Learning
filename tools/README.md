# Thư Mục tools: Công Cụ Thẩm Định Thực Nghiệm & Đo Đạc Khoa Học

Thư mục này chứa các tiện ích phân tích chuyên sâu, kiểm định tính toàn vẹn của thuật toán, kiểm tra rò rỉ dữ liệu (data leakage) và thẩm định kết quả theo các chuẩn mực khoa học nghiêm ngặt.

---

## 1. Danh Sách & Chức Năng Các Công Cụ

### `check_threshold_helper.py` (Kiểm Thử Thuật Toán Tối Ưu Ngưỡng Quyết Định)
* **Chức năng**:
  * Kiểm thử độc lập hàm `choose_threshold_at_fpr` bằng dữ liệu giả lập có kiểm soát (synthetic test cases).
  * Đảm bảo thuật toán luôn lựa chọn đúng ngưỡng có Recall cao nhất mà vẫn tôn trọng giới hạn ngân sách cảnh báo giả (`FPR <= max_fpr`), không bị ảnh hưởng bởi các trường hợp biên (edge cases).
* **Cách chạy**:
  ```powershell
  python tools/check_threshold_helper.py
  ```

### `check_tuple_overlap.py` (Đo Lường Trùng Lặp 5-Tuple & Kiểm Tra Rò Rỉ Dữ Liệu)
* **Chức năng**:
  * Định lượng mức độ giao thoa giữa các phiên kết nối mạng 5-Tuple (`(src_ip, src_port, dst_ip, dst_port, proto)`) giữa các tệp capture khác nhau (chẳng hạn như giữa capture sạch CTU Benign và capture tấn công CTU Donbot).
  * Cung cấp bằng chứng thực nghiệm giải thích vì sao phải gom nhóm 5-Tuple trước khi chia Train / Validation / Test: Nếu chia ngẫu nhiên từng dòng, các luồng có cùng 5-Tuple sẽ rơi vào cả tập Train và Test, dẫn tới hiện tượng rò rỉ thông tin (Data Leakage) làm sai lệch kết quả.
* **Cách chạy**:
  ```powershell
  python tools/check_tuple_overlap.py
  ```

### `compare_bundles.py` (So Sánh Hiệu Năng Giữa Các Phiên Bản Mô Hình)
* **Chức năng**:
  * Đặt 2 mô hình đã đóng gói (Bundle A và Bundle B, ví dụ mô hình ngân sách FPR 2% đối đầu mô hình FPR 5%) lên cùng một bàn cân thực nghiệm.
  * Đánh giá song song trên cùng một tập kiểm thử, phân rã chi tiết hiệu quả phát hiện trên từng phân khúc dữ liệu: CIC-IDS2017, CTU Benign, CTU Donbot, và Neris Botnet.
* **Cách chạy**:
  ```powershell
  python tools/compare_bundles.py --a "outputs/models/system_traffic_ids_v5_optimal.joblib" --b "outputs/models/system_traffic_ids.joblib"
  ```

### `honest_protocol.py` (Quy Trình Đo Đạc Khách Quan Theo Chuẩn Khoa Học)
* **Chức năng**:
  * Triển khai giao thức đo đạc minh bạch (Honest Evaluation Protocol):
    1. Chia dữ liệu theo cụm 5-Tuple thành 3 tập riêng biệt: Train, Validation và Test.
    2. Lựa chọn ngưỡng phát hiện tối ưu duy nhất trên tập Validation.
    3. Đánh giá kiểm thử trên tập dữ liệu hoàn toàn mới (Neris Botnet - khác hạ tầng mạng, khác năm thu thập) đúng **MỘT LẦN DUY NHẤT** với ngưỡng đã chốt, tuyệt đối không tinh chỉnh lại ngưỡng sau khi thấy kết quả test.
* **Cách chạy**:
  ```powershell
  python tools/honest_protocol.py
  ```

### `multiseed_operating_point.py` (Quét Đa Hạt Giống Đánh Giá Độ Ổn Định)
* **Chức năng**:
  * Thay vì chỉ báo cáo một con số đơn lẻ từ một lần chạy ngẫu nhiên may mắn (cherry-picking), công cụ này tự động lặp lại quy trình chia tập, huấn luyện và đánh giá trên $N$ hạt giống ngẫu nhiên (Random Seeds).
  * Xuất khoảng tin cậy thống kê (Giá trị nhỏ nhất - Min, Trung vị - Median, Giá trị lớn nhất - Max) cho cả Detection Rate và False Positive Rate, chứng minh tính bền vững của mô hình.
* **Cách chạy**:
  ```powershell
  python tools/multiseed_operating_point.py --seeds 5
  ```

---

## 2. Ý Nghĩa Trong Báo Cáo & Khóa Luận
Các công cụ trong thư mục này là bằng chứng thực nghiệm quan trọng phục vụ cho Chương 4 (Đánh giá thực nghiệm) trong báo cáo khoa học, chứng minh tính trung thực, phương pháp luận chặt chẽ và khả năng loại trừ hoàn toàn hiện tượng quá khớp (overfitting) hay rò rỉ dữ liệu.
