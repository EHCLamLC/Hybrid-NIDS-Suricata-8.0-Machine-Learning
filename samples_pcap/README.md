# Thư Mục samples_pcap: Bộ Mẫu Lưu Lượng Tấn Công & Kiểm Thử Mạng (Curated Sample PCAPs)

Thư mục này lưu trữ **30 tệp PCAP mẫu tinh gọn** (tổng dung lượng chỉ **16.84 MB**) được chọn lọc kỹ lưỡng từ các bộ dữ liệu an ninh mạng quốc tế và các cuộc tấn công thực tế (CVEs, WebShell, Botnet, Exploit Kits).

Toàn bộ các tệp mẫu trong thư mục này được nhận diện tự động và hiển thị trong danh mục lựa chọn của giao diện Web SOC Dashboard (`dashboard/server.py`).

---

## 1. Bảng Danh Mục Phân Loại 30 Mẫu PCAP

### Nhóm 1: Tấn Công Khai Thác Từ Xa & Giao Thức Mạng (R2L / SMB Exploits)
* **`eternalblue-success-unpatched-win7.pcap`** (347 KB): Tấn công khai thác lỗ hổng bảo mật nghiêm trọng MS17-010 (EternalBlue) trên hệ điều hành Windows 7 chưa vá bản sửa lỗi.
* **`eternalromance-doublepulsar-meterpreter.pcap`** (1.59 MB): Khai thác kết hợp EternalRomance với backdoor DoublePulsar để tiêm tải trọng Meterpreter qua giao thức SMB.
* **`eternalromance-success-2008r2.pcap`** (35 KB): Tấn công khai thác thành công EternalRomance nhắm vào máy chủ Windows Server 2008 R2.
* **`doublepulsar-backdoor-connect-win7.pcap`** (14 KB): Lưu lượng kết nối và điều khiển cửa sau mức hạt nhân (Kernel Ring 0) của mã độc DoublePulsar.

### Nhóm 2: Tấn Công Ứng Dụng Web, RCE & Mã Độc WebShell (Web Exploitation)
* **`fastjson1224ldapGetShell.pcap`** (15 KB): Khai thác lỗ hổng giải tuần tự hóa FastJSON qua giao thức JNDI/LDAP để chiếm quyền điều khiển máy chủ.
* **`fastjsonTemplatesReverseShell.pcap`** (8 KB): Khai thác FastJSON bằng kỹ thuật nạp bytecode `TemplatesImpl` mở kết nối Reverse Shell về máy tấn công.
* **`shiro-cve-2016-4437.pcap`** (345 KB): Khai thác lỗ hổng Apache Shiro RememberMe Deserialization RCE.
* **`nacos_zero_rce.pcap`** (149 KB): Tấn công vượt qua cơ chế xác thực và thực thi mã từ xa (RCE) trên dịch vụ Alibaba Nacos.
* **`thinkphp5.x_rce_system_id_whoami.pcap`** (189 KB): Khai thác lỗ hổng định tuyến ThinkPHP 5.x thực thi trực tiếp các lệnh hệ điều hành (`id`, `whoami`).
* **`dvwa-sqli-writeWebShell.pcap`** (4 KB): Tấn công SQL Injection lợi dụng câu lệnh `INTO OUTFILE` để ghi mã độc WebShell ra thư mục web.
* **`phpmyadmin-weakpass-sqli-shell.pcap`** (367 KB): Chuỗi tấn công dò mật khẩu phpMyAdmin, khai thác SQLi và đẩy tải trọng WebShell lên máy chủ.
* **`tomcat-weakpass-uploadWar.pcap`** (89 KB): Đăng nhập trái phép Apache Tomcat Manager bằng thông tin xác thực yếu và triển khai ứng dụng độc hại `.war`.
* **`weblogic-weakpasswd-deploywar.pcap`** (790 KB): Vét cạn giao diện quản trị Oracle WebLogic Console và tải lên tệp chiến dịch độc hại.
* **`tongdaOA-fu-fli-webshell.pcap`** (16 KB): Lợi dụng lỗi tải lên tệp tin tùy ý (Arbitrary File Upload) trên hệ thống phần mềm Tongda OA.
* **`xxl-job-weakpass-glue-reverseshell.pcap`** (162 KB): Tấn công bảng điều khiển lập lịch XXL-Job thực thi mã kịch bản Glue mở Reverse Shell.
* **`behinder4.0_default_aes.pcap`** (176 KB): Lưu lượng phiên kết nối của công cụ WebShell hiện đại Behinder v4.0 sử dụng cơ chế mã hóa AES chống soi gói tin thô.
* **`bashreverseShell.pcap`** (5 KB): Phiên tương tác dòng lệnh Linux Bash Reverse Shell được thiết lập từ xa.
* **`mssql-xpcmdshell-whoami.pcap`** (13 KB): Leo thang đặc quyền cơ sở dữ liệu Microsoft SQL Server thông qua thủ tục mở rộng `xp_cmdshell`.

### Nhóm 3: Lưu Lượng Mã Độc Tự Động & Bộ Khai Thác (Malware & Exploit Kits)
* **`2013-06-18-Neutrino-EK-traffic.pcap`** (209 KB): Lưu lượng lây nhiễm mã độc tự động từ bộ công cụ khai thác Neutrino Exploit Kit.
* **`2013-07-08-DotkaChef-EK-traffic.pcap`** (578 KB): Lưu lượng lừa đảo trình duyệt và tải mã độc của bộ khai thác DotkaChef.
* **`2013-07-21-Blackhole-EK-traffic.pcap`** (1.02 MB): Lưu lượng tấn công điển hình của bộ khai thác mạng nổi tiếng Blackhole Exploit Kit.

### Nhóm 4: Mạng Botnet & Kênh Điều Khiển Ẩn (Botnet & C2 / Exfiltration)
* **`ctu13_donbot_attack.pcap`** (5.04 MB): Lưu lượng tấn công thực tế của biến thể Botnet Donbot (quét cổng hàng loạt và phát tán thư rác) từ bộ dữ liệu CTU-13.
* **`ctu13_normal_benign.pcap`** (2.46 MB): Lưu lượng mạng người dùng bình thường sạch 100% tại Đại học Kỹ thuật Séc (dùng làm đối chứng đo tỷ lệ báo oan FPR).
* **`cmds_over_dns_txt_queries.pcap`** (35 KB): Kênh điều khiển C2 và trích xuất dữ liệu ngầm (DNS Tunneling / Data Exfiltration) thông qua các bản ghi DNS TXT.

### Nhóm 5: Dò Quét & Thử Sai Mật Khẩu (Reconnaissance & Brute-Force)
* **`appscan.pcap`** (1.84 MB): Lưu lượng quét lỗ hổng ứng dụng web toàn diện sinh ra từ công cụ kiểm thử chuyên nghiệp IBM AppScan.
* **`nbtscan.pcap`** (11 KB): Dò quét thu thập thông tin dịch vụ NetBIOS qua cổng UDP 137 trên dải mạng cục bộ.
* **`02-ssh-bruteforce.pcap`** (7 KB): Chuỗi kết nối thử sai mật khẩu hàng loạt qua giao thức SSH (cổng 22).
* **`bruteforce.pcap`** (54 KB): Tấn công vét cạn thông tin đăng nhập tài khoản người dùng dịch vụ mạng.

### Nhóm 6: Bộ Kiểm Thử Đa Hình Thái Tấn Công (Comprehensive Benchmarks)
* **`final_random_exam.pcap`** (1.18 MB): Bộ kiểm tra mù độc lập (Novel Multi-Attack Benchmark), kết hợp nhiều đợt tấn công tinh vi không báo trước nhãn nhằm thẩm định độ nhạy mô hình.
* **`network_intrusion_test.pcap`** (178 KB): Bộ dữ liệu kiểm thử tổng hợp tiêu chuẩn với 936 luồng mạng (kết hợp tấn công DoS, PortScan, Brute-force có nhãn Ground Truth xác thực).

---

## 2. Thư Mục Phụ `ctu13_new/`
* Chứa thư mục con `eve/` gồm các file nhật ký sự kiện `eve.json` đã phân tích sẵn của bộ dữ liệu CTU-13 (`donbot_eve.json`, `normal_eve.json`, `normal_benign_ctu13_eve.json`), cho phép chạy đánh giá kiểm thử trực tiếp mà không cần chạy lại Suricata.

---

## 3. Hướng Dẫn Sử Dụng
* **Trên Web SOC Dashboard**: Khởi chạy `python dashboard/server.py`, mở `http://localhost:8088`, bấm vào menu danh sách thả xuống **"Mẫu PCAP có sẵn"** để chọn bất kỳ mẫu nào và bấm nút **"Phân Tích PCAP"**.
* **Bằng Dòng Lệnh (CLI)**:
  ```powershell
  # Phân tích một mẫu bằng công cụ đánh giá ngoại mạng
  python 2_detection/eval_external.py samples_pcap/fastjson1224ldapGetShell.pcap --label r2l
  ```
