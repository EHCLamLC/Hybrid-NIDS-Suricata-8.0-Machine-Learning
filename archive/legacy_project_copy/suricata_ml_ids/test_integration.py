import json
from ids_core.suricata_parser import SuricataFlowAggregator
from ids_core.hybrid_detector import HybridDetector

agg = SuricataFlowAggregator()
det = HybridDetector()

# 1. Normal HTTP flow
normal_flow_json = json.dumps({
    "timestamp": "2026-10-22T14:10:00.000000+0700",
    "flow_id": 1001,
    "event_type": "flow",
    "src_ip": "192.168.1.50",
    "src_port": 45123,
    "dest_ip": "192.168.1.1",
    "dest_port": 80,
    "proto": "TCP",
    "app_proto": "http",
    "flow": {
        "pkts_toserver": 10,
        "pkts_toclient": 8,
        "bytes_toserver": 1250,
        "bytes_toclient": 4500,
        "age": 0.8,
        "state": "closed"
    },
    "tcp": {
        "state": "closed",
        "syn": True,
        "ack": True,
        "fin": True
    }
})

parsed_normal = agg.ingest_line(normal_flow_json)
if parsed_normal:
    rec, feat = parsed_normal
    alert = det.evaluate_flow(rec, feat)
    print("Normal Flow Result:")
    print("  Fusion Type:", alert.fusion_type)
    print("  ML Category:", alert.ml_category)
    print("  ML Score   :", alert.ml_score)

# 2. DoS SYN Flood simulation (Burst of SYN packets without ACK)
print("\nSimulating SYN Flood burst...")
dos_flow_json = json.dumps({
    "timestamp": "2026-10-22T14:10:01.000000+0700",
    "flow_id": 1002,
    "event_type": "flow",
    "src_ip": "10.0.0.99",
    "src_port": 61234,
    "dest_ip": "192.168.1.1",
    "dest_port": 80,
    "proto": "TCP",
    "flow": {
        "pkts_toserver": 1,
        "pkts_toclient": 0,
        "bytes_toserver": 60,
        "bytes_toclient": 0,
        "age": 0.01,
        "state": "new"
    },
    "tcp": {
        "state": "syn_sent",
        "syn": True
    }
})

for i in range(30):
    parsed_dos = agg.ingest_line(dos_flow_json)

rec_dos, feat_dos = parsed_dos
alert_dos = det.evaluate_flow(rec_dos, feat_dos)
print("DoS Flow Result:")
print("  Fusion Type:", alert_dos.fusion_type)
print("  ML Category:", alert_dos.ml_category)
print("  ML Severity:", alert_dos.ml_severity)
print("  ML Score   :", alert_dos.ml_score)
print("  ML Reasons :", alert_dos.ml_reasons)

# 3. Port Scan Probe simulation
print("\nSimulating Port Scan (Probe)...")
for p in range(100, 130):
    scan_flow = json.dumps({
        "timestamp": "2026-10-22T14:10:02.000000+0700",
        "flow_id": 2000 + p,
        "event_type": "flow",
        "src_ip": "10.0.0.88",
        "src_port": 50000,
        "dest_ip": "192.168.1.1",
        "dest_port": p,
        "proto": "TCP",
        "flow": {
            "pkts_toserver": 1,
            "pkts_toclient": 0,
            "bytes_toserver": 40,
            "bytes_toclient": 0,
            "age": 0.05,
            "state": "new"
        },
        "tcp": {
            "state": "syn_sent",
            "syn": True
        }
    })
    parsed_scan = agg.ingest_line(scan_flow)

rec_scan, feat_scan = parsed_scan
alert_scan = det.evaluate_flow(rec_scan, feat_scan)
print("Port Scan Probe Result:")
print("  Fusion Type:", alert_scan.fusion_type)
print("  ML Category:", alert_scan.ml_category)
print("  ML Severity:", alert_scan.ml_severity)
print("  ML Score   :", alert_scan.ml_score)
print("  ML Reasons :", alert_scan.ml_reasons)
