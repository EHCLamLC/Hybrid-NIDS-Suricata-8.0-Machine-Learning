"""Lightweight Web Dashboard Server for Suricata + ML Hybrid IDS.

Zero external dependencies - built using Python's standard http.server.
Provides real-time API endpoints and an interactive frontend dashboard.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ids_core import config as C
from ids_core.suricata_engine import SuricataEngine


PORT = 8088
DASHBOARD_DIR = Path(__file__).resolve().parent
ALERTS_FILE = C.OUT_DIR / "hybrid_alerts.jsonl"


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DASHBOARD_DIR), **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/api/status":
            self.send_json_response(self._get_status())
        elif parsed.path == "/api/alerts":
            self.send_json_response(self._get_alerts())
        elif parsed.path == "/api/stats":
            self.send_json_response(self._get_stats())
        else:
            super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/trigger_traffic":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8") if length else "{}"
            try:
                data = json.loads(body)
            except Exception:
                data = {}
            scenario = data.get("scenario", "all")

            # Run in background
            def run_traffic():
                cmd = [sys.executable, str(ROOT / "traffic_generator.py"), scenario]
                subprocess.run(cmd)

            t = threading.Thread(target=run_traffic, daemon=True)
            t.start()
            self.send_json_response({"status": "started", "scenario": scenario})
        else:
            self.send_error(404, "Endpoint not found")

    def send_json_response(self, data: dict | list):
        payload = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(payload)

    def _get_status(self) -> dict:
        engine = SuricataEngine()
        ver = engine.get_version()
        rules = engine.get_rules_count()
        return {
            "suricata_version": ver,
            "rules_count": rules,
            "ml_model": "RandomForest Classifier (41 Flow Features)",
            "status": "operational",
            "alerts_file": str(ALERTS_FILE),
        }

    def _get_alerts(self, limit: int = 100) -> list:
        if not ALERTS_FILE.exists():
            return []
        alerts = []
        try:
            with open(ALERTS_FILE, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            alerts.append(json.loads(line))
                        except Exception:
                            pass
        except Exception:
            return []
        return alerts[-limit:][::-1]  # Most recent first

    def _get_stats(self) -> dict:
        alerts = self._get_alerts(limit=5000)
        stats = {
            "total_alerts": len(alerts),
            "by_fusion": {"CORROBORATED_ATTACK": 0, "ZERO_DAY_ANOMALY": 0, "SIGNATURE_MATCH": 0},
            "by_category": {"DoS": 0, "Probe": 0, "R2L": 0, "U2R": 0, "normal": 0},
            "by_severity": {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0},
            "recent_count": len(alerts),
        }
        for a in alerts:
            f_type = a.get("fusion_type")
            if f_type in stats["by_fusion"]:
                stats["by_fusion"][f_type] += 1

            cat = a.get("ml_category", "normal")
            if cat in stats["by_category"]:
                stats["by_category"][cat] += 1
            else:
                stats["by_category"][cat] = 1

            sev = a.get("final_severity", "MEDIUM")
            if sev in stats["by_severity"]:
                stats["by_severity"][sev] += 1
            else:
                stats["by_severity"][sev] = 1

        return stats


def run_dashboard_server(port: int = PORT):
    server = HTTPServer(("0.0.0.0", port), DashboardHandler)
    print(f"\n[+] Hybrid IDS Web Dashboard running at: http://localhost:{port}")
    print(f"[+] Serving status and alert feeds from {ALERTS_FILE}")
    print(f"[+] Press Ctrl+C to stop server.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[!] Dashboard server stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    run_dashboard_server(port)
