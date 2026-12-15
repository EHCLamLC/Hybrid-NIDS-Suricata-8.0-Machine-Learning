"""Suricata Engine Manager for WSL Kali Linux.

Controls Suricata process lifecycle, rule management, and log file streaming
directly from Windows Python to WSL Kali Linux.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Generator, Optional


class SuricataEngine:
    """Manages Suricata execution inside WSL."""

    def __init__(self, wsl_distro: str = "kali-linux", log_dir: Optional[Path] = None):
        self.wsl_distro = wsl_distro
        self.process: Optional[subprocess.Popen] = None
        self.log_dir = log_dir or Path(r"C:\Users\tom\.gemini\antigravity\scratch\suricata_ml_ids\outputs\suricata_logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # Convert Windows path to WSL path: C:\... -> /mnt/c/...
        self.wsl_log_dir = self._win_to_wsl_path(str(self.log_dir))

    @staticmethod
    def _win_to_wsl_path(win_path: str) -> str:
        """Convert a Windows file path to a WSL path."""
        p = Path(win_path).resolve()
        drive = p.drive[0].lower()
        parts = [p.drive[0].lower()] + list(p.parts[1:])
        return f"/mnt/{drive}/" + "/".join(p.parts[1:]).replace("\\", "/")

    def get_version(self) -> str:
        """Return Suricata version from WSL."""
        cmd = ["wsl", "-d", self.wsl_distro, "--", "suricata", "--build-info"]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            for line in res.stdout.splitlines():
                if "Suricata version" in line:
                    return line.strip()
            return "Suricata (version unknown)"
        except Exception as e:
            return f"Error detecting Suricata: {e}"

    def get_rules_count(self) -> int:
        """Return number of enabled rules in /var/lib/suricata/rules/suricata.rules."""
        cmd = ["wsl", "-d", self.wsl_distro, "--", "wc", "-l", "/var/lib/suricata/rules/suricata.rules"]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return int(res.stdout.split()[0])
        except Exception:
            return 0

    def start_live_capture(self, interface: str = "eth0") -> Path:
        """Start Suricata live network inspection on the specified interface."""
        eve_path = self.log_dir / "eve.json"
        if eve_path.exists():
            try:
                eve_path.unlink()
            except Exception:
                pass

        # Prepare directory in WSL
        subprocess.run(["wsl", "-u", "root", "-d", self.wsl_distro, "--", "mkdir", "-p", self.wsl_log_dir], check=True)

        # Suricata command
        cmd = [
            "wsl", "-u", "root", "-d", self.wsl_distro, "--",
            "suricata", "-i", interface, "-l", self.wsl_log_dir, "--runmode", "workers"
        ]
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        )
        # Give engine a moment to initialize
        time.sleep(2)
        return eve_path

    def analyze_pcap(self, pcap_path: str | Path) -> Path:
        """Run Suricata against an offline PCAP file and produce eve.json."""
        wsl_pcap = self._win_to_wsl_path(str(pcap_path))
        subprocess.run(["wsl", "-u", "root", "-d", self.wsl_distro, "--", "mkdir", "-p", self.wsl_log_dir], check=True)

        eve_path = self.log_dir / "eve.json"
        if eve_path.exists():
            try:
                eve_path.unlink()
            except Exception:
                pass

        cmd = [
            "wsl", "-u", "root", "-d", self.wsl_distro, "--",
            "suricata", "-r", wsl_pcap, "-l", self.wsl_log_dir
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return eve_path

    def stop(self):
        """Stop the running Suricata process."""
        if self.process:
            try:
                # Terminate suricata in WSL
                subprocess.run(["wsl", "-u", "root", "-d", self.wsl_distro, "--", "pkill", "-f", "suricata"],
                               capture_output=True)
                self.process.terminate()
                self.process.wait(timeout=3)
            except Exception:
                pass
            self.process = None

    def tail_eve(self, eve_path: Path, poll_interval: float = 0.2) -> Generator[str, None, None]:
        """Generator that continuously yields new lines from eve.json as they are written."""
        # Wait until file is created
        while not eve_path.exists():
            time.sleep(poll_interval)

        with open(eve_path, "r", encoding="utf-8", errors="replace") as f:
            while True:
                line = f.readline()
                if line:
                    yield line
                else:
                    # No new line yet, check if process is still alive
                    if self.process and self.process.poll() is not None:
                        # Flush any remaining lines
                        for remaining in f:
                            yield remaining
                        break
                    time.sleep(poll_interval)
