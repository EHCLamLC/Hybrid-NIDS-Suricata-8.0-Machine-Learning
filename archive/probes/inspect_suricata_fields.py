"""Liet ke moi truong Suricata cung cap trong flow event, de thiet ke feature moi.

Chay tren mot log nho da co san, khong goi Suricata, khong ton thoi gian.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path.cwd()
EVE = ROOT / "outputs" / "suricata_logs" / "pcap_02-ssh-bruteforce" / "eve.json"

top = Counter()
flow_keys = Counter()
tcp_keys = Counter()
samples = defaultdict(list)

n = 0
with EVE.open(encoding="utf-8", errors="replace") as f:
    for line in f:
        if '"event_type":"flow"' not in line:
            continue
        ev = json.loads(line)
        n += 1
        top.update(ev.keys())
        flow_keys.update(ev.get("flow", {}).keys())
        tcp_keys.update(ev.get("tcp", {}).keys())

        for k in ("proto", "app_proto", "ip_v", "flow", "tcp"):
            v = ev.get(k)
            if v is not None and len(samples[k]) < 2:
                samples[k].append(v)

print(f"so flow event doc duoc: {n:,}")
print(f"\nTOP-LEVEL fields ({len(top)}):")
for k, c in sorted(top.items()):
    print(f"  {k:<20} xu ly hien {c}")

print(f"\nflow.* fields ({len(flow_keys)}):")
for k, c in sorted(flow_keys.items()):
    print(f"  {k:<24} xuat hien {c}")

print(f"\ntcp.* fields ({len(tcp_keys)}):")
for k, c in sorted(tcp_keys.items()):
    print(f"  {k:<24} xuat hien {c}")

print("\nvi du:")
for k, v in samples.items():
    print(f"  {k}: {json.dumps(v, ensure_ascii=False)[:200]}")
