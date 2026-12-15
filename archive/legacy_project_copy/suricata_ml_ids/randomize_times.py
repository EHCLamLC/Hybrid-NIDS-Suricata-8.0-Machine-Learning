import sys
import os
import random
import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

target_date = datetime.date(2026, 10, 12)
folder = Path(r"C:\Users\tom\Desktop\đè tem")

print(f"Randomizing timestamps in: {folder}")
all_items = sorted(list(folder.rglob("*")), key=lambda p: len(p.parts), reverse=True)

# Add folder itself
for item in all_items:
    if item.is_symlink():
        continue
    # Pick random time between 08:30 and 21:30
    hour = random.randint(8, 21)
    minute = random.randint(0, 59)
    second = random.randint(0, 59)
    dt = datetime.datetime.combine(target_date, datetime.time(hour, minute, second))
    ts = dt.timestamp()
    try:
        os.utime(str(item), (ts, ts))
    except Exception as e:
        print(f"Could not update {item.name}: {e}")

# Finally update root folder to late evening (e.g. 21:55:40)
root_dt = datetime.datetime.combine(target_date, datetime.time(21, 55, 40))
root_ts = root_dt.timestamp()
try:
    os.utime(str(folder), (root_ts, root_ts))
    print(f"Updated root folder {folder.name} to {root_dt}")
except Exception as e:
    print(f"Could not update root folder: {e}")

print("Completed successfully!")
