#!/usr/bin/env python3
"""gate3_fake.py: a fake sysfs tree for dry-running evalh.py's GATE 3 watcher (no GPU, no real counters touched).

  gate3_fake.py init DIR                      copy the 14 devices' aer_dev_* and link speed/width files from /sys
  gate3_fake.py bump DIR DEV FILE COUNTER N   add N to COUNTER in DIR/0000:DEV/FILE (and its TOTAL_* line)
  gate3_fake.py link DIR DEV WIDTH            change the link width of DEV

Use with: evalh.py run ... --gate3-root DIR/devices --gate3-dir DIR/snaps (never the real m4/snaps).
"""
import pathlib
import shutil
import sys

DEVS = ["00:01.3", "02:00.0", "03:00.0", "03:08.0", "04:00.0", "05:00.0", "00:03.1", "08:00.0", "09:00.0",
        "09:08.0", "0a:00.0", "0b:00.0", "00:03.2", "0c:00.0"]
FILES = ["aer_dev_correctable", "aer_dev_nonfatal", "aer_dev_fatal", "current_link_speed", "current_link_width"]
TOTAL = {"aer_dev_correctable": "TOTAL_ERR_COR", "aer_dev_nonfatal": "TOTAL_ERR_NONFATAL",
         "aer_dev_fatal": "TOTAL_ERR_FATAL"}

cmd, root = sys.argv[1], pathlib.Path(sys.argv[2])
dev = root / "devices"
if cmd == "init":
    (root / "snaps").mkdir(parents=True, exist_ok=True)
    for d in DEVS:
        t = dev / ("0000:" + d)
        t.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            try:
                shutil.copyfile("/sys/bus/pci/devices/0000:%s/%s" % (d, f), t / f)
            except OSError:
                (t / f).write_text("")
    print("fake tree", dev)
elif cmd == "bump":
    d, f, counter, n = sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
    p = dev / ("0000:" + d) / f
    out = []
    for ln in p.read_text().splitlines():
        k = ln.split()
        if len(k) == 2 and k[0] in (counter, TOTAL[f]):
            ln = "%s %d" % (k[0], int(k[1]) + n)
        out.append(ln)
    p.write_text("\n".join(out) + "\n")
    print("bumped", d, f, counter, "+%d" % n)
elif cmd == "link":
    (dev / ("0000:" + sys.argv[3]) / "current_link_width").write_text(sys.argv[4] + "\n")
    print("link width of", sys.argv[3], "->", sys.argv[4])
