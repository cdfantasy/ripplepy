"""Unattended driver: wait for the round-3 scan, then run the whole remaining
pipeline (analysis -> proposals -> verification -> 1/8-density run -> compare).

Usage (background):
  python tests/h1_round3_driver.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "h1_full_scan"
PY = sys.executable
LOG = OUT / "round3_pipeline.log"
SCAN = OUT / "round3_scan.h5"
LOW_SCAN = OUT / "round3low_scan.h5"


def log(msg):
    stamp = time.strftime("%H:%M:%S")
    with open(LOG, "a") as f:
        f.write(f"[{stamp}] {msg}\n")
    print(f"[{stamp}] {msg}", flush=True)


def run(args):
    log("run: " + " ".join(args))
    t = time.time()
    with open(LOG, "a") as f:
        r = subprocess.run([PY] + args, stdout=f, stderr=subprocess.STDOUT)
    log(f"  -> exit {r.returncode} in {time.time()-t:.0f} s")
    return r.returncode


def alive():
    r = subprocess.run(["pgrep", "-f", "h1_round3.py --stage compute"],
                       capture_output=True)
    return r.returncode == 0


def main():
    log("driver started")
    t0 = time.time()
    while not SCAN.exists():
        if time.time() - t0 > 14 * 3600:
            log("timeout waiting for the scan"); return
        if not alive() and time.time() - t0 > 300:
            log("compute process gone and no scan file -> abort"); return
        time.sleep(60)
    log(f"scan found ({SCAN.stat().st_size/1e6:.0f} MB)")

    if run(["tests/h1_round3.py", "--stage", "analyze"]) != 0:
        log("analysis failed"); return
    run(["tests/h1_round3.py", "--stage", "verify", "--processes", "8"])

    if run(["tests/h1_round3_low.py", "--stage", "design"]) != 0:
        log("low design failed"); return
    if run(["tests/h1_round3_low.py", "--stage", "compute",
            "--processes", "120"]) != 0:
        log("low compute failed"); return
    if run(["tests/h1_round3_low.py", "--stage", "analyze"]) != 0:
        log("low analysis failed"); return
    run(["tests/h1_round3_low.py", "--stage", "verify", "--processes", "8"])
    run(["tests/h1_round3_compare.py"])
    log("pipeline finished")


if __name__ == "__main__":
    main()
