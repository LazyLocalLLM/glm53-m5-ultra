"""Zero-overhead macOS M5 Ultra system, memory, GPU, thermal, and run health monitor.

Works standalone to check uptime, swap, iogpu.wired_limit_mb, memory pressure,
DiagnosticReports, and unified kernel/IOGPU logs. Pass --run-dir to also inspect
live sensor logs (launches/*/sensors.jsonl) and benchmark progress/summary files.
"""
import argparse
from datetime import datetime
import glob
import json
import os
from pathlib import Path
import subprocess
import time


def run(cmd, timeout=15):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception as e:
        return f"ERR: {e}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional benchmark output directory containing launches/*/sensors.jsonl, status.json, or summary.json",
    )
    p.add_argument(
        "--window-mins",
        type=int,
        default=30,
        help="Lookback window in minutes for macOS unified kernel/IOGPU log scan (default: 30)",
    )
    args = p.parse_args()

    alerts = []
    now = time.time()
    print(f"=== HEALTH CHECK {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")

    # 1. Uptime, swap, memory pressure, wired limit
    up = run(["uptime"])
    sw = run(["/usr/sbin/sysctl", "-n", "vm.swapusage"])
    wl = run(["/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb"])
    mp = run(["memory_pressure", "-Q"])
    free_pct = None
    for line in mp.splitlines():
        if "free percentage" in line.lower():
            try:
                free_pct = int(line.split(":")[-1].strip().rstrip("%"))
            except ValueError:
                pass
    print(f"Uptime: {up}")
    print(f"Wired limit: {wl} MB | Swap: {sw} | Memory free: {free_pct}%")
    try:
        if int(wl) < 495000:
            alerts.append(f"LOW_WIRED_LIMIT: {wl} MB (< 495000 MB)")
    except ValueError:
        pass
    if free_pct is not None and free_pct < 5:
        alerts.append(f"LOW_MEMORY_FREE: {free_pct}%")
    if "used =" in sw:
        try:
            used_str = sw.split("used =")[1].split()[0]
            used_mb = float(used_str.rstrip("M")) if used_str.endswith("M") else float(used_str.rstrip("G")) * 1024
            if used_mb > 4096:
                alerts.append(f"HIGH_SWAP: {used_str}")
        except Exception:
            pass

    # 2. Panic / crash / GPU reset reports in last 2 hours
    recent_reports = []
    for base in ("/Library/Logs/DiagnosticReports", str(Path.home() / "Library/Logs/DiagnosticReports")):
        if not os.path.isdir(base):
            continue
        for entry in os.scandir(base):
            try:
                age_s = now - entry.stat().st_mtime
            except OSError:
                continue
            name = entry.name
            if age_s <= 7200 and any(
                k in name.lower() for k in ("panic", "reset", "gpu", "watchdog", "tensorfold", "python", "omlx")
            ):
                recent_reports.append((int(age_s), entry.path))
    if recent_reports:
        for age, path in sorted(recent_reports):
            print(f"RECENT REPORT ({age}s ago): {path}")
            if any(k in path.lower() for k in ("panic", "reset", "watchdog", "tensorfold", "omlx")):
                alerts.append(f"DIAG_REPORT: {Path(path).name}")
    else:
        print("DiagnosticReports (last 2h): clean (0 panic/GPU/engine crashes)")

    # 3. Unified kernel / IOGPU / AGX / jetsam / thermal error log scan
    pred = (
        '(process == "kernel" OR subsystem BEGINSWITH "com.apple.gpu" OR subsystem BEGINSWITH "com.apple.iogpu") AND '
        '(eventMessage CONTAINS[c] "GPU Reset" OR eventMessage CONTAINS[c] "page fault" '
        'OR eventMessage CONTAINS[c] "ECC error" OR eventMessage CONTAINS[c] "memorystatus: killing" '
        'OR eventMessage CONTAINS[c] "panic" OR eventMessage CONTAINS[c] "GPU hang" OR eventMessage CONTAINS[c] "watchdog")'
    )
    klog = run(["log", "show", "--last", f"{args.window_mins}m", "--style", "compact", "--predicate", pred], timeout=20)
    klines = [l for l in klog.splitlines() if l.strip() and not l.startswith(("Filtering", "Timestamp"))]
    if klines:
        print(f"Kernel/GPU hardware log hits (last {args.window_mins}m): {len(klines)}")
        for l in klines[-8:]:
            print("  ", l[:220])
        alerts.append(f"KERNEL_GPU_LOG_HITS: {len(klines)}")
    else:
        print(f"Kernel/IOGPU/jetsam log (last {args.window_mins}m): clean (0 hits)")

    # 4. Optional live run inspection (--run-dir)
    if args.run_dir is not None:
        run_dir = args.run_dir.resolve()
        launches = sorted((run_dir / "launches").glob("*/sensors.jsonl")) if (run_dir / "launches").is_dir() else []
        if launches:
            latest_s = launches[-1]
            try:
                with latest_s.open("rb") as f:
                    f.seek(max(0, f.seek(0, os.SEEK_END) - 16384))
                    lines = [l for l in f.read().splitlines() if l.strip()]
                rec = None
                for raw_line in reversed(lines):
                    try:
                        rec = json.loads(raw_line)
                        break
                    except json.JSONDecodeError:
                        continue
                if rec is not None:
                    age = now - rec.get("t", now)
                    dies = [v for k, v in (rec.get("temps") or {}).items() if k.startswith("PMU tdie")]
                    max_die = max(dies) if dies else None
                    cltm = (rec.get("gpu_states") or {}).get("GPU_CLTM")
                    pressure = rec.get("pressure")
                    die_s = f"{max_die:.2f}C" if max_die is not None else "n/a"
                    print(f"Latest sensor ({age:.1f}s ago): max_die={die_s} | pressure={pressure} | GPU_CLTM={cltm}")
                    if max_die is not None and max_die > 95.0:
                        alerts.append(f"HIGH_DIE_TEMP: {max_die:.1f}C")
                    if cltm and any(k != "NO_CLTM" and v > 0 for k, v in cltm.items()):
                        alerts.append(f"THERMAL_THROTTLE: {cltm}")
            except Exception as e:
                print(f"Sensor parse error: {e}")

        st_path = run_dir / "status.json"
        if st_path.is_file():
            st = json.loads(st_path.read_text())
            print(f"Run status: stage={st.get('stage')} arm={st.get('arm')} item={st.get('item')} time={st.get('time')}")

        answers_dir = run_dir / "answers"
        if answers_dir.is_dir():
            counts = []
            for arm_dir in sorted(p for p in answers_dir.iterdir() if p.is_dir()):
                n_rec = len(glob.glob(str(arm_dir / "mmlu/[0-9]*.json"))) + len(glob.glob(str(arm_dir / "[0-9]*.json")))
                counts.append(f"{arm_dir.name}={n_rec}")
            if counts:
                print("Receipts saved: " + " | ".join(counts))

        sum_path = run_dir / "summary.json"
        if sum_path.is_file():
            sm = json.loads(sum_path.read_text())
            if "completed_pairs" in sm and sm["completed_pairs"] > 0 and "engines" in sm:
                cp = sm["completed_pairs"]
                sv = sm["engines"].get("opt_v8b")
                ss = sm["engines"].get("stock")
                if sv and ss:
                    print(
                        f"Matched pairs={cp} | opt-v8b={sv['correct']}/{cp} ({sv['accuracy_pct']:.2f}%, {sv['median_decode_tps']:.2f} tok/s) "
                        f"vs oMLX={ss['correct']}/{cp} ({ss['accuracy_pct']:.2f}%, {ss['median_decode_tps']:.2f} tok/s) "
                        f"| delta={sm['v8b_minus_stock_pp']:.2f} pp (W={sm['v8b_only_correct']} L={sm['stock_only_correct']} p={sm['exact_mcnemar_p']:.4f})"
                    )
            elif "n" in sm and "correct" in sm:
                print(f"Summary: {sm['correct']}/{sm['n']} ({sm.get('accuracy_pct', 0.0):.2f}%)")

    if alerts:
        print("ALERTS:", " | ".join(alerts))
    else:
        print("HEALTH: ALL CLEAR")


if __name__ == "__main__":
    main()
