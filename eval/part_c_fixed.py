"""Collect fixed-five M5 trials on a dedicated USB tablet with the timing app foreground."""
import argparse
import json
import re
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from run_trials import adb, dump_ui

PKG = "com.sign2speak.app.perf"
START = "清空并开始新一轮测量"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--wifi-cycles", type=int, default=0,
                        help="Instead of steady trials, toggle tablet Wi-Fi off/on N times. USB only.")
    parser.add_argument("--restore-seconds", type=int, default=12,
                        help="Seconds after Wi-Fi is enabled before the next submission")
    args = parser.parse_args()
    if args.reps < 1 or args.wifi_cycles < 0 or args.restore_seconds < 0:
        parser.error("Invalid repetition count")

    def shell(*cmd):
        result = adb(args.adb, args.device, "shell", *cmd)
        result.check_returncode()
        return result.stdout.strip()

    def focus():
        if not any("mCurrentFocus=" in line and PKG + "/" in line
                   for line in shell("dumpsys", "window").splitlines()):
            raise RuntimeError("Timing app is not focused")

    def controls():
        focus()
        xml = dump_ui(args.adb, args.device)
        buttons = {}
        for node in ET.fromstring(xml[xml.index("<"):]).iter("node"):
            if node.get("package") != PKG:
                continue
            x, y, right, bottom = map(int, re.findall(r"-?\d+", node.get("bounds")))
            buttons[node.get("text")] = (str((x + right)//2), str((y + bottom)//2))
        if not {"MUTE", "REPLAY", "FIXED M5", START} <= buttons.keys():
            raise RuntimeError("Mute the timing app and wait for replay to finish")
        return buttons

    def tap(buttons, name):
        focus()
        shell("input", "tap", *buttons[name])
        time.sleep(.55)

    events = []

    def collect():
        for line in proc.stdout:
            try:
                event = json.loads(line[line.index("{"):])
            except ValueError:
                continue
            if "event" in event:
                events.append(event)

    def trial(folder, mode, index, phase):
        buttons = positions[0]
        start = len(events)
        tap(buttons, START)
        if not any(e["event"] == "trial_start" for e in events[start:]):
            raise RuntimeError("Missing trial marker")
        tap(buttons, "FIXED M5")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if any(e["event"] == "sentence_returned" for e in events[start:]):
                break
            time.sleep(.1)
        time.sleep(.25)
        sample = events[start:]
        with (folder / ("events.ndjson" if index else "warmup.ndjson")).open("a", encoding="utf8") as f:
            for e in sample:
                print(json.dumps(dict(e, phase=phase)), file=f)

        def one(name):
            matches = [e for e in sample if e["event"] == name]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one {name}, found {len(matches)}")
            return matches[0]

        sub = one("sentence_submitted")
        ret = one("sentence_returned")
        if (sub["trigger"] != "fixed_five" or sub["request_id"] != ret["request_id"]
                or one("generation_started")["mode"] != mode.lower()):
            raise RuntimeError("Unexpected submission")
        decision = one("partition_result") if mode == "AUTO" else {}
        print(index, phase, mode, ret["source"], ret["status"], ret["submit_to_return_ms"],
              decision.get("reason"), flush=True)
        if ret["status"] != "generated":
            raise RuntimeError("Failed generation")
        if mode != "AUTO" and ret["source"] != ("local" if mode == "P0" else "remote"):
            raise RuntimeError("Unexpected static source")
        if index % 10 == 0:
            positions[0] = controls()
        time.sleep(.3)

    def wifi(enable):
        shell("svc", "wifi", "enable" if enable else "disable")
        for _ in range(20):
            if shell("settings", "get", "global", "wifi_on") == str(int(enable)):
                time.sleep(args.restore_seconds if enable else 8)
                return
            time.sleep(1)
        raise RuntimeError("Wi-Fi transition not confirmed")

    if args.wifi_cycles:
        usb = subprocess.run([args.adb, "-d", "get-serialno"], check=True,
                             text=True, capture_output=True, timeout=10)
        if usb.stdout.strip() != args.device or shell("settings", "get", "global", "wifi_on") != "1":
            raise RuntimeError("Requires USB transport and initially enabled Wi-Fi")
    positions = [controls()]
    args.out.mkdir(parents=True, exist_ok=False)
    proc = subprocess.Popen([args.adb, "-s", args.device, "logcat", "-T", "1", "-v", "raw",
                             "-s", "S2S_PERF:I"], stdout=subprocess.PIPE, encoding="utf8", errors="replace")
    threading.Thread(target=collect, daemon=True).start()
    try:
        for mode in (["AUTO"] if args.wifi_cycles else ["AUTO", "P1", "P0"]):
            folder = args.out / mode.lower()
            folder.mkdir()
            condition = mode + (f"-wifi-{args.restore_seconds}s" if args.wifi_cycles else "-fixed")
            meta = dict(mode=mode.lower(), condition=condition, device=shell("getprop", "ro.product.model"),
                        warmup=1, wifi_cycles=args.wifi_cycles, restore_seconds=args.restore_seconds)
            (folder / "meta.json").write_text(json.dumps(meta), encoding="utf8")
            tap(positions[0], mode)
            time.sleep(5 if mode == "AUTO" else .6)
            positions[0] = controls()
            trial(folder, mode, 0, "warmup")
            if args.wifi_cycles:
                trial(folder, mode, 1, "online")
                for cycle in range(args.wifi_cycles):
                    try:
                        wifi(False)
                        trial(folder, mode, 2*cycle + 2, "offline")
                    finally:
                        wifi(True)
                    trial(folder, mode, 2*cycle + 3, "restored")
            else:
                for i in range(1, args.reps + 1):
                    trial(folder, mode, i, "steady")
        tap(positions[0], "AUTO")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
