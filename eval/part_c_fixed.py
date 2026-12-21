"""Collect fixed-five M5 trials on a dedicated USB tablet with the timing app foreground."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from ipaddress import IPv4Address
import socket
import uuid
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


def busy_trial(ip, folder, submit, workers=6):
    """Keep background jobs outstanding on this PC only, across one full monitor interval."""
    with socket.socket() as probe:
        probe.bind((str(ip), 0))
    token = (Path(__file__).resolve().parents[1] / ".edge/pairing.txt").read_text(encoding="utf8").strip()
    session = "load-" + uuid.uuid4().hex
    stop = threading.Event()
    deadline = time.monotonic() + 10

    def worker(i):
        samples = []
        while not stop.is_set() and time.monotonic() < deadline:
            rid = f"{i}-{len(samples)}"
            payload = dict(session_id=session, request_id=rid, glosses=["hungry", "water", "sleep", "food", "thankyou"])
            conn = HTTPConnection(str(ip), 8080, timeout=12)
            try:
                conn.request("POST", "/translate", json.dumps(payload),
                             {"Content-Type": "application/json", "Authorization": "Bearer " + token})
                resp = conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"Load request failed with HTTP {resp.status}")
                samples.append(json.loads(resp.read()))
            finally:
                conn.close()
        return samples

    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(worker, i) for i in range(workers)]
        try:
            time.sleep(6)
            submit()
        finally:
            stop.set()
            with (folder / "load.ndjson").open("a", encoding="utf8") as log:
                for task in tasks:
                    for sample in task.result():
                        print(json.dumps(sample), file=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--auto-only", action="store_true", help="Reuse existing static baselines and collect only AUTO")
    parser.add_argument("--load-pc", type=IPv4Address, help="Run three AUTO queue cycles on this PC's LAN IP")
    parser.add_argument("--wifi-cycles", type=int, default=0,
                        help="Instead of steady trials, toggle tablet Wi-Fi off/on N times. USB only.")
    parser.add_argument("--restore-seconds", type=int, default=12,
                        help="Seconds after Wi-Fi is enabled before the next submission")
    parser.add_argument("--replay", action="store_true", help="Use the selected clip for P1/P2/AUTO")
    parser.add_argument("--clip-seconds", type=float, default=33)
    parser.add_argument("--comparison", choices=["P0", "P1", "AUTO-v1", "AUTO-v2"],
                        help="One matched four-phase run using the already installed timing APK")
    parser.add_argument("--test-link", type=Path, help="Profile file passed to the PC experiment server")
    parser.add_argument("--resume-phase", choices=["delay-50", "delay-100", "delay-200", "delay-500",
                                                   "rate-50", "rate-10", "rate-5", "rate-1",
                                                   "loss-1", "loss-3", "loss-5"],
                        help="Start a new link replay folder at this phase, after a fresh warmup")
    args = parser.parse_args()
    if args.resume_phase and not (args.test_link and args.replay):
        parser.error("--resume-phase requires --test-link and --replay")
    if args.test_link and (args.load_pc or args.wifi_cycles or not args.test_link.is_file()):
        parser.error("Link experiment requires its own existing PC profile file")
    if args.comparison and (not args.load_pc or args.auto_only):
        parser.error("Comparison requires --load-pc and a single strategy")
    if args.replay and (args.load_pc or args.wifi_cycles or args.auto_only or args.clip_seconds <= 0):
        parser.error("Run replay separately")
    if args.load_pc and (args.wifi_cycles or not args.load_pc.is_private):
        parser.error("Queue trials require a separate run with a private PC address")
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
            center = (str((x + right)//2), str((y + bottom)//2))
            buttons[node.get("text")] = center
            if node.get("content-desc") == START:
                buttons[START] = center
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
        if args.replay:
            tap(buttons, "REPLAY")
            time.sleep(args.clip_seconds)
            for _ in range(20):
                try:
                    positions[0] = controls()
                    break
                except RuntimeError:
                    time.sleep(2)
            else:
                raise RuntimeError("Replay did not finish")
            # A clip can end with hands still present. Flush only pending glosses.
            time.sleep(2)
            tap(positions[0], "TRANS")
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                sample = events[start:]
                pending = sum(e["event"] == "sentence_submitted" for e in sample)
                if pending == sum(e["event"] == "sentence_returned" for e in sample):
                    break
                time.sleep(.25)
            sample = events[start:]
            marker = next(e for e in sample if e["event"] == "trial_start")
            with (folder / ("events.ndjson" if index else "warmup.ndjson")).open("a", encoding="utf8") as f:
                for e in sample:
                    if e["trial_id"] == marker["trial_id"] and e["session"] == marker["session"]:
                        print(json.dumps(dict(e, phase=phase)), file=f)
            requests = [e["request_id"] for e in sample if e["event"] == "sentence_submitted"]
            returns = [e["request_id"] for e in sample if e["event"] == "sentence_returned"]
            if requests != returns:
                backup = shell("logcat", "-d", "-v", "raw", "-s", "S2S_PERF:I")
                (folder / f"incomplete-{index}.log").write_text(backup, encoding="utf8")
                raise RuntimeError("Incomplete replay translation log. Check the device backup before resuming")
            windows = [e for e in sample if e["event"] == "m3_result"]
            print(mode, index, "windows", len(windows), "sentences", pending, flush=True)
            if not windows or (mode != "AUTO" and any(
                    e["source"] != ("remote" if mode == "P2" else "local") for e in windows)):
                raise RuntimeError("Missing or unexpected classification source")
            return
        if args.comparison:
            conn = HTTPConnection(str(args.load_pc), 8080, timeout=2)
            try:
                conn.request("GET", "/healthz")
                depth = json.loads(conn.getresponse().read())["queue_depth"]
                with (folder / "depth.ndjson").open("a", encoding="utf8") as out:
                    print(json.dumps(dict(index=index, phase=phase, depth=depth, ts=time.time())), file=out)
            finally:
                conn.close()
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
    def profile(phase, **config):
        temp = args.test_link.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(phase=phase, **config)), encoding="utf8")
        temp.replace(args.test_link)

    positions = [controls()]
    args.out.mkdir(parents=True, exist_ok=False)
    proc = subprocess.Popen([args.adb, "-s", args.device, "logcat", "-T", "1", "-v", "raw",
                             "-s", "S2S_PERF:I"], stdout=subprocess.PIPE, encoding="utf8", errors="replace")
    threading.Thread(target=collect, daemon=True).start()
    try:
        modes = ["AUTO"] if args.wifi_cycles or args.auto_only or args.load_pc else ["AUTO", "P1", "P0"]
        if args.comparison:
            modes = [args.comparison.split("-")[0]]
        if args.replay:
            modes = ["P1", "P2", "AUTO"]
        if args.test_link:
            modes = ["P2"] if args.replay else ["AUTO"]
            profile("warmup")
        for mode in modes:
            folder = args.out / mode.lower()
            folder.mkdir()
            condition = mode + (f"-wifi-{args.restore_seconds}s" if args.wifi_cycles else "-fixed")
            if args.replay:
                condition = mode + "-replay"
            if args.load_pc:
                condition = args.comparison or "AUTO-queue"
            if args.test_link:
                condition = mode + "-link"
            meta = dict(mode=mode.lower(), condition=condition, device=shell("getprop", "ro.product.model"),
                        warmup=1, wifi_cycles=args.wifi_cycles, restore_seconds=args.restore_seconds)
            (folder / "meta.json").write_text(json.dumps(meta), encoding="utf8")
            tap(positions[0], mode)
            time.sleep(5 if mode == "AUTO" else .6)
            positions[0] = controls()
            trial(folder, mode, 0, "warmup")
            if args.test_link:
                schedule = [(f"delay-{ms}", {"delay": ms}) for ms in (50, 100, 200, 500)]
                schedule += [(f"rate-{rate}", {"mbps": rate}) for rate in (50, 10, 5, 1)]
                schedule += [(f"loss-{loss}", {"loss": loss/100}) for loss in (1, 3, 5)]
                if not args.replay:
                    schedule += [("timeout", {"delay": 1800}), ("restored", {}),
                                 ("reject", {"reject": True}), ("recovered", {})]
                if args.resume_phase:
                    start = next(i for i, (name, _) in enumerate(schedule) if name == args.resume_phase)
                    schedule = schedule[start:]
                i = 0
                for phase, config in schedule:
                    profile(phase, **config)
                    time.sleep(8 if not args.replay else 1)
                    for _ in range(1 if phase == "reject" else args.reps):
                        i += 1
                        trial(folder, mode, i, phase)
            elif args.comparison:
                trial(folder, mode, 1, "idle")
                busy_trial(args.load_pc, folder, lambda: trial(folder, mode, 2, "light"), workers=2)
                busy_trial(args.load_pc, folder, lambda: trial(folder, mode, 3, "heavy"), workers=6)
                time.sleep(7)
                trial(folder, mode, 4, "drained")
            elif args.load_pc:
                trial(folder, mode, 1, "idle")
                for cycle in range(3):
                    busy_trial(args.load_pc, folder, lambda: trial(folder, mode, cycle*2+2, "busy"))
                    time.sleep(7)
                    trial(folder, mode, cycle*2+3, "drained")
            elif args.wifi_cycles:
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
        if not args.comparison:
            tap(positions[0], "AUTO")
    finally:
        if args.test_link:
            profile("complete")
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
