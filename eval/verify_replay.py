"""Summarize real clip trials separately from fixed M5. Match remote windows by payload."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import json

from stats import pct
from verify_fixed import records


def summarize(mode, events, pc, translations):
    by = defaultdict(list)
    for e in events:
        by[e["event"]].append(e)
    if len(by["trial_start"]) != 1 or by["calibration"]:
        raise ValueError("Missing start marker or unexpected calibration")
    windows = by["m3_result"]
    times = [w["client_ms"] for w in windows]
    if not times or (mode == "auto" and not by["m3_decision"]):
        raise ValueError("Missing results or AUTO decision")
    sent = by["m3_window_submitted"]
    dropped = len(by["m3_window_dropped"])
    local = sum(w["source"] == "local" for w in windows)
    if (mode == "p1" and sent) or (mode == "p2" and local):
        raise ValueError("Unexpected static placement")
    for e in sent:
        matches = pc[e["body_sha256"], e["window_id"]]
        if not any(abs(s["ts"] * 1000 - e["wall_ms"]) < 10000 for s in matches):
            raise ValueError(f'No matching PC window {e["window_id"]}')
    sub = by["sentence_submitted"]
    returns = by["sentence_returned"]
    if any(s["trigger"] == "fixed_five" for s in sub):
        raise ValueError("Fixed M5 input in video run")
    ids = [s["request_id"] for s in sub]
    if len(set(ids)) != len(ids) or ids != [r["request_id"] for r in returns]:
        raise ValueError("Repeated, missing or out-of-order translation")
    for r in returns:
        if r["source"] == "remote":
            req, = [q for q in by["remote_request"] if q["request_id"] == r["request_id"]]
            srv, = translations[req["session_id"], str(req["request_id"])]
            if srv["sentence"] != r["text"]:
                raise ValueError("Different PC translation")
    combinations = [e["combination"] for e in by["auto_combination"]]
    if mode == "auto" and len(combinations) != len(sub):
        raise ValueError("Missing AUTO result")
    duration = (int(windows[-1]["t_ns"]) - int(windows[0]["t_ns"])) / 1e9
    attempts = local + len(sent) + dropped
    first_hand = by["hand_seen"][0]["frame_observed_ns"] if by["hand_seen"] else None
    elapsed = ((int(returns[-1]["t_ns"]) - int(first_hand)) / 1e6
               if returns and first_hand else None)
    waits = [e["submit_to_return_ms"] for e in returns]
    return dict(mode=mode, phase=events[0].get("phase", ""), trial=events[0]["trial_id"], local=local, sent=len(sent), busy=dropped,
                effective=len(windows), effective_ratio=len(windows) / attempts,
                windows_per_s=(len(windows)-1)/duration if duration else None,
                p50_ms=median(times), p95_ms=pct(times, 95),
                payload=sum(e["bytes"] for e in sent) + sum(e["bytes_down"] for e in by["m3_window_returned"]),
                switches=sum(e["switch"] for e in by["m3_decision"]),
                submissions=len(sub), generated=sum(r["status"] == "generated" for r in returns),
                first_hand_to_last_return_ms=elapsed, m5_total_ms=sum(waits),
                combinations=" ".join(combinations),
                triggers=" ".join(s["trigger"] for s in sub),
                glosses=" | ".join(s["glosses"] for s in sub))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--m3", type=Path, required=True)
    parser.add_argument("--m5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pc, translations = defaultdict(list), defaultdict(list)
    for r in records(args.m3):
        pc[r.get("body_sha256"), r.get("window_id")].append(r)
    for r in records(args.m5):
        translations[r.get("session_id"), str(r.get("request_id"))].append(r)
    rows = []
    for folder in sorted(args.root.glob("*/meta.json")):
        mode = json.loads(folder.read_text(encoding="utf8"))["mode"]
        for name in ("warmup", "events"):
            groups = defaultdict(list)
            for e in records(folder.with_name(name + ".ndjson")):
                groups[e["session"], e["trial_id"]].append(e)
            if not groups:
                raise ValueError("Empty " + name)
            for events in groups.values():
                rows.append(dict(warmup=int(name == "warmup"), **summarize(mode, events, pc, translations)))
    with args.out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "replays including warmups")


if __name__ == "__main__":
    main()
