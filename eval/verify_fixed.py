"""Verify fixed-five client events against the existing PC JSONL and export one row per trial."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from stats import pct


def records(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            yield json.loads(line)


def verify(folder, server):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf8"))
    mode = meta["mode"]
    for filename in ("warmup.ndjson", "events.ndjson"):
        grouped = defaultdict(list)
        for event in records(folder / filename):
            if "request_id" in event:
                grouped[event["session"], event["trial_id"], event["request_id"]].append(event)
        if not grouped or (filename == "warmup.ndjson" and len(grouped) != 1):
            raise ValueError(f"Unexpected trial count: {folder / filename}")

        for (session, trial, rid), events in grouped.items():
            def one(name):
                matches = [e for e in events if e["event"] == name]
                if len(matches) != 1:
                    raise ValueError(f"Expected one {name} for {rid}, found {len(matches)}")
                return matches[0]

            sub = one("sentence_submitted")
            ret = one("sentence_returned")
            if (sub["trigger"] != "fixed_five" or sub["glosses"] != "hungry water sleep food thankyou"
                    or one("generation_started")["mode"] != mode or ret["status"] != "generated"
                    or not ret["text"].strip()):
                raise ValueError(f"Invalid fixed submission {rid}")
            dec = one("partition_decision") if mode == "auto" else {}
            res = one("partition_result") if mode == "auto" else {}
            source = ret["source"]
            key = None
            if source == "remote":
                req = one("remote_request")
                key = (req["session_id"], str(rid))
                matches = server[key]
                if len(matches) != 1:
                    raise ValueError(f"Expected one PC record for {key}")
                srv = matches[0]
                if (srv["sentence"] != ret["text"] or srv["style"] != "friendly"
                        or srv["status"] != ret["status"]
                        or abs(srv["inference_ms"] - ret["server_inference_ms"]) > .05
                        or abs(srv["queue_ms"] - ret["server_queue_ms"]) > .05):
                    raise ValueError(f"PC results differ for {key}")
            if mode == "auto":
                expected = "local_fallback" if res["fallback"] else {"LOCAL": "local", "CLOUD": "remote"}[dec["placement"]]
                if dec["placement"] != res["placement"] or res["status"] != ret["status"]:
                    raise ValueError(f"Inconsistent decision {rid}")
            else:
                expected = {"p0": "local", "p1": "remote"}[mode]
            if source != expected:
                raise ValueError(f"Unexpected execution path {rid}")
            prediction = dec.get("local_ms" if source == "local" else "cloud_ms")
            payload = sum(e.get("bytes_up", 0) + e.get("bytes_down", 0)
                          for e in events if e["event"] == "m5_payload")
            extra = {}
            if any(e["event"] == "m5_estimate" and "worker_wait_ms" in e for e in events):
                extra["worker_wait_ms"] = one("m5_estimate")["worker_wait_ms"]
                if res.get("fallback"):
                    one("remote_fallback")
                    one("local_response")
            yield dict(condition=meta["condition"], mode=mode, warmup=int(filename == "warmup.ndjson"),
                       phase=sub.get("phase", "steady"), trial=trial, request_id=rid,
                       submitted_wall_ms=sub["wall_ms"], source=source, status=ret["status"],
                       placement=dec.get("placement"), reason=dec.get("reason"), switches=dec.get("switches"),
                       fallback=res.get("fallback"), local_ms=dec.get("local_ms"), cloud_ms=dec.get("cloud_ms"),
                       rtt_ms=dec.get("rtt_ms"), queue_depth=dec.get("queue_depth"),
                       prediction_error_ms=abs(prediction - ret["client_ms"]) if prediction and not res["fallback"] else None,
                       m5_ms=ret["submit_to_return_ms"], client_ms=ret["client_ms"],
                       server_inference_ms=ret["server_inference_ms"] if key else None,
                       server_queue_ms=ret["server_queue_ms"] if key else None,
                       payload_bytes=payload, text=ret["text"], **extra), key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    index = defaultdict(list)
    for r in records(args.server):
        index[r.get("session_id"), str(r.get("request_id"))].append(r)
    rows, matched = [], []
    for root in args.roots:
        for path in sorted(root.glob("*/meta.json")):
            depth_file = path.with_name("depth.ndjson")
            depths = list(records(depth_file)) if depth_file.exists() else []
            verified = list(verify(path.parent, index))
            if depth_file.exists():
                phases = ["warmup", "idle", "light", "heavy", "drained"]
                if ([d["phase"] for d in depths] != phases or
                        [row["phase"] for row, _ in verified] != phases):
                    raise ValueError(f"Missing or reordered comparison phases in {path}")
            for i, (row, key) in enumerate(verified):
                if depths:
                    row.update(run=root.name, pc_depth=depths[i]["depth"])
                rows.append(row)
                if key:
                    matched.append(index[key][0])
    if not rows:
        parser.error("No runs found")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "trials.csv").open("w", encoding="utf8", newline="") as f:
        fields = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.out / "pc.jsonl").open("w", encoding="utf8") as f:
        for row in matched:
            print(json.dumps(row, ensure_ascii=False), file=f)
    summary = {}
    for name in sorted({r["condition"] for r in rows}):
        group = [r for r in rows if r["condition"] == name and not r["warmup"]]
        ms = [r["m5_ms"] for r in group]
        errors = [r["prediction_error_ms"] for r in group if r["prediction_error_ms"] is not None]
        if not ms:
            raise ValueError(f"No measured trials: {name}")
        summary[name] = dict(n=len(ms), p50=statistics.median(ms), p95=pct(ms, 95),
                             mean=statistics.mean(ms), total=sum(ms),
                             remote=sum(r["source"] == "remote" for r in group),
                             fallback=sum(bool(r["fallback"]) for r in group),
                             switches=sum(a["placement"] != b["placement"] for a,b in zip(group,group[1:])
                                          if a.get("run") == b.get("run")),
                             prediction_mae=statistics.mean(errors) if errors else None,
                             payload_bytes=sum(r["payload_bytes"] for r in group))
    result = json.dumps(summary, indent=2)
    (args.out / "metrics.json").write_text(result + "\n", encoding="utf8")
    print(f"{len(rows)} trials including warmups, {len(matched)} matched PC results")
    print(result)


if __name__ == "__main__":
    main()
