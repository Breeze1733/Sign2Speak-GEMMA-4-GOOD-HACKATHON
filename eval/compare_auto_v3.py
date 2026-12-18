"""Rebuild the three-device comparison from verified AUTO and P2 trial CSVs."""
import csv
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1] / "server/results/summaries"
DEVICES = {
    "MatePad Pro": "matepad-pro-auto-v3",
    "M50": "teclast-m50-auto-v3",
    "Find X9 Ultra": "oppo-find-x9-ultra-auto-v3",
}
LINK = ["delay-50", "delay-100", "delay-200", "delay-500", "rate-50", "rate-10",
        "rate-5", "rate-1", "loss-1", "loss-3", "loss-5"]
PHASES = ["idle", "busy", "drained", *LINK, "timeout", "restored", "reject", "recovered"]


def measured(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["warmup"] == "0"]


def middle(rows, key):
    values = [float(x[key]) for x in rows if x[key] and float(x[key]) >= 0]
    return round(median(values), 2) if values else ""


def summarize(name, prefix):
    fixed = measured(ROOT / f"{prefix}-trials.csv")
    replays = measured(ROOT / f"{prefix}-replays.csv")
    windows = {w["phase"]: w for w in replays}
    if len(replays) != len(LINK) or set(windows) != set(LINK) or len(fixed) != 50:
        raise ValueError(f"Incomplete device matrix for {name}")
    for phase in PHASES:
        rows = [x for x in fixed if x["phase"] == phase]
        if len(rows) != (1 if phase in ("idle", "reject") else 3):
            raise ValueError(f"Unexpected sample count for {name} {phase}")
        w = windows.get(phase)
        attempts = int(w["sent"]) + int(w["busy"]) if w else 0
        yield dict(
            device=name, phase=phase, n=len(rows), m5_median_ms=middle(rows, "m5_ms"),
            remote=sum(x["source"] == "remote" for x in rows),
            fallback=sum(x["source"] == "local_fallback" for x in rows),
            pc_compute_median_ms=middle(rows, "server_inference_ms"),
            pc_queue_median_ms=middle(rows, "server_queue_ms"),
            rtt_median_ms=middle(rows, "rtt_ms"),
            m3_p50_ms=w["p50_ms"] if w else "",
            m3_effective_pct=round(100 * int(w["effective"]) / attempts, 2) if attempts else "",
            m3_n=w["effective"] if w else "", m3_attempts=attempts if w else "",
            m3_busy=w["busy"] if w else "", submissions=w["submissions"] if w else "",
            m3_windows_per_s=middle([w], "windows_per_s") if w else "",
            generated=w["generated"] if w else "", triggers=w["triggers"] if w else "",
        )


if __name__ == "__main__":
    data = [row for name, prefix in DEVICES.items() for row in summarize(name, prefix)]
    with (ROOT / "devices-auto-v3-comparison.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
