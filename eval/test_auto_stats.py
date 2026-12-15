"""Offline replay fixtures. No device or service access."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class AutoStatsTest(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode, times in {"p0": [700, 800], "p1": [600, 1100], "auto": [600, 800]}.items():
                folder = root / mode
                folder.mkdir()
                (folder / "meta.json").write_text(json.dumps({"mode": mode}))
                events = []
                for idx, ms in enumerate(times):
                    def add(event, **fields):
                        events.append(dict(request_id=str(idx), event=event, session="s",
                                           trial_id=idx + 1, **fields))

                    add("sentence_submitted", submitted_ns="1000000", glosses="water")
                    remote = mode == "p1" or (mode == "auto" and idx == 0)
                    if mode == "auto":
                        add("partition_decision", placement="CLOUD" if remote else "LOCAL",
                            cloud_ms=620, local_ms=780, switches=idx)
                        add("partition_result", actual_ms=ms, fallback=False)
                    if remote:
                        add("m5_payload", bytes_up=200)
                        add("m5_payload", bytes_down=150)
                    add("sentence_returned", t_ns=str((ms + 2) * 1000000), status="generated",
                        submit_to_return_ms=ms,
                        client_ms=ms, source="remote" if remote else "local")
                (folder / "events.ndjson").write_text("\n".join(map(json.dumps, events)))

            cmd = [sys.executable, str(Path(__file__).with_name("stats.py")), tmp, "--compare-auto"]
            subprocess.run(cmd, check=True, capture_output=True)
            report = (root / "analysis/report.md").read_text(encoding="utf-8")
            self.assertIn("Saving vs best fixed mode: 100.0 ms", report)
            self.assertIn("Observed AUTO switches: 1", report)
            with (root / "analysis/summary.csv").open(encoding="utf-8-sig") as f:
                auto = [row for row in csv.DictReader(f) if row["condition"] == "auto"]
            self.assertEqual([float(r["submit_to_text_ms"]) for r in auto], [600, 800])
            self.assertEqual([float(r["prediction_error_ms"]) for r in auto], [20, 20])
            self.assertEqual(sum(int(r["payload_bytes"]) for r in auto), 350)
            path = root / "p0/events.ndjson"
            path.write_text(path.read_text().replace("water", "food"))
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertIn("Comparison skipped", (root / "analysis/report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
