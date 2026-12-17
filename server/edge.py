"""Start the Windows LAN service with the project's bundled models."""
import argparse
import ipaddress
import os
from pathlib import Path
import secrets
import sys

import uvicorn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True, type=ipaddress.IPv4Address)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--test-link", type=Path, help="Local experiment profile JSON, disabled by default")
    parser.add_argument("--test-client", type=ipaddress.IPv4Address)
    args = parser.parse_args()
    if bool(args.test_link) != bool(args.test_client):
        parser.error("Supply both --test-link and --test-client")
    if not any(args.host in ipaddress.ip_network(net) for net in
               ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")):
        parser.error("Use the PC's private LAN address or localhost")

    root = Path(__file__).resolve().parents[1]
    data = root / ".edge"
    data.mkdir(exist_ok=True)
    token_file = data / "pairing.txt"
    if not token_file.exists():
        with token_file.open("x", encoding="ascii") as out:
            out.write(secrets.token_hex(16))
    token = token_file.read_text(encoding="ascii").strip()
    if not token:
        parser.error("Empty pairing file")
    assets = root / "On_device/app/src/main/assets"
    paths = {
        "MODEL_PATH": root / "models/gemma-4-E2B-it.litertlm",
        "CLASSIFIER_PATH": assets / "classifier.tflite",
        "CLASSIFIER_META": assets / "model_meta.json",
    }
    for key, path in paths.items():
        if not path.is_file():
            parser.error(f"Missing {path}")
        os.environ[key] = str(path)
    os.environ.update(
        S2S_TOKEN=token, G2T_BACKEND="gpu", P2_ENABLED="1",
        CACHE_DIR=str(data / "cache"), LOG_PATH=str(data / "p1.jsonl"),
        P2_LOG_PATH=str(data / "p2.jsonl"), P2_DUMP_WINDOWS="0",
    )
    print(f"Local PC: http://{args.host}:{args.port}  Pairing file: {token_file}", flush=True)
    sys.path.insert(0, str(root / "server/p1"))
    target = "service:app"
    if args.test_link:
        from service import app
        from test_link import TestLink
        target = TestLink(app, str(args.test_client), args.test_link)
    uvicorn.run(target, host=str(args.host), port=args.port, proxy_headers=False)


if __name__ == "__main__":
    main()
