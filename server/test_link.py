"""Opt-in application-level delay model for one LAN test client. No OS traffic changes."""
import asyncio
import json
import math
import random


class TestLink:
    __test__ = False

    def __init__(self, app, client, profile):
        self.app, self.client, self.profile = app, client, profile
        self.rng = random.Random(1218)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["client"][0] != self.client:
            return await self.app(scope, receive, send)
        cfg = json.loads(self.profile.read_text(encoding="utf8"))
        path = scope["path"]
        if cfg.get("reject") and path == "/translate":
            await send({"type": "http.response.start", "status": 503, "headers": []})
            await send({"type": "http.response.body", "body": b"test unavailable"})
            return
        delay = cfg.get("delay", 0)
        losses = 0
        size = 0

        async def transfer(n):
            nonlocal losses, size, delay
            rate = cfg.get("mbps", 0)
            lost = sum(self.rng.random() < cfg.get("loss", 0) for _ in range(math.ceil(n / 1460)))
            cost = (n * .008 / rate if rate else 0) + 200 * lost
            size += n
            losses += lost
            delay += cost
            if cost:
                await asyncio.sleep(cost / 1000)

        async def incoming():
            event = await receive()
            await transfer(len(event.get("body", b"")))
            return event

        async def outgoing(event):
            if event["type"] == "http.response.body":
                await transfer(len(event.get("body", b"")))
                with self.profile.with_suffix(".ndjson").open("a", encoding="utf8") as f:
                    print(json.dumps(dict(profile=cfg, path=path, size=size, retries=losses, delay_ms=delay)), file=f)
            await send(event)

        await asyncio.sleep(delay / 1000)
        await self.app(scope, incoming, outgoing)
