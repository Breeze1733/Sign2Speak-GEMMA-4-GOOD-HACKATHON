import asyncio
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("link", Path(__file__).parents[1] / "test_link.py")
link = importlib.util.module_from_spec(spec)
spec.loader.exec_module(link)


def test_profile_is_scoped_and_delay_is_additive(tmp_path, monkeypatch):
    profile = tmp_path / "link.json"
    profile.write_text(json.dumps(dict(delay=50, mbps=1, loss=1)))
    sleeps = []
    output = []

    async def sleep(seconds):
        sleeps.append(seconds)

    async def app(scope, receive, send):
        assert len((await receive())["body"]) == 2000
        await send(dict(type="http.response.body", body=b"ok"))

    async def receive():
        return {"body": bytes(2000)}

    async def send(event):
        output.append(event)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    wrapper = link.TestLink(app, "tablet", profile)

    def run(client):
        scope = dict(type="http", client=(client, 1), path="/translate")
        asyncio.run(wrapper(scope, receive, send))

    run("other")
    assert not sleeps
    run("tablet")
    assert [round(s, 6) for s in sleeps] == [.05, .416, .200016]
    assert output[0] == output[1]
    profile.write_text(json.dumps(dict(reject=True)))
    run("tablet")
    assert output[-2]["status"] == 503
