"""The deploy script talks to Render's API; these tests replace the network with a fake
transport so the success, failure and cold-start paths are all checked offline."""
import json

import httpx
import pytest

from deploy.render_deploy import DeployError, smoke_test, trigger_deploy, wait_for_deploy


def _client(handler):
    return httpx.Client(base_url="https://api.render.com/v1", transport=httpx.MockTransport(handler))


def test_trigger_pins_the_commit():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(201, json={"id": "dep-123", "status": "created"})

    assert trigger_deploy(_client(handler), "srv-1", "abc123") == "dep-123"
    assert seen["commitId"] == "abc123"


def test_trigger_error_raises():
    with pytest.raises(DeployError):
        trigger_deploy(_client(lambda r: httpx.Response(401, text="unauthorized")), "srv-1", "abc")


def test_wait_until_live():
    statuses = iter(["build_in_progress", "update_in_progress", "live"])
    client = _client(lambda r: httpx.Response(200, json={"status": next(statuses)}))
    assert wait_for_deploy(client, "srv-1", "dep-1", timeout_s=60, sleep=lambda s: None) == "live"


def test_wait_fails_on_build_failure():
    client = _client(lambda r: httpx.Response(200, json={"status": "build_failed"}))
    with pytest.raises(DeployError, match="build_failed"):
        wait_for_deploy(client, "srv-1", "dep-1", timeout_s=60, sleep=lambda s: None)


def test_smoke_test_waits_for_cold_start_then_asks():
    calls = {"health": 0}

    def handler(request):
        if request.url.path == "/health":
            calls["health"] += 1
            if calls["health"] < 3:  # free instance still waking up
                return httpx.Response(503)
            return httpx.Response(200, json={"status": "ok", "chunks_indexed": 12})
        return httpx.Response(200, json={"answer": "22 days.", "refused": False})

    body = smoke_test("https://x.onrender.com", sleep=lambda s: None, transport=httpx.MockTransport(handler))
    assert body["answer"] == "22 days."
    assert calls["health"] == 3


def test_smoke_test_fails_on_ask_error():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "chunks_indexed": 12})
        return httpx.Response(500, text="boom")

    with pytest.raises(DeployError, match="500"):
        smoke_test("https://x.onrender.com", sleep=lambda s: None, transport=httpx.MockTransport(handler))
