"""Deploy one exact commit to Render through its API, wait until it's live, then smoke-test it.

    python -m deploy.render_deploy --commit <sha>

Env: RENDER_API_KEY (secret), RENDER_SERVICE_ID (srv-...), RENDER_SERVICE_URL (https://....onrender.com)

Why the API instead of Render's auto-deploy or a deploy hook:
- Auto-deploy would ship every push to main, including ones the eval gate failed.
- The API lets us pin `commitId`, so what goes live is exactly the commit that passed the
  eval, even if main has moved on since. That's the same guarantee the ECS version gave.
- We wait for the deploy to finish and then call the live service, so the workflow goes red
  if the deploy failed or the service came up broken, instead of "triggered, hope it worked".

Exit codes: 0 live and healthy, 1 deploy failed or smoke test failed, 2 bad configuration.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import httpx

API = "https://api.render.com/v1"
SUCCESS = {"live"}
FAILURE = {"build_failed", "update_failed", "canceled", "deactivated", "pre_deploy_failed"}
SMOKE_QUESTION = "How many days of paid time off do full-time employees get per year?"


class DeployError(RuntimeError):
    pass


def trigger_deploy(client: httpx.Client, service_id: str, commit: str) -> str:
    r = client.post(f"/services/{service_id}/deploys", json={"commitId": commit, "clearCache": "do_not_clear"})
    if r.status_code not in (200, 201, 202):
        raise DeployError(f"trigger failed: HTTP {r.status_code} {r.text[:300]}")
    deploy_id = r.json().get("id")
    if not deploy_id:
        raise DeployError(f"trigger response has no deploy id: {r.text[:300]}")
    return deploy_id


def wait_for_deploy(
    client: httpx.Client, service_id: str, deploy_id: str, timeout_s: float, poll_s: float = 15, sleep=time.sleep
) -> str:
    deadline = time.monotonic() + timeout_s
    last = "unknown"
    while time.monotonic() < deadline:
        r = client.get(f"/services/{service_id}/deploys/{deploy_id}")
        if r.status_code == 200:
            status = r.json().get("status", "unknown")
            if status != last:
                print(f"  deploy {deploy_id}: {status}", flush=True)
                last = status
            if status in SUCCESS:
                return status
            if status in FAILURE:
                raise DeployError(f"deploy ended with status {status}")
        sleep(poll_s)
    raise DeployError(f"deploy not live after {timeout_s:.0f}s (last status {last})")


def smoke_test(base_url: str, timeout_s: float = 300, sleep=time.sleep, transport=None) -> dict:
    """/health must answer, and a known question must get a non-error answer.

    A free instance can be cold (about a minute to spin up), so /health is retried.
    """
    deadline = time.monotonic() + timeout_s
    with httpx.Client(base_url=base_url, timeout=120, transport=transport) as c:
        while True:
            try:
                health = c.get("/health")
                if health.status_code == 200 and health.json().get("chunks_indexed", 0) > 0:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                raise DeployError("live service never became healthy with documents indexed")
            sleep(10)
        r = c.post("/ask", json={"question": SMOKE_QUESTION})
        if r.status_code != 200:
            raise DeployError(f"/ask returned HTTP {r.status_code}: {r.text[:300]}")
        body = r.json()
        print(f"  smoke test answer: {body['answer'][:160]!r} (refused={body['refused']})")
        return body


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Deploy a commit to Render and smoke-test it.")
    p.add_argument("--commit", required=True)
    p.add_argument("--timeout", type=float, default=float(os.getenv("RENDER_DEPLOY_TIMEOUT", "1500")))
    args = p.parse_args(argv)

    key, service, url = (os.getenv(k, "").strip() for k in ("RENDER_API_KEY", "RENDER_SERVICE_ID", "RENDER_SERVICE_URL"))
    missing = [n for n, v in (("RENDER_API_KEY", key), ("RENDER_SERVICE_ID", service), ("RENDER_SERVICE_URL", url)) if not v]
    if missing:
        print(f"::error::missing configuration: {', '.join(missing)} (see DEPLOY.md)", file=sys.stderr)
        return 2

    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    try:
        with httpx.Client(base_url=API, headers=headers, timeout=30) as client:
            print(f"Deploying {args.commit} to {service} ...")
            deploy_id = trigger_deploy(client, service, args.commit)
            wait_for_deploy(client, service, deploy_id, args.timeout)
        print(f"Live. Smoke-testing {url} ...")
        smoke_test(url.rstrip("/"))
    except DeployError as exc:
        print(f"::error title=Deploy::{exc}", file=sys.stderr)
        return 1
    print("Deploy OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
