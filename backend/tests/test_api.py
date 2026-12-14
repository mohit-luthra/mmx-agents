from fastapi.testclient import TestClient

from mmx.main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_errors_are_structured():
    r = client.get("/api/runs/does-not-exist")
    assert r.status_code == 404
    body = r.json()
    assert body["code"] == "NOT_FOUND" and "message" in body and "fix" in body


def test_synthetic_run_and_agent_flow():
    r = client.post("/api/runs/synthetic", json={"seed": 77, "mode": "matched"})
    assert r.status_code == 200
    run = r.json()
    assert run["issues"]
    t2 = next(i for i in run["issues"] if i["candidates"] and i["candidates"][0]["tier"] == 2)
    r = client.post(f"/api/runs/{run['run_id']}/issues/{t2['issue_id']}/apply", json={"option": 0})
    assert r.status_code == 409 and r.json()["code"] == "APPROVAL_REQUIRED"
    p = client.post(f"/api/runs/{run['run_id']}/issues/{t2['issue_id']}/propose", json={"option": 0}).json()
    assert p["preview"]["summary"]
    r = client.post(f"/api/runs/{run['run_id']}/proposals/{p['proposal_id']}/approve", json={"user": "tester"})
    assert r.status_code == 200 and r.json()["proposal"]["status"] == "applied"
    ev = client.get(f"/api/runs/{run['run_id']}/evaluation").json()
    assert ev["recall"] == 1.0


def test_upload_rejects_bad_file():
    r = client.post("/api/runs/upload", files=[("files", ("notes.txt", b"hello", "text/plain"))])
    assert r.status_code == 415 and r.json()["code"] == "UNSUPPORTED_FILE"


def test_meta_lists_plugins():
    m = client.get("/api/meta/registries").json()
    assert "groq" in m["llm_providers"] and "data_agent" in m["agents"] and len(m["validators"]) >= 10
