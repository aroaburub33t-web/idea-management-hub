"""End-to-end run in demo mode: upload, score, board review, exports."""
import io
import os

import pytest


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "demo")
    import importlib
    import llm
    llm.set_provider(None)
    import app as hub
    importlib.reload(hub)
    hub.app.config["TESTING"] = True
    return hub.app.test_client()


def upload(client, name="Demo_Idea_Submissions-5.xlsx"):
    path = os.path.join(os.path.dirname(__file__), "..", "demo_data", name)
    with open(path, "rb") as f:
        return client.post("/api/evaluate", data={"file": (io.BytesIO(f.read()), name)},
                           content_type="multipart/form-data")


def test_full_pipeline(client):
    r = upload(client)
    assert r.status_code == 200 and r.get_json()["success"]
    hist = client.get("/api/history").get_json()["data"]
    assert len(hist) == 5

    r = client.post("/api/deep-analyze", json={"topN": 3})
    assert r.status_code == 200
    analyzed = client.get("/api/deep-status").get_json()["analyzed"]
    assert len(analyzed) == 3

    # the board's decision, not the KPI score, is the status
    recs = {x["id"]: x for x in client.get("/api/history").get_json()["data"]}
    for rid in analyzed:
        decision = recs[rid]["deepAnalysis"]["decision"]
        expected = {"Shortlist": "Shortlisted", "Decline": "Not Shortlisted",
                    "Further review": "Further Review"}[decision]
        assert recs[rid]["status"].startswith(expected)

    assert client.get("/api/board-pack.html?all=1").status_code == 200
    assert client.get("/api/export.xlsx").status_code == 200


def test_rejects_non_excel(client):
    r = client.post("/api/evaluate", data={"file": (io.BytesIO(b"x"), "ideas.txt")},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_healthz(client):
    assert client.get("/healthz").status_code == 200
