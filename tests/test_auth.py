"""Login must cover every route, and accounts must never see each other's data."""

import re
import time

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import accounts, main
from backend.api import auth as auth_api
from backend.core import get_config
from backend.inference import ChunkResult
from src.models import reporting
from src.models import speaker_verification as sv

PASSWORD = "correct horse battery"
PUBLIC = {"/health", "/auth/config", "/auth/signup", "/auth/login", "/auth/logout",
          "/live-call/health", "/live-call/config"}
REPORT = {"type": "voice", "verdict": "spoof", "confidence_score": 0.9, "phone_number": "123"}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(get_config().auth, "enabled", True)
    monkeypatch.setattr(get_config().auth, "signup_open", True)
    monkeypatch.setattr(accounts, "DB_PATH", tmp_path / "accounts.db")
    monkeypatch.setattr(accounts, "_SCRYPT", {"n": 2, "r": 8, "p": 1})  # fast hashing
    monkeypatch.setattr(accounts, "_attempts", {})
    monkeypatch.setattr(reporting, "DB_PATH", tmp_path / "reports.db")
    monkeypatch.setattr(reporting, "_db_ready", False)
    monkeypatch.setattr(sv, "ENROLLMENT_DIR", tmp_path / "speakers")
    monkeypatch.setattr(sv, "compute_embedding", lambda path: (torch.ones(4), 5.0))
    monkeypatch.setattr(main.app.state, "speaker_model_ready", True, raising=False)
    yield TestClient(main.app)  # no `with`: skips loading the models
    monkeypatch.undo()
    reporting._db_ready = False


def signup(client, email="a@example.com", password=PASSWORD):
    r = client.post("/auth/signup", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_every_route_needs_a_login_unless_listed_as_public(client):
    checked = 0
    for path, methods in client.get("/openapi.json").json()["paths"].items():
        if path in PUBLIC:
            continue
        url = re.sub(r"\{.*?\}", "1", path)
        for method in methods:
            for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Bearer "}):
                r = client.request(method, url, headers=headers)
                assert r.status_code == 401, (method, path, r.status_code)
            checked += 1
    assert checked >= 11


def test_accounts_cannot_see_or_delete_each_others_reports(client):
    a, b = signup(client), signup(client, "b@example.com")
    report = client.post("/report", json=REPORT, headers=a).json()
    ownerless = reporting.create_report("voice", "spoof", 0.5)  # made while login was off

    assert [r["id"] for r in client.get("/reports", headers=a).json()] == [report["id"]]
    assert client.get("/reports", headers=b).json() == []
    assert client.get("/reports/number/123", headers=b).json() == []
    for id_ in (report["id"], ownerless["id"]):
        assert client.get(f"/reports/{id_}", headers=b).status_code == 404
        assert client.delete(f"/reports/{id_}", headers=b).status_code == 404
    assert client.delete(f"/reports/{report['id']}", headers=a).status_code == 200


def test_accounts_cannot_see_or_use_each_others_contacts(client):
    a, b = signup(client), signup(client, "b@example.com")
    audio = {"file": ("a.wav", b"x", "audio/wav")}
    assert client.post("/enroll_speaker", data={"name": "Mum"}, files=audio, headers=a).status_code == 200

    assert [c["name"] for c in client.get("/contacts", headers=a).json()] == ["Mum"]
    assert client.get("/contacts", headers=b).json() == []
    verify = {"data": {"contact_id": "mum"}, "files": audio}
    assert client.post("/verify_speaker", **verify, headers=a).status_code == 200
    assert client.post("/verify_speaker", **verify, headers=b).status_code == 404
    sneaky = {"data": {"contact_id": "../user_1/mum"}, "files": audio}
    assert client.post("/verify_speaker", **sneaky, headers=b).status_code == 404


def test_login_logout_and_expiry(client, monkeypatch):
    first = signup(client, "A@Example.com ")
    r = client.post("/auth/login", json={"email": "a@example.com", "password": PASSWORD})
    second = {"Authorization": f"Bearer {r.json()['token']}"}
    assert client.get("/auth/me", headers=second).json() == {"email": "a@example.com"}

    assert client.post("/auth/logout", headers=first).status_code == 204
    assert client.get("/auth/me", headers=first).status_code == 401
    assert client.get("/auth/me", headers=second).status_code == 200  # other devices stay in

    later = time.time() + 31 * 86400
    monkeypatch.setattr(accounts.time, "time", lambda: later)
    assert client.get("/auth/me", headers=second).status_code == 401


def test_wrong_password_and_unknown_email_look_the_same(client):
    signup(client)
    replies = [client.post("/auth/login", json={"email": e, "password": "wrong password"})
               for e in ("a@example.com", "nobody@example.com")]
    assert [r.status_code for r in replies] == [401, 401]
    assert replies[0].json() == replies[1].json()


def test_password_guessing_is_stopped_without_affecting_others(client):
    signup(client)
    signup(client, "b@example.com")
    for _ in range(accounts.MAX_FAILURES):
        client.post("/auth/login", json={"email": "a@example.com", "password": "guess guess"})
    right = {"email": "a@example.com", "password": PASSWORD}
    assert client.post("/auth/login", json=right).status_code == 429
    assert client.post("/auth/login", json={**right, "email": "b@example.com"}).status_code == 200


@pytest.mark.parametrize("email, password", [
    ("not-an-email", PASSWORD), ("c@example.com", "short"), ("c@example.com", "x" * 201),
    ("A@example.com", PASSWORD),  # already taken, in different case
])
def test_signup_rejects_bad_input(client, email, password):
    signup(client)
    r = client.post("/auth/signup", json={"email": email, "password": password})
    assert r.status_code == 400 and isinstance(r.json()["detail"], str)


def test_signup_can_be_closed(client, monkeypatch):
    monkeypatch.setattr(get_config().auth, "signup_open", False)
    assert client.get("/auth/config").json() == {"login_required": True, "signup_open": False}
    r = client.post("/auth/signup", json={"email": "a@example.com", "password": PASSWORD})
    assert r.status_code == 403


def test_database_holds_no_passwords_or_tokens(client):
    token = signup(client)["Authorization"].split()[1]
    raw = accounts.DB_PATH.read_bytes()
    assert PASSWORD.encode() not in raw and token.encode() not in raw


def test_changing_the_password_signs_out_everywhere(client):
    headers = signup(client)
    accounts.set_password("a@example.com", "a different password")
    assert client.get("/auth/me", headers=headers).status_code == 401
    r = client.post("/auth/login", json={"email": "a@example.com", "password": "a different password"})
    assert r.status_code == 200


# --- live calls


class _FakePipeline:
    def infer_chunk(self, window):
        return ChunkResult(fake_prob=0.1, n_samples=len(window), n_frames=1, latency_ms=1.0)


@pytest.mark.parametrize("first", [
    '{"type": "auth", "token": "wrong"}', '{"type": "config"}', "not json", "[]", None,
])
def test_live_call_is_refused_without_a_login(client, monkeypatch, first):
    monkeypatch.setattr(auth_api, "_WS_AUTH_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(main, "get_pipeline", lambda: pytest.fail("reached the model"))
    with client.websocket_connect("/live-call/ws/stream") as ws:
        if first is not None:
            ws.send_text(first)
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == auth_api.WS_UNAUTHORIZED


@pytest.mark.parametrize("use_header", [True, False])
def test_live_call_report_belongs_to_the_caller(client, monkeypatch, use_header):
    monkeypatch.setattr(main, "get_pipeline", _FakePipeline)
    a, b = signup(client), signup(client, "b@example.com")
    second = np.zeros(16000, dtype="<i2").tobytes()
    with client.websocket_connect("/live-call/ws/stream", headers=a if use_header else {}) as ws:
        if not use_header:
            ws.send_json({"type": "auth", "token": a["Authorization"].split()[1]})
        assert ws.receive_json()["type"] == "ready"
        for _ in range(4):
            ws.send_bytes(second)
        while ws.receive_json()["type"] != "score":
            pass
        ws.send_json({"type": "end"})
        with pytest.raises(WebSocketDisconnect):
            while True:
                ws.receive_json()
    for _ in range(50):  # the report is saved just after the socket closes
        if client.get("/reports", headers=a).json():
            break
        time.sleep(0.05)
    assert len(client.get("/reports", headers=a).json()) == 1
    assert client.get("/reports", headers=b).json() == []


def test_demo_call_rooms_are_off_when_login_is_on(client):
    with client.websocket_connect("/live-call/ws/signal/demo") as ws:
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_without_login_everything_works_as_before(client, monkeypatch):
    monkeypatch.setattr(get_config().auth, "enabled", False)
    assert client.get("/auth/config").json() == {"login_required": False, "signup_open": False}
    assert client.post("/report", json=REPORT).status_code == 200
    assert len(client.get("/reports").json()) == 1
    assert client.post("/auth/signup", json={"email": "a@example.com", "password": PASSWORD}).status_code == 404


def test_real_password_hashing_settings_work():
    """The other tests swap in a fast setting."""
    stored = accounts._hash_password(PASSWORD)
    assert accounts._password_matches(PASSWORD, stored)
    assert not accounts._password_matches(PASSWORD + "x", stored)
    assert not accounts._password_matches(PASSWORD, accounts._NO_USER)
