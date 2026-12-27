"""Tests for the FastAPI inference backend (backend/main.py).

Uses the real trained checkpoint and real dataset audio files -- no
mocking of the model or preprocessing -- consistent with how every other
smoke test in this project verifies against the actual inference pipeline
rather than a stub.
"""

import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.api.legacy import (
    GENERIC_PREDICTION_ERROR_DETAIL,
    MAX_UPLOAD_SIZE_BYTES,
    NO_SPEECH_ERROR_DETAIL,
)
from backend.main import app
from src.data.asvspoof_cm_loader import load_train_protocol


@pytest.fixture(scope="module")
def client():
    # `with` triggers the app's lifespan startup, which loads the real model.
    with TestClient(app) as test_client:
        yield test_client


def _asvspoof_clip(label: int) -> str:
    try:
        train_df = load_train_protocol()
    except FileNotFoundError:
        pytest.skip("ASVspoof 2019 LA is not downloaded (data/raw/asvspoof2019)")
    return train_df.loc[train_df["label"] == label, "path"].iloc[0]


@pytest.fixture(scope="module")
def bonafide_path() -> str:
    return _asvspoof_clip(0)


@pytest.fixture(scope="module")
def spoof_path() -> str:
    return _asvspoof_clip(1)


@pytest.fixture
def speech_path() -> str:
    return str(_PROJECT_ROOT / "tests" / "fixtures" / "real_speech.wav")


def test_health_reports_model_ready(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_ready"] is True


def test_predict_known_bonafide_file(client, bonafide_path):
    with open(bonafide_path, "rb") as f:
        response = client.post("/predict", files={"file": ("bonafide.flac", f, "audio/flac")})

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "bonafide"
    assert 0.0 <= body["confidence"] <= 1.0
    assert 0.0 <= body["bonafide_probability"] <= 1.0
    assert 0.0 <= body["spoof_probability"] <= 1.0


def test_predict_known_spoof_file(client, spoof_path):
    with open(spoof_path, "rb") as f:
        response = client.post("/predict", files={"file": ("spoof.flac", f, "audio/flac")})

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "spoof"
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_rejects_unsupported_extension(client):
    # .txt, not .mp3: mp3/ogg/webm/m4a are all accepted now (transcoded via
    # ffmpeg before decoding -- see backend/api/legacy.py TRANSCODE_EXTENSIONS),
    # matching what the frontend's file picker and mic recorder actually send.
    fake_file = io.BytesIO(b"not real audio")
    response = client.post("/predict", files={"file": ("test.txt", fake_file, "text/plain")})

    assert response.status_code == 400


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_predict_transcodes_webm_upload(client, speech_path):
    """A format libsndfile can't decode directly (see legacy.py
    TRANSCODE_EXTENSIONS) should still reach the model, via the ffmpeg
    transcode step -- not get rejected the way it was before that step
    existed."""
    with tempfile.NamedTemporaryFile(suffix=".webm") as webm_file:
        subprocess.run(
            ["ffmpeg", "-y", "-i", speech_path, webm_file.name],
            check=True,
            capture_output=True,
        )
        webm_file.seek(0)
        response = client.post(
            "/predict", files={"file": ("recording.webm", webm_file, "audio/webm")}
        )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in ("bonafide", "spoof")


def test_predict_rejects_oversized_upload(client):
    oversized = io.BytesIO(b"0" * (MAX_UPLOAD_SIZE_BYTES + 1024))
    response = client.post("/predict", files={"file": ("big.wav", oversized, "audio/wav")})

    assert response.status_code == 413


def test_predict_returns_generic_error_without_leaking_exception_details(client):
    """A valid extension but unparseable content should fail while the
    audio is being read, and the client must see only the generic message --
    not the underlying library's exception text (e.g. file paths, the
    exception class name, or soundfile's own error string)."""
    corrupt_file = io.BytesIO(b"this is not a real wav file, just garbage bytes")
    response = client.post("/predict", files={"file": ("corrupt.wav", corrupt_file, "audio/wav")})

    assert response.status_code == 500
    # Exact equality: proves both that the generic message is present AND
    # that nothing else (no extra leaked text/fields) is in the body.
    assert response.json() == {"detail": GENERIC_PREDICTION_ERROR_DETAIL}


def test_predict_refuses_to_judge_a_recording_without_speech(client, monkeypatch):
    from backend.audio import SileroVAD

    monkeypatch.setattr("backend.main.get_vad", lambda: SileroVAD())  # off by default in tests
    with open(_PROJECT_ROOT / "tests" / "fixtures" / "background_noise.wav", "rb") as f:
        response = client.post("/predict", files={"file": ("noise.wav", f, "audio/wav")})

    assert response.status_code == 422
    assert response.json() == {"detail": NO_SPEECH_ERROR_DETAIL}


def test_predict_is_unavailable_without_a_trained_model(client, speech_path, monkeypatch):
    """An untrained model would answer with noise that looks like a verdict."""
    monkeypatch.setattr(app.state, "model_ready", False)
    with open(speech_path, "rb") as f:
        response = client.post("/predict", files={"file": ("a.wav", f, "audio/wav")})

    assert response.status_code == 503


def test_live_calls_and_uploads_use_the_layer_probe(client):
    from backend.inference.layer_probe import LayerProbeClassifier
    from backend.main import get_pipeline

    assert get_pipeline().trained
    assert isinstance(get_pipeline().classifier, LayerProbeClassifier)
