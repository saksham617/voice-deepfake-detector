import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep the test suite offline and fast: force the dummy SSL frontend unless a test or the
# caller explicitly asks for a real one. The app/scripts still default to wav2vec2 (XLS-R).
os.environ.setdefault("VG_FEATURE_EXTRACTOR__BACKEND", "dummy")

# Off even inside the Docker image, which turns it on; tests/test_auth.py enables it itself.
os.environ["VG_AUTH__ENABLED"] = "false"

# Most WS-level tests exercise chunking/pacing/risk-engine plumbing with synthetic sine-wave
# PCM, which Silero VAD (correctly) classifies as non-speech -- that's irrelevant to what
# those tests check and would just make them hang waiting for score events that VAD is now
# skipping. Default VAD off; tests/test_vad.py and the dedicated WS VAD tests turn it back on.
os.environ.setdefault("VG_VAD__ENABLED", "false")


@pytest.fixture(scope="session", autouse=True)
def _isolated_reports_db(tmp_path_factory):
    """Live-call sessions auto-log a report when they end, so any WS test would otherwise
    write fake calls into the developer's real data/processed/reports.db."""
    from src.models import reporting

    original = reporting.DB_PATH, reporting._db_ready
    reporting.DB_PATH = tmp_path_factory.mktemp("session_reports") / "reports.db"
    reporting._db_ready = False
    yield
    reporting.DB_PATH, reporting._db_ready = original
