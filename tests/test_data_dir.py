import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_data_dir_setting_moves_everything_the_app_writes(tmp_path):
    """The Docker image relies on this to keep reports and voiceprints on a mounted disk."""
    code = (
        "from src.models import reporting as r, speaker_verification as s;"
        "print(r.DB_PATH); print(s.ENROLLMENT_DIR)"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, check=True,
                         capture_output=True, env={**os.environ, "VG_DATA_DIR": str(tmp_path)})
    assert out.stdout.split() == [str(tmp_path / "reports.db"), str(tmp_path / "speaker_embeddings")]
