"""End-to-end offline verification of all reported paper tables and summary checks."""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_verify_paper_tables_script():
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "verify_paper_tables.py")],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "All paper tables and headline results verified successfully." in proc.stdout
