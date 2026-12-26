"""Task 9: ``python -m per_class_cert selftest`` normative-vector smoke test."""
import subprocess
import sys
from pathlib import Path

from per_class_cert.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_selftest_in_process(capsys):
    assert main(["selftest"]) == 0
    out = capsys.readouterr().out
    assert "0000000161000000026263" in out
    assert "b534ce16ac9c8b36823f39a395ce8e0e3c7ad9605b82b5444f18cadacd217a5d" in out
    assert "70650058966060074622941885862371873046" in out
    assert "0.11734615615494881" in out
    assert "K=150" in out and "n=6 -> 5" in out
    assert "0.188928944881" in out
    assert "0.392587661833" in out
    assert "0.65536" in out
    assert "dp_solve" in out
    assert "selftest OK" in out


def test_selftest_via_module_entrypoint():
    proc = subprocess.run(
        [sys.executable, "-m", "per_class_cert", "selftest"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "b534ce16ac9c8b36823f39a395ce8e0e3c7ad9605b82b5444f18cadacd217a5d" in proc.stdout
    assert "selftest OK" in proc.stdout


def test_main_without_command_returns_usage_error():
    assert main([]) == 2
