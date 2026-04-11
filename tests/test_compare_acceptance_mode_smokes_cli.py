from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_compare_acceptance_mode_smokes_direct_script_help() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "compare_acceptance_mode_smokes.py"

    result = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--root-a" in result.stdout
    assert "--root-b" in result.stdout
    assert "--out-dir" in result.stdout
