from __future__ import annotations

from pathlib import Path


def test_pipeline_entrypoint_exists() -> None:
    script_path = Path("scripts/run_pipeline.py")
    assert script_path.exists()
