"""The README's output block is what the example prints today."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_readme_shows_the_examples_output() -> None:
    run = subprocess.run(
        [sys.executable, "examples/skill_or_luck.py"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert run.stdout.strip("\n") in readme
