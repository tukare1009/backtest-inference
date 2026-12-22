"""Uses the installed package as a stranger would. CI type-checks and runs it
against the built wheel, away from the source tree."""

from pathlib import Path

import backtest_inference as bi

level: float = bi.deflated_sharpe([0.01, -0.02, 0.03, 0.01], 10).luck_level
assert level > 0
assert "site-packages" in Path(bi.__file__).as_posix()
