from datetime import date, datetime
from pathlib import Path

import pytest

import backtest_inference as bi

GOOD = """
[periods.final-year]
start = 2025-01-01
end = 2025-12-31
state = "sealed"

[periods.live]
start = 2026-01-01
state = "sealed"

[periods.old]
start = 2023-01-01
state = "read_once"
read = "2024-02-01, momentum"

[studies.momentum]
trials = 400
verdict = "fail"
held_out = "old"

[studies.value]
trials = 36
verdict = "running"
"""


@pytest.fixture
def register(tmp_path: Path) -> bi.Register:
    path = tmp_path / "register.toml"
    path.write_text(GOOD, encoding="utf-8")
    return bi.load_register(path)


def test_trials_and_hurdle(register: bi.Register) -> None:
    assert register.trials == 436
    assert register.hurdle(250) == bi.required_sharpe(436, 250)
    assert register.hurdle(250, 0.5) == bi.required_sharpe(436, 250, confidence=0.5)
    assert bi.parse_register("").hurdle(250) == bi.required_sharpe(1, 250)


@pytest.mark.parametrize(
    "days",
    [
        [date(2025, 1, 1)],
        [date(2025, 12, 31)],
        [datetime(2025, 12, 31, 23, 59)],
        [date(2024, 12, 31), date(2025, 6, 1)],
    ],
)
def test_a_sealed_day_is_refused(register: bi.Register, days: list[date]) -> None:
    with pytest.raises(bi.SealedPeriodError, match="final-year is sealed"):
        register.guard("final-year", days)


def test_what_the_guard_lets_through(register: bi.Register) -> None:
    register.guard("final-year", [date(2024, 12, 31), date(2026, 1, 1)])
    register.guard("final-year", [])
    register.guard("old", [date(2023, 5, 1)])
    with pytest.raises(bi.SealedPeriodError):
        register.guard("live", [date(2031, 1, 1)])  # no end: open-ended
    with pytest.raises(KeyError):
        register.guard("final_year", [date(2024, 1, 1)])
    with pytest.raises(TypeError, match="must be dates"):
        register.guard("final-year", ["2025-01-01"])  # type: ignore[list-item]


def test_every_problem_is_named() -> None:
    bad = """
    other = 1
    [periods]
    e = 3
    [periods.a]
    start = 2025-01-02
    end = 2025-01-01
    state = "sealed"
    read = "yesterday"
    [periods.b]
    start = "2025-01-01"
    state = "open"
    sate = "sealed"
    [periods.c]
    start = 2025-01-01
    state = "spent"
    [studies.d]
    trials = 0
    verdict = "maybe"
    held_out = "nowhere"
    """
    with pytest.raises(bi.RegisterError) as error:
        bi.parse_register(bad)
    for part in (
        "unknown section 'other'",
        "periods.e must be a table",
        "periods.a: end is before start",
        "periods.a: sealed, but a read is recorded",
        "periods.b: start must be a date",
        "periods.b: state must be",
        "periods.b: unknown key 'sate'",
        "periods.c: spent, but read does not say",
        "studies.d: trials must be",
        "studies.d: verdict must be",
        "studies.d: held_out names no period",
    ):
        assert part in str(error.value)
    with pytest.raises(bi.RegisterError, match="not valid TOML"):
        bi.parse_register("[")
    with pytest.raises(bi.RegisterError, match="periods must be a table"):
        bi.parse_register("periods = 1")
