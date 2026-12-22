"""A register of every study run and every held-out period, kept in one TOML file.

Deflating for a search needs an honest count of what was tried, and a held-out
period is only held out until somebody reads it. The register is a file in the
project's version control, so both are on the record and dated by commits:

    [periods.final-year]
    start = 2025-01-01
    end = 2025-12-31          # optional: open-ended without it
    state = "sealed"          # sealed, read_once or spent
    # read = "2026-03-01, momentum-v3"   required once the state is not sealed

    [studies.momentum-v3]
    trials = 48               # every variant tried, including abandoned ones
    verdict = "running"       # running, pass, fail or stopped
    held_out = "final-year"   # optional

It is a guard against accidents, not against somebody determined to look:
nothing stops code that does not call `guard`.
"""

import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from os import PathLike
from pathlib import Path
from typing import Any

from backtest_inference.sharpe import required_sharpe

PERIOD_STATES = ("sealed", "read_once", "spent")
VERDICTS = ("running", "pass", "fail", "stopped")


class RegisterError(ValueError):
    """The register file is malformed; the message lists every problem found."""


class SealedPeriodError(RuntimeError):
    """Code asked for days inside a held-out period that is still sealed."""


@dataclass(frozen=True, slots=True)
class Period:
    name: str
    start: date
    end: date | None
    state: str
    read: str | None

    def contains(self, day: date) -> bool:
        return self.start <= day and (self.end is None or day <= self.end)


@dataclass(frozen=True, slots=True)
class Study:
    name: str
    trials: int
    verdict: str
    held_out: str | None


@dataclass(frozen=True, slots=True)
class Register:
    periods: dict[str, Period]
    studies: dict[str, Study]

    @property
    def trials(self) -> int:
        """Every trial of every study. Near-identical trials count in full, so
        a hurdle built on this is on the strict side."""
        return sum(s.trials for s in self.studies.values())

    def hurdle(self, n: int, confidence: float = 0.95) -> float:
        """Per-period Sharpe ratio that a result over `n` periods needs after
        everything in the register (`required_sharpe`)."""
        return required_sharpe(max(self.trials, 1), n, confidence=confidence)

    def guard(self, period: str, days: Iterable[date]) -> None:
        """Raise SealedPeriodError if any of `days` falls in a sealed `period`.

        Call it in the data loader, before reading. An unknown name raises
        KeyError, so a typing mistake cannot pass as "not sealed".
        """
        p = self.periods[period]
        if p.state != "sealed":
            return
        inside = sorted({d for d in map(_as_date, days) if p.contains(d)})
        if inside:
            raise SealedPeriodError(
                f"{period} is sealed from {p.start}: {len(inside)} requested "
                f"day(s) fall inside it, the first {inside[0]}"
            )


def load_register(path: str | PathLike[str]) -> Register:
    """Read and check a register file. Raises RegisterError naming every problem."""
    return parse_register(Path(path).read_text(encoding="utf-8"))


def parse_register(text: str) -> Register:
    """`load_register` for a string."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise RegisterError(f"not valid TOML: {e}") from e
    problems = [f"unknown section {k!r}" for k in data if k not in ("periods", "studies")]
    periods = {
        name: _period(name, entry, problems) for name, entry in _entries(data, "periods", problems)
    }
    studies = {
        name: _study(name, entry, set(periods), problems)
        for name, entry in _entries(data, "studies", problems)
    }
    if problems:
        raise RegisterError("; ".join(problems))
    return Register(
        {k: v for k, v in periods.items() if v is not None},
        {k: v for k, v in studies.items() if v is not None},
    )


def _entries(
    data: dict[str, Any], section: str, problems: list[str]
) -> list[tuple[str, dict[str, Any]]]:
    table = data.get(section, {})
    if not isinstance(table, dict):
        problems.append(f"{section} must be a table")
        return []
    good = []
    for name, entry in table.items():
        if isinstance(entry, dict):
            good.append((name, entry))
        else:
            problems.append(f"{section}.{name} must be a table")
    return good


def _period(name: str, e: dict[str, Any], problems: list[str]) -> Period | None:
    where = f"periods.{name}"
    before = len(problems)
    _no_unknown_keys(e, ("start", "end", "state", "read"), where, problems)
    start, end, state, read = e.get("start"), e.get("end"), e.get("state"), e.get("read")
    if not _is_date(start):
        problems.append(f"{where}: start must be a date")
    if end is not None and not _is_date(end):
        problems.append(f"{where}: end must be a date")
    elif end is not None and _is_date(start) and end < start:
        problems.append(f"{where}: end is before start")
    if state not in PERIOD_STATES:
        problems.append(f"{where}: state must be one of {', '.join(PERIOD_STATES)}")
    elif state == "sealed" and read is not None:
        problems.append(f"{where}: sealed, but a read is recorded")
    elif state != "sealed" and not (isinstance(read, str) and read.strip()):
        problems.append(f"{where}: {state}, but read does not say when and by what")
    if len(problems) > before:
        return None
    return Period(name, e["start"], end, e["state"], read)


def _study(name: str, e: dict[str, Any], periods: set[str], problems: list[str]) -> Study | None:
    where = f"studies.{name}"
    before = len(problems)
    _no_unknown_keys(e, ("trials", "verdict", "held_out"), where, problems)
    trials, verdict, held_out = e.get("trials"), e.get("verdict"), e.get("held_out")
    if type(trials) is not int or trials < 1:
        problems.append(f"{where}: trials must be a whole number of at least 1")
    if verdict not in VERDICTS:
        problems.append(f"{where}: verdict must be one of {', '.join(VERDICTS)}")
    if held_out is not None and held_out not in periods:
        problems.append(f"{where}: held_out names no period in this register")
    if len(problems) > before:
        return None
    return Study(name, e["trials"], e["verdict"], held_out)


def _no_unknown_keys(
    e: dict[str, Any], known: tuple[str, ...], where: str, problems: list[str]
) -> None:
    problems.extend(f"{where}: unknown key {k!r}" for k in e if k not in known)


def _is_date(x: object) -> bool:
    return isinstance(x, date) and not isinstance(x, datetime)


def _as_date(day: date) -> date:
    if isinstance(day, datetime):
        return day.date()
    if isinstance(day, date):
        return day
    raise TypeError(f"days must be dates, got {type(day).__name__}")
