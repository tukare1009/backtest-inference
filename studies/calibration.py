"""How often each method is wrong when the truth is known.

    uv run python studies/calibration.py            # rewrite docs/calibration.md
    uv run python studies/calibration.py --quick    # a tenth of the work, print only

Every row simulates data with a known answer many times and counts how often
the method errs. Each row's seed comes from its label, so adding or reordering
rows leaves the others unchanged.
"""

import argparse
import math
import os
import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from zlib import crc32

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter
from scipy.stats import norm

import backtest_inference as bi

type Array = NDArray[np.float64]
type Rng = np.random.Generator

DOC = Path(__file__).parents[1] / "docs" / "calibration.md"
YEAR = 252


# ---------- returns with mean 0 and standard deviation 1
def normal(rng: Rng, n: int) -> Array:
    return rng.standard_normal(n)


def crashes(rng: Rng, n: int) -> Array:
    """A 2% chance each period of a large loss: skew -2.7, raw kurtosis 17."""
    p, loss, width = 0.02, 7.0, 2.0
    x = np.where(rng.random(n) < p, rng.normal(-loss, width, n), rng.standard_normal(n))
    variance = (1 - p) + p * width**2 + p * (1 - p) * loss**2
    result: Array = (x + p * loss) / math.sqrt(variance)
    return result


def ar1(rho: float, rng: Rng, n: int) -> Array:
    x = lfilter([1.0], [1.0, -rho], rng.standard_normal(n + 200))[200:]
    result: Array = np.asarray(x) * math.sqrt(1 - rho**2)
    return result


# ---------- one simulated answer per call: True when the method errs
type Trial = Callable[[Rng], bool]


def psr_rejects(draw: Callable[[Rng, int], Array], n: int, rng: Rng) -> bool:
    m = bi.moments(draw(rng, n))
    return bi.probabilistic_sharpe(m.sharpe, m.n, m.skew, m.kurtosis) > 0.95


def sharpe_interval_misses(draw: Callable[[Rng, int], Array], n: int, rng: Rng) -> bool:
    low, high = bi.sharpe_interval(draw(rng, n) + 0.1)
    return not low <= 0.1 <= high


def bootstrap_misses(draw: Callable[[Rng, int], Array], n: int, rng: Rng) -> bool:
    seed = int(rng.integers(2**31))
    i = bi.bootstrap_interval(draw(rng, n) + 0.1, paths=1000, seed=seed)
    return not i.low <= 0.1 <= i.high


def alpha_rejects(rho: float, n: int, rng: Rng) -> bool:
    factors = {name: normal(rng, n) for name in ("a", "b", "c", "d", "e", "f")}
    y = sum((0.3 * f for f in factors.values()), ar1(rho, rng, n))
    return bi.factor_attribution(y, factors).alpha_p_value <= 0.05


def clustered_t_rejects(clusters: int, rng: Rng) -> bool:
    day = np.repeat(np.arange(clusters), rng.poisson(8, clusters) + 1)
    x = rng.standard_normal(clusters)[day] + rng.standard_normal(day.size)
    return bi.clustered_t(x, day).p_value <= 0.05


def best_of(n_trials: int, rho: float, method: str, rng: Rng) -> bool:
    """Pick the best of many strategies with no skill, then test it."""
    n = YEAR
    r = math.sqrt(1 - rho) * rng.standard_normal((n, n_trials))
    r += math.sqrt(rho) * rng.standard_normal((n, 1))
    sharpes = bi.sharpe_ratio(r.T)
    best = r[:, int(np.argmax(sharpes))]
    if method in ("dsr", "effective dsr"):
        spread = sharpes if n_trials > 1 else None
        count = n_trials if method == "dsr" else bi.effective_trials(r)
        return bi.deflated_sharpe(best, count, trial_sharpes=spread).probability > 0.95
    m = bi.moments(best)
    p = 1 - bi.probabilistic_sharpe(m.sharpe, m.n, m.skew, m.kurtosis)
    return (bi.best_of_many(p, n_trials) if method == "sidak" else p) < 0.05


def finds_skill(true_sharpe: float, method: str, rng: Rng) -> bool:
    """One of 100 strategies truly has the annualized Sharpe ratio given, over
    five years. True when it is the one selected and it passes."""
    n, trials = 5 * YEAR, 100
    r = rng.standard_normal((n, trials))
    r[:, 0] += true_sharpe / math.sqrt(YEAR)
    sharpes = bi.sharpe_ratio(r.T)
    if int(np.argmax(sharpes)) != 0:
        return False
    if method == "dsr":
        return bi.deflated_sharpe(r[:, 0], trials, trial_sharpes=sharpes).probability > 0.95
    m = bi.moments(r[:, 0])
    p = 1 - bi.probabilistic_sharpe(m.sharpe, m.n, m.skew, m.kurtosis)
    return bi.best_of_many(p, trials) < 0.05


def picks(kind: str, null: bi.Null, spread: float, rng: Rng) -> bool:
    """A picker of 10 out of 50 assets who knows nothing, over two years."""
    n, assets, hold = 2 * YEAR, 50, 21
    volatility = np.linspace(0.01, 0.03, assets) if kind == "low volatility" else 0.02
    r = rng.standard_normal((n, assets)) * volatility + rng.normal(0.0005, spread, assets)
    w = np.zeros((n, assets))
    names = rng.choice(assets, 10, replace=False)
    for start in range(0, n, hold):
        if kind == "random, monthly":
            names = rng.choice(assets, 10, replace=False)
        elif kind == "low volatility":
            names = np.arange(10)
        w[start : start + hold, names] = 0.1
    result = bi.random_portfolio_test(
        r,
        w,
        null=null,
        rebalance=np.arange(n) % hold == 0 if null == "redraw" else None,
        samples=199,
        seed=int(rng.integers(2**31)),
    )
    return result.p_value <= 0.05


def false_discovery(adjust: Callable[[Array], Array], any_error: bool, rng: Rng) -> float:
    """Twenty tests, ten with a real effect. Family-wise error or false share."""
    z = rng.standard_normal(20)
    z[:10] += 3
    rejected = adjust(np.asarray(2 * norm.sf(np.abs(z)))) <= 0.05
    false = int(rejected[10:].sum())
    return float(false > 0) if any_error else false / max(int(rejected.sum()), 1)


@dataclass(frozen=True)
class Row:
    table: str
    label: str
    trial: Callable[[Rng], bool | float]
    reps: int


def rows() -> list[Row]:
    psr = "Probabilistic Sharpe ratio above 0.95, true Sharpe ratio 0"
    ci = "95% interval for the Sharpe ratio misses the truth (0.1 per period)"
    alpha = "Alpha significant at 5%, true alpha 0, six factors"
    ct = "Clustered t-test at 5%, true mean 0, 1 to about 15 trades a cluster"
    best = "The best of N strategies with no skill passes at 5%, 252 days"
    skill = "Random-portfolio test at 5%, picks made without information"
    many = "Twenty tests, ten true effects"
    out = [
        Row(psr, "normal, 60 periods", partial(psr_rejects, normal, 60), 20_000),
        Row(psr, "normal, 252 periods", partial(psr_rejects, normal, 252), 20_000),
        Row(psr, "rare crashes, 60 periods", partial(psr_rejects, crashes, 60), 20_000),
        Row(psr, "rare crashes, 252 periods", partial(psr_rejects, crashes, 252), 20_000),
        Row(
            psr,
            "autocorrelation 0.2, 252 periods",
            partial(psr_rejects, partial(ar1, 0.2), 252),
            20_000,
        ),
    ]
    out += [
        Row(
            ci,
            "formula: rare crashes, 60 periods",
            partial(sharpe_interval_misses, crashes, 60),
            20_000,
        ),
        Row(
            ci, "bootstrap: rare crashes, 60 periods", partial(bootstrap_misses, crashes, 60), 4_000
        ),
    ]
    for name, method, reps in (
        ("formula", sharpe_interval_misses, 20_000),
        ("bootstrap", bootstrap_misses, 4_000),
    ):
        out += [
            Row(ci, f"{name}: normal, 252 periods", partial(method, normal, 252), reps),
            Row(ci, f"{name}: rare crashes, 252 periods", partial(method, crashes, 252), reps),
            Row(
                ci,
                f"{name}: autocorrelation 0.2, 252 periods",
                partial(method, partial(ar1, 0.2), 252),
                reps,
            ),
            Row(
                ci,
                f"{name}: autocorrelation 0.2, 1,260 periods",
                partial(method, partial(ar1, 0.2), 1260),
                reps,
            ),
        ]
    out += [
        Row(
            alpha,
            f"error autocorrelation {rho}, {n:,} periods",
            partial(alpha_rejects, rho, n),
            10_000,
        )
        for rho in (0.0, 0.3)
        for n in (252, 2520)
    ]
    out += [Row(ct, f"{g} clusters", partial(clustered_t_rejects, g), 20_000) for g in (5, 20, 100)]
    for n, rho in ((1, 0.0), (10, 0.0), (100, 0.0), (100, 0.5)):
        where = f"N = {n}" + (f", correlation {rho}" if rho else "")
        for correction, name in (
            ("none", "uncorrected"),
            ("dsr", "deflated Sharpe ratio above 0.95"),
            ("sidak", "`best_of_many` p-value"),
        ):
            out.append(Row(best, f"{where}: {name}", partial(best_of, n, rho, correction), 10_000))
    for n, rho in ((2, 0.99), (100, 0.5)):
        label = f"N = {n}, correlation {rho}: deflated by `effective_trials`"
        out.append(Row(best, label, partial(best_of, n, rho, "effective dsr"), 10_000))
    # Standard deviation across assets of the true average daily return.
    labels = {0.0: "no spread in average returns"}
    labels |= {
        s: f"average returns spread {100 * s * YEAR:.0f}% a year" for s in (0.0002, 0.0004, 0.001)
    }
    for kind in ("random, monthly", "random, held throughout"):
        for null in ("relabel", "redraw"):
            for spread, text in labels.items():
                if spread in (0.0002, 0.0004) and (null, kind) != (
                    "redraw",
                    "random, held throughout",
                ):
                    continue
                out.append(
                    Row(skill, f"{null}: {kind}, {text}", partial(picks, kind, null, spread), 4_000)
                )
    out.append(
        Row(
            skill,
            "relabel: the least volatile names, no spread in average returns",
            partial(picks, "low volatility", "relabel", 0.0),
            4_000,
        )
    )
    out += [
        Row(many, "Holm: any false rejection", partial(false_discovery, bi.holm, True), 20_000),
        Row(
            many,
            "Benjamini-Hochberg: false share of rejections",
            partial(false_discovery, bi.benjamini_hochberg, False),
            20_000,
        ),
    ]
    power = "Real skill found: one strategy in 100 has some, five years of daily returns"
    out += [
        Row(power, f"true Sharpe ratio {s} a year: {name}", partial(finds_skill, s, method), 10_000)
        for s in (1.0, 1.5, 2.0, 2.5, 3.0)
        for method, name in (
            ("dsr", "deflated Sharpe ratio above 0.95"),
            ("sidak", "`best_of_many` p-value at 5%"),
        )
    ]
    return out


def run(index: int, scale: float) -> tuple[float, int]:
    row = rows()[index]
    reps = max(100, round(row.reps * scale))
    rng = np.random.default_rng([2026, crc32(f"{row.table}/{row.label}".encode())])
    return float(np.mean([row.trial(rng) for _ in range(reps)])), reps


def tables(scale: float) -> str:
    todo = rows()
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        results = list(pool.map(partial(run, scale=scale), range(len(todo))))
    lines: list[str] = []
    current = ""
    for row, (rate, reps) in zip(todo, results, strict=True):
        if row.table != current:
            current = row.table
            lines += ["", f"### {current}", "", "| Case | Rate | Simulations |", "|---|---:|---:|"]
        lines.append(f"| {row.label} | {100 * rate:.1f}% | {reps:,} |")
    return "\n".join([*lines[1:], ""])


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure error rates by simulation.")
    parser.add_argument("--quick", action="store_true", help="a tenth of the work, print only")
    quick = parser.parse_args().quick
    text = tables(0.1 if quick else 1.0)
    print(text)
    if not quick:
        doc = DOC.read_text(encoding="utf-8")
        new = re.sub(
            r"(<!-- results -->\n).*(<!-- end results -->)",
            lambda m: f"{m[1]}\n{text}\n{m[2]}",
            doc,
            flags=re.DOTALL,
        )
        DOC.write_text(new, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
