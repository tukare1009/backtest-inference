"""Two strategies with good backtests. One was found by luck, the other forecasts.

    uv run python examples/skill_or_luck.py
    uv run python examples/skill_or_luck.py --figure docs/skill-or-luck.svg

Everything is synthetic, so the truth is known: a five-year market of 100
stocks, a search over 200 stock-picking rules that know nothing, and one
strategy that sees next month's returns through heavy noise.

Returns are measured against the equal-weighted market. That matters for the
search: the luck level assumes a strategy with no skill earns nothing on
average, which is false of a long-only portfolio in a rising market.
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

import backtest_inference as bi

type Array = NDArray[np.float64]

DAYS, STOCKS, MONTH, RULES, HELD = 1260, 100, 21, 200, 20
YEAR = 252
SEED = 0
FORECAST_CORRELATION = 0.05


@dataclass(frozen=True)
class Market:
    market: Array
    size: Array
    stocks: Array  # days by stocks, in excess of the risk-free rate


@dataclass(frozen=True)
class Strategy:
    name: str
    weights: Array
    active: Array  # returns less the equal-weighted market's
    trials: int
    trial_sharpes: Array | None


def make_market(rng: np.random.Generator) -> Market:
    """Returns driven by two factors plus noise of each stock's own."""
    market = rng.normal(0.06 / YEAR, 0.16 / math.sqrt(YEAR), DAYS)
    size = rng.normal(0.01 / YEAR, 0.08 / math.sqrt(YEAR), DAYS)
    beta, tilt = rng.normal(1.0, 0.25, STOCKS), rng.normal(0.0, 0.5, STOCKS)
    own = rng.normal(0.0, 0.25 / math.sqrt(YEAR), (DAYS, STOCKS))
    return Market(market, size, np.outer(market, beta) + np.outer(size, tilt) + own)


def hold_top(scores: Array) -> Array:
    """Equal weights in the highest-scored stocks each month, as daily rows."""
    top = np.argsort(scores, axis=1)[:, -HELD:]
    monthly = np.zeros_like(scores)
    np.put_along_axis(monthly, top, 1 / HELD, axis=1)
    return np.repeat(monthly, MONTH, axis=0)


def active_returns(m: Market, weights: Array) -> Array:
    result: Array = (weights * m.stocks).sum(axis=1) - m.stocks.mean(axis=1)
    return result


def lucky(m: Market, rng: np.random.Generator) -> Strategy:
    """Try 200 rules that score stocks at random and keep the best backtest."""
    tried = []
    for _ in range(RULES):
        weights = hold_top(rng.standard_normal((DAYS // MONTH, STOCKS)))
        tried.append((weights, active_returns(m, weights)))
    sharpes = np.array([float(bi.sharpe_ratio(r)) for _, r in tried])
    weights, active = tried[int(np.argmax(sharpes))]
    return Strategy("Best of 200 random rules", weights, active, RULES, sharpes)


def skilled(m: Market, rng: np.random.Generator) -> Strategy:
    """One strategy, tried once, whose forecast is weakly correlated with the truth."""
    ahead = m.stocks.reshape(DAYS // MONTH, MONTH, STOCKS).sum(axis=1)
    truth = (ahead - ahead.mean(axis=1, keepdims=True)) / ahead.std(axis=1, keepdims=True)
    c = FORECAST_CORRELATION
    forecast = c * truth + math.sqrt(1 - c**2) * rng.standard_normal(truth.shape)
    weights = hold_top(forecast)
    return Strategy("One noisy forecast", weights, active_returns(m, weights), 1, None)


def report(m: Market, s: Strategy) -> list[tuple[str, str]]:
    """The checks, in the order a reviewer would ask for them."""
    annual = math.sqrt(YEAR)
    relative = m.stocks - m.stocks.mean(axis=1, keepdims=True)
    x = bi.moments(s.active)
    psr = bi.probabilistic_sharpe(x.sharpe, x.n, x.skew, x.kurtosis)
    low, high = (annual * v for v in bi.sharpe_interval(s.active))
    boot = bi.bootstrap_interval(s.active, paths=4000)
    deflated = bi.deflated_sharpe(s.active, s.trials, trial_sharpes=s.trial_sharpes)
    chance = bi.best_of_many(1 - psr, s.trials)
    random = bi.random_portfolio_test(relative, s.weights, samples=4000)
    fit = bi.factor_attribution(s.active, {"market": m.market, "size": m.size})
    # 10,000 alternative five-year histories.
    paths = bi.simulate_paths(s.active)
    return [
        ("Sharpe ratio against the market, annualized", f"{x.sharpe * annual:.2f}"),
        ("  95% interval, formula", f"{low:.2f} to {high:.2f}"),
        ("  95% interval, bootstrap", f"{boot.low * annual:.2f} to {boot.high * annual:.2f}"),
        ("Strategies tried", f"{s.trials}"),
        ("Probabilistic Sharpe ratio, ignoring the search", f"{psr:.3f}"),
        ("Best Sharpe ratio expected from luck", f"{deflated.luck_level * annual:.2f}"),
        ("Deflated Sharpe ratio", f"{deflated.probability:.3f}"),
        ("p-value for the best of all tried", f"{chance:.3f}"),
        ("p-value against random portfolios, one trial", f"{random.p_value:.4f}"),
        (
            "  the same, for the best of all tried",
            f"{bi.best_of_many(random.p_value, s.trials):.3f}",
        ),
        ("Alpha a year beyond market and size", f"{fit.alpha * YEAR:.1%} (t = {fit.alpha_t:.1f})"),
        ("Drawdown against the market, observed", f"{float(bi.max_drawdown(s.active)):.0%}"),
        ("  worst 5% of simulated histories", f"{np.quantile(paths.max_drawdown, 0.05):.0%}"),
    ]


def draw(path: Path, found: Strategy, real: Strategy) -> None:
    """The Sharpe ratios of all 200 random rules, with the two strategies marked."""
    import matplotlib

    matplotlib.use("svg")
    matplotlib.rcParams.update({"svg.hashsalt": "skill-or-luck", "font.family": "DejaVu Sans"})
    import matplotlib.pyplot as plt

    assert found.trial_sharpes is not None
    annual = math.sqrt(YEAR)
    tried = found.trial_sharpes * annual
    luck = bi.deflated_sharpe(found.active, found.trials, trial_sharpes=found.trial_sharpes)
    ink, soft, grid, blue, orange = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"

    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor="white")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.14)
    edges = np.arange(-1.6, 1.81, 0.2)
    counts, _ = np.histogram(tried, edges)
    assert counts.sum() == tried.size
    ax.bar(edges[:-1] + 0.1, counts, width=0.185, color=blue, zorder=2)

    top = counts.max() * 1.12
    level = luck.luck_level * annual
    ax.plot([level] * 2, [0, top * 0.62], color=soft, lw=1.5, dashes=(6, 4), zorder=3)
    best, single = tried.max(), float(bi.sharpe_ratio(real.active)) * annual
    plate = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
    for x, y, color, text in (
        (single, 0.84, orange, f"One noisy forecast, tried once: {single:.2f}"),
        (level, 0.62, None, f"Best expected from luck: {level:.2f}"),
        (best, 0.40, blue, f"Best of the 200: {best:.2f}"),
    ):
        if color:
            ax.plot([x] * 2, [0, top * y], color=grid, lw=1, zorder=1)
            ax.plot(x, top * 0.03, "o", ms=10, mfc=color, mec="white", mew=2, zorder=5)
        ax.text(x + 0.04, top * y, text, color=ink, fontsize=9, va="top", bbox=plate)
    ax.set(xlim=(-1.7, 2.75), ylim=(0, top))
    ax.set_xticks(np.arange(-1.5, 2.6, 0.5))
    ax.set_yticks(range(0, 41, 10))
    ax.yaxis.grid(color=grid, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=soft, labelsize=9)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.set_xlabel("Annualized Sharpe ratio against the market", color=soft, fontsize=9)
    title = "200 random rules, and the one a search would report"
    fig.text(0.035, 0.925, title, color=ink, fontsize=13, weight="bold")
    subtitle = (
        "Number of rules by backtest Sharpe ratio. Synthetic market, five years of daily returns."
    )
    fig.text(0.035, 0.865, subtitle, color=soft, fontsize=9.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None})


def main() -> None:
    parser = argparse.ArgumentParser(description="Skill or luck, on a synthetic market.")
    parser.add_argument("--figure", type=Path, help="also draw the search to this SVG file")
    figure = parser.parse_args().figure
    rng = np.random.default_rng(SEED)
    market = make_market(rng)
    strategies = [lucky(market, rng), skilled(market, rng)]
    columns = [report(market, s) for s in strategies]
    print(f"{'':<50}{strategies[0].name:>26}{strategies[1].name:>22}")
    for (label, a), (_, b) in zip(*columns, strict=True):
        print(f"{label:<50}{a:>26}{b:>22}")
    if figure:
        draw(figure, *strategies)


if __name__ == "__main__":
    main()
