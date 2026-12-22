# backtest-inference

Statistics for telling skill from luck in a backtest. Try enough strategies and
one will look good; this library asks how good it should have looked by chance,
how wide the uncertainty is, and whether the choice of assets did any work.

It covers Sharpe ratio inference (standard errors, the probabilistic and
deflated Sharpe ratios, track record length), block and cluster bootstraps, a
random-portfolio test, factor attribution with Newey-West errors, corrections
for many tests, and a register that counts trials and guards held-out data.
Python 3.12 or later, numpy and scipy only.

## The example

A synthetic market where the truth is known. The first strategy is the best of
200 stock-picking rules that choose at random. The second makes one weak but
real forecast and was tried once.

![Histogram of the Sharpe ratios of 200 random rules, with the best of them at 1.49 and the real forecast at 1.20](docs/skill-or-luck.svg)

```text
                                                    Best of 200 random rules    One noisy forecast
Sharpe ratio against the market, annualized                             1.49                  1.20
  95% interval, formula                                         0.61 to 2.37          0.32 to 2.08
  95% interval, bootstrap                                       0.68 to 2.39          0.30 to 2.05
Strategies tried                                                         200                     1
Probabilistic Sharpe ratio, ignoring the search                        1.000                 0.996
Best Sharpe ratio expected from luck                                    1.29                  0.00
Deflated Sharpe ratio                                                  0.671                 0.996
p-value for the best of all tried                                      0.087                 0.004
p-value against random portfolios, one trial                          0.0005                0.0035
  the same, for the best of all tried                                  0.095                 0.003
Alpha a year beyond market and size                           7.5% (t = 3.6)        6.0% (t = 2.5)
Drawdown against the market, observed                                    -5%                   -9%
  worst 5% of simulated histories                                        -9%                  -11%
```

The lucky rule has the better Sharpe ratio, a confidence interval clear of zero
and a significant alpha. Only the lines that count the 200 trials give it away.
This is one draw; [docs/calibration.md](docs/calibration.md) has error rates over
thousands.

```bash
uv sync
uv run python examples/skill_or_luck.py                                    # the table
uv run python examples/skill_or_luck.py --figure docs/skill-or-luck.svg    # and the chart
```

## Use

Not on PyPI. Install from the repository:

```bash
pip install git+https://github.com/tukare1009/backtest-inference
```

```python
import backtest_inference as bi

x = bi.moments(returns)  # per period, never annualized
bi.sharpe_interval(returns)  # 95% interval
bi.deflated_sharpe(returns, 200, trial_sharpes=all_sharpes)  # after 200 trials
bi.required_sharpe(200, n=1260)  # the hurdle, before looking
bi.bootstrap_interval(returns, bi.expected_shortfall)  # any statistic
bi.random_portfolio_test(asset_returns, weights)  # did the picks matter?
bi.factor_attribution(returns, {"market": mkt, "size": smb})
```

Input is plain arrays, and the package ships its types. Bad input raises an
error that says what is wrong: missing or infinite values, empty input, constant
returns where a spread is needed, a loss of more than 100%, a missing cluster
label, excess kurtosis where raw is expected, a rank-deficient regression.
Nothing is dropped or filled in silently.

A register keeps the trial count honest and stops code from reading a held-out
period by accident:

```python
register = bi.load_register("research.toml")  # format: src/backtest_inference/register.py
register.hurdle(n=1260)  # Sharpe ratio needed after everything tried
register.guard("final-year", days_to_load)  # raises while that period is sealed
```

## How it was checked

- **Against the papers.** Tests reproduce the worked examples and table entries
  printed in Bailey and López de Prado (2012, 2014), Lo (2002), Patton, Politis
  and White (2009) and Benjamini and Hochberg (1995).
- **Against other software.** Newey-West, clustered errors and multiple-test
  corrections match statsmodels and scipy; block lengths match arch.
- **By enumeration.** The random-portfolio test matches every possible
  relabelling on small cases.
- **By simulation.** [docs/calibration.md](docs/calibration.md) measures how
  often each method errs when the truth is known, including cases built to
  break it.

[docs/methods.md](docs/methods.md) lists each formula with its source, its
assumptions, and which sources were not read directly.

## Limits worth knowing first

- Most Sharpe ratio formulas assume independent returns. Autocorrelation makes
  them overconfident.
- The deflated Sharpe ratio is a strict test. In simulation it passes 0.1% of
  the best of 100 strategies with no skill, not 5%, and it finds real skill
  less often than `best_of_many`, which has the stated error rate when trials
  are independent. With one skilled strategy among 100 and five years of data it
  finds a true Sharpe ratio of 1.5 a year 16% of the time against 52%, and
  one of 3.0 99% against 100%.
- A trial count is only as good as the record of what was tried. No formula
  recovers trials nobody wrote down.
- The random-portfolio test cannot tell selection from a tilt that happened to
  pay, such as holding low-volatility names.
- None of this detects look-ahead, survivorship or cost errors in the backtest
  itself.

## Related work

[arch](https://github.com/bashtage/arch) has a broader set of time-series
bootstraps and tests for data snooping.
[jsharpe](https://pypi.org/project/jsharpe/) and
[deflated-sharpe](https://pypi.org/project/deflated-sharpe/) also implement the
probabilistic or deflated Sharpe ratio.

MIT licence. Not investment advice.
