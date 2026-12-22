# Methods

What each function computes, where the formula comes from, how it was checked
and where it fails. Error rates are in [calibration.md](calibration.md).

**Read** below means the cited formula or numbers were compared with the text of
the paper. **Not read** means the source was not opened: the formula was checked
another way, which is stated.

Notation: `SR` is the per-period Sharpe ratio, `n` the number of returns, `Φ` the
standard normal distribution function, `N` the number of trials, `V` the variance
of the trials' estimated Sharpe ratios, `γ` Euler's constant.

## Sharpe ratio

| Function | Formula | Source and check |
|---|---|---|
| `sharpe_standard_error` | √((1 − skew·SR + (kurt − 1)/4·SR²) / (n − 1)) | [BLP 2012] section 2.5, read: their eq. 8 gives the variance with n, and the estimate below it uses n − 1. With normal returns, [Lo 2002] eq. 9 and table 1, read; Lo divides by n. The skew and kurtosis form is usually credited to Mertens (2002), not read. |
| `probabilistic_sharpe` | Φ((SR − benchmark) / standard error) | [BLP 2012] eq. 11 and the example on p. 10, read |
| `min_track_record_length` | 1 + (1 − skew·SR + (kurt − 1)/4·SR²)·(z / (SR − benchmark))² | [BLP 2012] eq. 13 and figures 8 to 11, read |
| `expected_max_sharpe` | √V·((1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))) | The form printed under [BLP 2014] eq. 2 (eq. 1 with mean zero), read. Below N = 3, the larger of this and the exact value; see below. `exact=True` integrates the distribution of the maximum: checked against the closed forms for N = 2 and 3 and by simulation |
| `deflated_sharpe` | `probabilistic_sharpe` with that maximum as the benchmark | [BLP 2014] eq. 2 and the example on p. 10 (three values), read |
| `effective_trials` | ρ + (1 − ρ)·N, ρ the average correlation | [BLP 2014] eq. 9, read. The authors call it an interpolation |
| `required_sharpe` | `deflated_sharpe` solved for SR | Derived here; tested by substituting back |

**Assumptions.** Independent, identically distributed returns with finite fourth
moment, and `n` large enough for a normal approximation. [BLP 2012] section 2.4
says the standard error appears to be valid for any stationary and ergodic
returns. The simulations here do not bear that out for serial correlation: at an
autocorrelation of 0.2, a one-sided 5% test rejects about 9% of the time at 252
periods. Negative autocorrelation should err the other way (not simulated).
Estimated skew and kurtosis are noisy in short samples and miss a crash that has
not happened yet.

**Few or fractional trials.** The closed form for the expected maximum is 7.9% low
at N = 2 and negative below N = 1.28, where deflating by it would *raise*
significance. `effective_trials` returns such counts for near-identical
variants. Under three trials the library takes the larger of the closed form and
the exact value. They cross once, near 2.8, so the result has no jump, is never
negative and never falls as N grows. For a whole N the best of N independent
trials has distribution function F^N; for a fractional N that power is taken as
the definition.

**The deflated Sharpe ratio** takes a strategy with no skill to earn zero on
average, so feed it returns against a benchmark or a hedge, not a long-only
portfolio's total return. `V` from the trials' own Sharpe ratios also grows when
trials differ in cost or skill, which raises the bar. Correlated trials make the
raw count too strict; `effective_trials` may be passed instead, with all the
trials' Sharpe ratios. The benchmark is the *average* best of N, and the result
must beat it by a further 1.64 standard errors, so its error rate is far below
5%. `best_of_many` applies the Šidák correction, 1 − (1 − p)^N, to the p-value
instead and has the stated rate when trials are independent.

**The standard error uses the observed ratio**, as the papers do, and not the
benchmark. The difference is small at daily frequency and matters for short
monthly records.

## Bootstrap

| Function | Method | Source and check |
|---|---|---|
| `stationary_indices` | Blocks of geometric length from uniform random starts, wrapping | Politis and Romano (1994), not read. The variance of the resampled mean is tested against its closed form, and every row against equal probability at several horizons |
| `optimal_block_length` | (G²/g²)^(1/3)·n^(1/3), where g = Σλ(k/M)R(k) is the long-run variance, G = Σλ(k/M)\|k\|R(k), and λ is the flat-top window | Politis and White (2004), not read; the correction [PPW 2009], read. Tests reproduce its tables 1 and 2 and agree with arch. As in the authors' code, the cutoff counts from the first insignificant lag |
| `bootstrap_interval` | Percentile interval | Coverage measured by simulation |
| `cluster_bootstrap_mean` | Whole clusters drawn with replacement | Width tested against the closed form for equal clusters |
| `simulate_paths` | Compounded resampled paths | Drawdown and return tested by hand |

**Assumptions.** A stationary series, with dependence that dies out within a few
blocks. A bootstrap cannot produce a regime that the sample lacks. The block
rule is optimal for the variance of the *mean*; for other statistics it is a
starting point.

**A horizon that is not the sample length** is where an implementation can go
wrong: drawing rows for the longer horizon and then taking the remainder by `n`
makes the early rows more likely. Here blocks start in and wrap at `n`.

## Averages and many tests

| Function | Method | Source and check |
|---|---|---|
| `clustered_t` | Cluster-robust variance times G/(G − 1), t with G − 1 degrees of freedom | [Cameron and Miller 2015] eq. 12, read; matches statsmodels |
| `mean_without_best`, `mean_without_best_clusters` | The mean after removing the largest k | A description, not a test |
| `holm` | Step-down p-values | Holm (1979), not read; matches statsmodels |
| `benjamini_hochberg` | Step-up p-values | [Benjamini and Hochberg 1995] section 3.2, read; matches scipy |

**Assumptions.** Clusters are independent of each other and there are enough of
them. Holm needs no assumption about dependence between tests;
Benjamini-Hochberg is proved for independent ones.

## Factor attribution

`newey_west` is least squares with Bartlett-weighted autocovariances up to
floor(4·(n/100)^(2/9)) lags by default, without a small-sample factor. Newey and
West (1987) was not read; results match statsmodels to rounding.
`factor_attribution` names the intercept alpha.

**Assumptions.** Constant loadings, returns net of the risk-free rate, and
factors that are themselves returns of portfolios. Omitted factors end up in
alpha. No factor data is included.

## Random portfolios

`random_portfolio_test` gives the strategy's own weights to random assets and
counts how often the result is at least as good. The p-value is
(1 + count) / (samples + 1), after Phipson and Smyth (2010), of which only the
abstract was read; both nulls are tested against full enumeration.

- `relabel` swaps asset identities once for the whole history. It keeps the
  strategy's turnover. It is exact when, without skill, the strategy would have
  been as likely to hold any relabelling of its assets.
- `redraw` picks again at each rebalance. It handles a changing universe, but a
  redrawn portfolio averages over many names while a strategy that holds does
  not. If assets differ in true average return, a slow strategy looks unusual when
  it is only undiversified, and the test rejects too often. How much depends on
  that spread, which a user cannot observe: [calibration.md](calibration.md) has
  rows from 5% to 25% a year. A missing return is an error unless `eligible`
  says which assets were available.

**Fails when** the strategy leans on any characteristic that paid in the sample.
Low-volatility names give a high Sharpe ratio with no forecast at all.

## Risk statistics

`max_drawdown` counts the starting capital as the first peak.
`expected_shortfall` averages exactly the worst `tail` share of returns, with a
fractional weight on the last one. `value_at_risk` is the empirical quantile
without interpolation. These are definitions; they were tested by hand and
against the normal closed form, not against a paper.

## References

- [BLP 2012] D. Bailey and M. López de Prado, "The Sharpe Ratio Efficient
  Frontier", *Journal of Risk* 15(2), 2012.
  [PDF](https://www.davidhbailey.com/dhbpapers/sharpe-frontier.pdf)
- [BLP 2014] D. Bailey and M. López de Prado, "The Deflated Sharpe Ratio:
  Correcting for Selection Bias, Backtest Overfitting and Non-Normality",
  *Journal of Portfolio Management* 40(5), 2014.
  [PDF](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)
- [Lo 2002] A. Lo, "The Statistics of Sharpe Ratios", *Financial Analysts
  Journal* 58(4), 2002.
- [PPW 2009] A. Patton, D. Politis and H. White, "Correction to 'Automatic
  Block-Length Selection for the Dependent Bootstrap'", *Econometric Reviews*
  28(4), 2009.
- [Cameron and Miller 2015] A. C. Cameron and D. Miller, "A Practitioner's Guide
  to Cluster-Robust Inference", *Journal of Human Resources* 50(2), 2015.
- [Benjamini and Hochberg 1995] Y. Benjamini and Y. Hochberg, "Controlling the
  False Discovery Rate", *Journal of the Royal Statistical Society B* 57(1), 1995.
- S. Holm, "A Simple Sequentially Rejective Multiple Test Procedure",
  *Scandinavian Journal of Statistics* 6(2), 1979.
- E. Mertens, "Comments on Variance of the IID Estimator in Lo (2002)", working
  paper, 2002.
- W. Newey and K. West, "A Simple, Positive Semi-Definite, Heteroskedasticity and
  Autocorrelation Consistent Covariance Matrix", *Econometrica* 55(3), 1987.
- B. Phipson and G. Smyth, "Permutation P-values Should Never Be Zero",
  *Statistical Applications in Genetics and Molecular Biology* 9(1), 2010.
- D. Politis and J. Romano, "The Stationary Bootstrap", *Journal of the American
  Statistical Association* 89(428), 1994.
- D. Politis and H. White, "Automatic Block-Length Selection for the Dependent
  Bootstrap", *Econometric Reviews* 23(1), 2004.
