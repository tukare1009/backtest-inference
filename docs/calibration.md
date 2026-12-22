# Calibration

How often each method is wrong when the truth is known. Every table is written
by one command, about five minutes on eight cores:

```bash
uv run python studies/calibration.py           # rewrites the tables below
uv run python studies/calibration.py --quick   # a tenth of the simulations
```

All rates should be 5% except in the last two tables, whose headings and labels
say what is counted. The simulation error (two standard errors) at a 5% rate is
0.3 points with 20,000 simulations, 0.4 with 10,000 and 0.7 with 4,000.

What the tables say:

- **Autocorrelation is the main enemy of the Sharpe ratio formulas.** At 0.2,
  a one-sided 5% test rejects 9% of the time, and the interval misses about 11%
  of the time however long the sample. The block bootstrap repairs part of that
  at 252 periods and most of it at 1,260.
- **Rare crashes fool short samples.** With 60 returns the skew and kurtosis
  corrections often have no crash to learn from. A 95% interval then misses
  about 12% of the time, and the bootstrap is no better.
- **The deflated Sharpe ratio is far stricter than 5%.** It asks the winner to
  beat the average lucky winner by a further 1.64 standard errors. The price in
  power depends on how good the real strategy is. In the last table (100 trials,
  five years) it finds a true Sharpe ratio of 1.0 a seventh as often as
  `best_of_many`, 1.5 a third as often, and 2.5 or more nearly as often.
- **Correlated trials make both corrections stricter**, since fewer than N
  independent things were tried. Deflating by `effective_trials` gives back a
  little of that.
- **Relabelling holds its rate; redrawing does not for a strategy that holds
  its names** when assets differ in true average return. The harm grows with the
  spread, given as the standard deviation across assets of the true average
  return: slight at 5% a year, 6% rejections at 10%, 14% at 25%. The widest
  is there to show the failure clearly, not as a typical value.
- **The random-portfolio test takes a volatility tilt for skill.** Every asset in
  that row has the same expected return, and holding the calmest ones still
  "beats" random picks 40% of the time, because the statistic is a Sharpe
  ratio.

<!-- results -->

### Probabilistic Sharpe ratio above 0.95, true Sharpe ratio 0

| Case | Rate | Simulations |
|---|---:|---:|
| normal, 60 periods | 5.1% | 20,000 |
| normal, 252 periods | 4.9% | 20,000 |
| rare crashes, 60 periods | 8.9% | 20,000 |
| rare crashes, 252 periods | 4.9% | 20,000 |
| autocorrelation 0.2, 252 periods | 9.1% | 20,000 |

### 95% interval for the Sharpe ratio misses the truth (0.1 per period)

| Case | Rate | Simulations |
|---|---:|---:|
| formula: rare crashes, 60 periods | 11.8% | 20,000 |
| bootstrap: rare crashes, 60 periods | 11.6% | 4,000 |
| formula: normal, 252 periods | 4.7% | 20,000 |
| formula: rare crashes, 252 periods | 6.4% | 20,000 |
| formula: autocorrelation 0.2, 252 periods | 10.5% | 20,000 |
| formula: autocorrelation 0.2, 1,260 periods | 10.8% | 20,000 |
| bootstrap: normal, 252 periods | 4.9% | 4,000 |
| bootstrap: rare crashes, 252 periods | 7.0% | 4,000 |
| bootstrap: autocorrelation 0.2, 252 periods | 8.0% | 4,000 |
| bootstrap: autocorrelation 0.2, 1,260 periods | 5.9% | 4,000 |

### Alpha significant at 5%, true alpha 0, six factors

| Case | Rate | Simulations |
|---|---:|---:|
| error autocorrelation 0.0, 252 periods | 5.9% | 10,000 |
| error autocorrelation 0.0, 2,520 periods | 5.2% | 10,000 |
| error autocorrelation 0.3, 252 periods | 8.1% | 10,000 |
| error autocorrelation 0.3, 2,520 periods | 6.2% | 10,000 |

### Clustered t-test at 5%, true mean 0, 1 to about 15 trades a cluster

| Case | Rate | Simulations |
|---|---:|---:|
| 5 clusters | 5.5% | 20,000 |
| 20 clusters | 5.5% | 20,000 |
| 100 clusters | 5.2% | 20,000 |

### The best of N strategies with no skill passes at 5%, 252 days

| Case | Rate | Simulations |
|---|---:|---:|
| N = 1: uncorrected | 5.1% | 10,000 |
| N = 1: deflated Sharpe ratio above 0.95 | 5.2% | 10,000 |
| N = 1: `best_of_many` p-value | 4.6% | 10,000 |
| N = 10: uncorrected | 40.5% | 10,000 |
| N = 10: deflated Sharpe ratio above 0.95 | 0.1% | 10,000 |
| N = 10: `best_of_many` p-value | 5.2% | 10,000 |
| N = 100: uncorrected | 99.4% | 10,000 |
| N = 100: deflated Sharpe ratio above 0.95 | 0.1% | 10,000 |
| N = 100: `best_of_many` p-value | 4.8% | 10,000 |
| N = 100, correlation 0.5: uncorrected | 56.5% | 10,000 |
| N = 100, correlation 0.5: deflated Sharpe ratio above 0.95 | 1.6% | 10,000 |
| N = 100, correlation 0.5: `best_of_many` p-value | 2.7% | 10,000 |
| N = 2, correlation 0.99: deflated by `effective_trials` | 5.5% | 10,000 |
| N = 100, correlation 0.5: deflated by `effective_trials` | 2.4% | 10,000 |

### Random-portfolio test at 5%, picks made without information

| Case | Rate | Simulations |
|---|---:|---:|
| relabel: random, monthly, no spread in average returns | 5.0% | 4,000 |
| relabel: random, monthly, average returns spread 25% a year | 5.0% | 4,000 |
| redraw: random, monthly, no spread in average returns | 4.6% | 4,000 |
| redraw: random, monthly, average returns spread 25% a year | 5.2% | 4,000 |
| relabel: random, held throughout, no spread in average returns | 4.9% | 4,000 |
| relabel: random, held throughout, average returns spread 25% a year | 5.1% | 4,000 |
| redraw: random, held throughout, no spread in average returns | 4.8% | 4,000 |
| redraw: random, held throughout, average returns spread 5% a year | 5.3% | 4,000 |
| redraw: random, held throughout, average returns spread 10% a year | 6.3% | 4,000 |
| redraw: random, held throughout, average returns spread 25% a year | 13.9% | 4,000 |
| relabel: the least volatile names, no spread in average returns | 40.3% | 4,000 |

### Twenty tests, ten true effects

| Case | Rate | Simulations |
|---|---:|---:|
| Holm: any false rejection | 3.4% | 20,000 |
| Benjamini-Hochberg: false share of rejections | 2.6% | 20,000 |

### Real skill found: one strategy in 100 has some, five years of daily returns

| Case | Rate | Simulations |
|---|---:|---:|
| true Sharpe ratio 1.0 a year: deflated Sharpe ratio above 0.95 | 2.0% | 10,000 |
| true Sharpe ratio 1.0 a year: `best_of_many` p-value at 5% | 14.2% | 10,000 |
| true Sharpe ratio 1.5 a year: deflated Sharpe ratio above 0.95 | 15.6% | 10,000 |
| true Sharpe ratio 1.5 a year: `best_of_many` p-value at 5% | 52.0% | 10,000 |
| true Sharpe ratio 2.0 a year: deflated Sharpe ratio above 0.95 | 53.5% | 10,000 |
| true Sharpe ratio 2.0 a year: `best_of_many` p-value at 5% | 87.6% | 10,000 |
| true Sharpe ratio 2.5 a year: deflated Sharpe ratio above 0.95 | 87.8% | 10,000 |
| true Sharpe ratio 2.5 a year: `best_of_many` p-value at 5% | 98.7% | 10,000 |
| true Sharpe ratio 3.0 a year: deflated Sharpe ratio above 0.95 | 98.7% | 10,000 |
| true Sharpe ratio 3.0 a year: `best_of_many` p-value at 5% | 100.0% | 10,000 |

<!-- end results -->
