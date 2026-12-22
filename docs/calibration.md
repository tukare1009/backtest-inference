# Calibration

How often each method is wrong when the truth is known. Every table is written
by one command, about fifteen minutes on eight cores:

```bash
uv run python studies/calibration.py           # rewrites the tables below
uv run python studies/calibration.py --quick   # a tenth of the simulations
```

All rates should be 5% except in the last two tables, whose headings and labels
say what is counted. The simulation error (two standard errors) at a 5% rate is
0.3 points with 20,000 simulations, 0.4 with 10,000 and 0.7 with 4,000.

What the tables say:

- **Autocorrelation is the main enemy of the Sharpe ratio formulas.** At 0.2,
  a one-sided 5% test rejects 9% of the time, and a longer sample does not help.
  The block bootstrap mostly repairs the interval.
- **Rare crashes fool short samples.** With 60 returns the skew and kurtosis
  corrections often have no crash to learn from.
- **The deflated Sharpe ratio is far stricter than 5%.** It asks the winner to
  beat the average lucky winner by a further 1.64 standard errors. That costs
  power: it finds a real strategy in a search about a third as often as
  `best_of_many` does.
- **Correlated trials make both corrections stricter**, since fewer than N
  independent things were tried.
- **Relabelling holds its rate; redrawing does not for a strategy that holds
  its names** when assets differ in average return.
- **The random-portfolio test takes a volatility tilt for skill.** Every asset in
  that row has the same expected return, and holding the calmest ones still
  "beats" random picks 41.5% of the time, because the statistic is a Sharpe
  ratio.

<!-- results -->

### Probabilistic Sharpe ratio above 0.95, true Sharpe ratio 0

| Case | Rate | Simulations |
|---|---:|---:|
| normal, 60 periods | 4.9% | 20,000 |
| normal, 252 periods | 5.2% | 20,000 |
| rare crashes, 60 periods | 9.1% | 20,000 |
| rare crashes, 252 periods | 5.1% | 20,000 |
| autocorrelation 0.2, 252 periods | 9.0% | 20,000 |

### 95% interval for the Sharpe ratio misses the truth (0.1 per period)

| Case | Rate | Simulations |
|---|---:|---:|
| formula: normal, 252 periods | 4.9% | 20,000 |
| formula: rare crashes, 252 periods | 6.4% | 20,000 |
| formula: autocorrelation 0.2, 252 periods | 11.1% | 20,000 |
| formula: autocorrelation 0.2, 1,260 periods | 10.6% | 20,000 |
| bootstrap: normal, 252 periods | 6.2% | 4,000 |
| bootstrap: rare crashes, 252 periods | 6.6% | 4,000 |
| bootstrap: autocorrelation 0.2, 252 periods | 6.9% | 4,000 |
| bootstrap: autocorrelation 0.2, 1,260 periods | 6.4% | 4,000 |

### Alpha significant at 5%, true alpha 0, six factors

| Case | Rate | Simulations |
|---|---:|---:|
| error autocorrelation 0.0, 252 periods | 5.5% | 10,000 |
| error autocorrelation 0.0, 2,520 periods | 4.9% | 10,000 |
| error autocorrelation 0.3, 252 periods | 7.8% | 10,000 |
| error autocorrelation 0.3, 2,520 periods | 6.0% | 10,000 |

### Clustered t-test at 5%, true mean 0, 1 to about 15 trades a cluster

| Case | Rate | Simulations |
|---|---:|---:|
| 5 clusters | 5.8% | 20,000 |
| 20 clusters | 5.5% | 20,000 |
| 100 clusters | 4.9% | 20,000 |

### The best of N strategies with no skill passes at 5%, 252 days

| Case | Rate | Simulations |
|---|---:|---:|
| N = 1: uncorrected | 5.0% | 10,000 |
| N = 1: deflated Sharpe ratio above 0.95 | 5.0% | 10,000 |
| N = 1: `best_of_many` p-value | 4.6% | 10,000 |
| N = 10: uncorrected | 39.4% | 10,000 |
| N = 10: deflated Sharpe ratio above 0.95 | 0.0% | 10,000 |
| N = 10: `best_of_many` p-value | 4.9% | 10,000 |
| N = 100: uncorrected | 99.3% | 10,000 |
| N = 100: deflated Sharpe ratio above 0.95 | 0.1% | 10,000 |
| N = 100: `best_of_many` p-value | 5.2% | 10,000 |
| N = 100, correlation 0.5: uncorrected | 56.9% | 10,000 |
| N = 100, correlation 0.5: deflated Sharpe ratio above 0.95 | 1.4% | 10,000 |
| N = 100, correlation 0.5: `best_of_many` p-value | 2.5% | 10,000 |

### Random-portfolio test at 5%, picks made without information

| Case | Rate | Simulations |
|---|---:|---:|
| relabel: random, monthly, same average return | 4.7% | 4,000 |
| relabel: random, monthly, average returns differ | 4.8% | 4,000 |
| redraw: random, monthly, same average return | 4.8% | 4,000 |
| redraw: random, monthly, average returns differ | 5.2% | 4,000 |
| relabel: random, held throughout, same average return | 4.4% | 4,000 |
| relabel: random, held throughout, average returns differ | 4.8% | 4,000 |
| redraw: random, held throughout, same average return | 4.9% | 4,000 |
| redraw: random, held throughout, average returns differ | 13.8% | 4,000 |
| relabel: the least volatile names, same average return | 41.5% | 4,000 |

### Twenty tests, ten true effects

| Case | Rate | Simulations |
|---|---:|---:|
| Holm: any false rejection | 3.3% | 20,000 |
| Benjamini-Hochberg: false share of rejections | 2.5% | 20,000 |

### Real skill found: one of 100 has a true Sharpe ratio of 1.5 a year, five years

| Case | Rate | Simulations |
|---|---:|---:|
| deflated Sharpe ratio above 0.95 | 15.7% | 10,000 |
| `best_of_many` p-value at 5% | 52.3% | 10,000 |

<!-- end results -->
