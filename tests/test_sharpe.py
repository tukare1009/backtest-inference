"""Sharpe ratio inference against the papers' own numbers and against simulation."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats as sps

import backtest_inference as bi

# Bailey and Lopez de Prado (2014), "A numerical example", p. 10.
SR, V = 2.5 / math.sqrt(250), 0.5 / 250


def paper_dsr(n_trials: float, skew: float, kurtosis: float) -> float:
    luck = bi.expected_max_sharpe(n_trials, V)
    return bi.probabilistic_sharpe(SR, 1250, skew, kurtosis, luck)


def test_deflated_sharpe_paper_example() -> None:
    assert bi.expected_max_sharpe(100, V) == pytest.approx(0.1132, abs=5e-5)
    assert paper_dsr(100, -3, 10) == pytest.approx(0.9004, abs=5e-5)
    assert paper_dsr(46, -3, 10) == pytest.approx(0.9505, abs=5e-5)
    assert paper_dsr(88, 0, 3) == pytest.approx(0.9505, abs=5e-5)


def test_probabilistic_sharpe_paper_example() -> None:
    """Bailey and Lopez de Prado (2012), section 3 (p. 10): a two-year monthly record."""
    assert bi.probabilistic_sharpe(0.458, 24) == pytest.approx(0.982, abs=5e-4)
    assert bi.probabilistic_sharpe(0.458, 24, -2.448, 10.164) == pytest.approx(0.913, abs=5e-4)
    # The paper prints its inputs to three digits, which moves this one by 0.0005.
    assert bi.probabilistic_sharpe(0.458, 36, -2.448, 10.164) == pytest.approx(0.953, abs=1e-3)


@pytest.mark.parametrize(
    ("per_year", "observed", "benchmark", "skew", "kurtosis", "years"),
    [
        # Bailey and Lopez de Prado (2012), figures 8 to 11, annualized ratios.
        (252, 2, 1, 0, 3, 2.73),
        (252, 0.5, 0, 0, 3, 10.83),
        (252, 5, 4.5, 0, 3, 11.36),
        (52, 2, 1, 0, 3, 2.83),
        (52, 1, 0, 0, 3, 2.75),
        (12, 2, 1, 0, 3, 3.24),
        (12, 2, 1, -0.72, 5.78, 4.99),
        (12, 5, 4.5, -0.72, 5.78, 49.09),
    ],
)
def test_min_track_record_length_paper_tables(
    per_year: int, observed: float, benchmark: float, skew: float, kurtosis: float, years: float
) -> None:
    scale = math.sqrt(per_year)
    n = bi.min_track_record_length(observed / scale, skew, kurtosis, benchmark / scale)
    assert n / per_year == pytest.approx(years, abs=0.0051)


@pytest.mark.parametrize(
    ("sharpe", "n", "error"),
    # Lo (2002), table 1.
    [(0.5, 12, 0.306), (1.5, 60, 0.188), (3.0, 60, 0.303), (2.0, 250, 0.110), (3.0, 500, 0.105)],
)
def test_standard_error_lo_table(sharpe: float, n: int, error: float) -> None:
    # Lo divides by n where this library, like the later papers, uses n - 1.
    assert bi.sharpe_standard_error(sharpe, n + 1) == pytest.approx(error, abs=5e-4)


def test_moments_match_scipy() -> None:
    x = np.random.default_rng(0).standard_t(5, 400)
    m = bi.moments(x)
    assert m.sharpe == pytest.approx(x.mean() / x.std(ddof=1))
    assert (m.n, m.skew) == (400, pytest.approx(sps.skew(x)))
    assert m.kurtosis == pytest.approx(sps.kurtosis(x, fisher=False))
    assert float(bi.sharpe_ratio(x)) == pytest.approx(m.sharpe)


@pytest.mark.parametrize("n", [2, 3, 5, 10, 100, 10_000])
def test_exact_expected_maximum(n: int) -> None:
    # Known order statistics: 1/sqrt(pi) for two normals, 3/(2 sqrt(pi)) for three.
    exact = bi.expected_max_sharpe(n, 1.0, exact=True)
    closed = {2: 1 / math.sqrt(math.pi), 3: 1.5 / math.sqrt(math.pi)}
    if n in closed:
        assert exact == pytest.approx(closed[n], abs=1e-9)
    else:
        sizes = (200_000 // n + 200, n)
        best = np.random.default_rng(n).standard_normal(sizes).max(axis=1)
        assert exact == pytest.approx(best.mean(), abs=4 * best.std() / math.sqrt(sizes[0]))
    error = bi.expected_max_sharpe(n, 1.0) / exact - 1
    assert abs(error) < (0.03 if n >= 5 else 0.08)


def test_expected_maximum_for_a_fractional_count() -> None:
    """Never negative, never falling, no jump, including where the methods join."""
    n = np.concatenate([np.linspace(1, 4, 601), np.geomspace(5, 1e6, 60)])
    level = np.array([bi.expected_max_sharpe(k, 1.0) for k in n])
    assert level[0] == 0 and (np.diff(level) > 0).all()
    # The slope is at most 0.9 per trial (its value at N = 1), so steps of
    # 0.005 trials cannot move the level by more than this unless it jumps.
    assert np.diff(level[:601]).max() < 0.0046
    assert bi.expected_max_sharpe(3 - 1e-9, 1.0) == pytest.approx(level[400], abs=1e-8)
    assert bi.expected_max_sharpe(1.01, 1.0) == pytest.approx(0.00897, abs=1e-5)
    assert bi.expected_max_sharpe(2, 1.0) == pytest.approx(1 / math.sqrt(math.pi))


@given(st.floats(1, 50), st.floats(0, 50))
def test_expected_maximum_never_falls(n: float, more: float) -> None:
    low, high = (bi.expected_max_sharpe(k, 1.0) for k in (n, n + more))
    assert 0 <= low <= high + 1e-9


@pytest.mark.parametrize(("variants", "rho"), [(2, 0.99), (10, 0.95)])
@pytest.mark.parametrize("spread", ["null", "trials"])
def test_best_of_correlated_variants_is_not_flattered(
    variants: int, rho: float, spread: str
) -> None:
    """Deflating by an effective count near one must never raise significance."""
    rng = np.random.default_rng(10)
    passed = 0
    for _ in range(1500):
        r = math.sqrt(1 - rho) * rng.standard_normal((252, variants))
        r += math.sqrt(rho) * rng.standard_normal((252, 1))
        sharpes = bi.sharpe_ratio(r.T)
        best = r[:, int(np.argmax(sharpes))]
        trials = sharpes if spread == "trials" else None
        d = bi.deflated_sharpe(best, bi.effective_trials(r), trial_sharpes=trials)
        assert d.probability <= bi.deflated_sharpe(best, 1).probability
        passed += d.probability > 0.95
    assert passed / 1500 < 0.085  # it was 0.21 for two variants before the fix


def test_deflation_choices() -> None:
    x = np.random.default_rng(1).normal(0.1, 1, 250)
    m = bi.moments(x)
    one = bi.deflated_sharpe(x, 1)
    assert one.luck_level == 0
    assert one.probability == bi.probabilistic_sharpe(m.sharpe, m.n, m.skew, m.kurtosis)
    assert bi.deflated_sharpe(x, 10).trial_variance == 1 / 249
    trials = [0.0, 0.1, -0.1]
    assert bi.deflated_sharpe(x, 10, trial_sharpes=trials).trial_variance == pytest.approx(0.01)
    falling = [bi.deflated_sharpe(x, n).probability for n in (1, 10, 100, 1000)]
    assert falling == sorted(falling, reverse=True)


def test_the_trial_variance_given_is_the_one_used() -> None:
    x = np.random.default_rng(1).normal(0.1, 1, 250)
    d = bi.deflated_sharpe(x, 10, trial_variance=0.02)
    assert d.trial_variance == 0.02
    assert d.luck_level == bi.expected_max_sharpe(10, 0.02)
    need = bi.required_sharpe(10, 250, trial_variance=0.02)
    luck = bi.expected_max_sharpe(10, 0.02)
    assert bi.probabilistic_sharpe(need, 250, benchmark=luck) == pytest.approx(0.95)


def test_an_effective_count_below_the_number_of_trials() -> None:
    x = np.random.default_rng(1).normal(0.1, 1, 250)
    trials = [0.05, 0.1, 0.12, 0.08]
    d = bi.deflated_sharpe(x, 1.7, trial_sharpes=trials)
    assert d.luck_level == bi.expected_max_sharpe(1.7, float(np.var(trials, ddof=1)))


def test_effective_trials() -> None:
    rng = np.random.default_rng(2)
    common = rng.standard_normal((4000, 1))
    own = rng.standard_normal((4000, 20))
    assert bi.effective_trials(own) == pytest.approx(20, abs=0.6)
    assert bi.effective_trials(np.repeat(common, 20, axis=1)) == pytest.approx(1)
    assert bi.effective_trials(common + own) == pytest.approx(0.5 + 0.5 * 20, abs=0.6)
    assert bi.effective_trials(common) == 1
    # Opposite trials: a negative average correlation counts as zero.
    assert bi.effective_trials(np.column_stack([common + 0.5 * own[:, :1], -common])) == 2


@given(st.floats(1, 1e6), st.integers(5, 5000), st.floats(0.05, 0.99))
def test_required_sharpe_inverts_the_deflated_sharpe(
    trials: float, n: int, confidence: float
) -> None:
    need = bi.required_sharpe(trials, n, confidence=confidence)
    luck = bi.expected_max_sharpe(trials, 1 / (n - 1))
    assert bi.probabilistic_sharpe(need, n, benchmark=luck) == pytest.approx(confidence, abs=1e-6)


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="constant"):
        bi.moments([0.1] * 3)  # numpy's standard deviation is 1.7e-17, not 0
    with pytest.raises(ValueError, match="NaN"):
        bi.moments([0.1, float("nan"), 0.2])
    with pytest.raises(ValueError, match="at least 3"):
        bi.moments([0.1, 0.2])
    with pytest.raises(ValueError, match="one-dimensional"):
        bi.moments([[0.1, 0.2], [0.3, 0.1]])
    with pytest.raises(ValueError, match="raw kurtosis"):
        bi.sharpe_standard_error(0.1, 100, 0.0, 0.0)  # excess kurtosis passed as raw
    with pytest.raises(ValueError, match="only two values"):
        bi.sharpe_standard_error(1.0, 100, 2.0, 5.0)
    with pytest.raises(ValueError, match="too few"):
        bi.required_sharpe(10, 2)
    with pytest.raises(ValueError, match="not both"):
        bi.deflated_sharpe([0.1, 0.2, 0.0], 2, trial_sharpes=[0.1, 0.2], trial_variance=1)
    assert bi.min_track_record_length(0.1, benchmark=0.1) == math.inf


def test_sharpe_interval() -> None:
    x = np.random.default_rng(3).normal(0.1, 1, 200)
    m = bi.moments(x)
    low, high = bi.sharpe_interval(x, 0.9)
    # Its lower end is where the one-sided test at 5% stops rejecting.
    p = bi.probabilistic_sharpe(m.sharpe, m.n, m.skew, m.kurtosis, benchmark=low)
    assert p == pytest.approx(0.95)
    assert (low + high) / 2 == pytest.approx(m.sharpe)
    with pytest.raises(ValueError, match="confidence"):
        bi.sharpe_interval(x, 95)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_numbers_that_are_not_finite_are_refused(bad: float) -> None:
    calls = [
        lambda: bi.sharpe_standard_error(bad, 100),
        lambda: bi.sharpe_standard_error(0.1, 100, bad),
        lambda: bi.sharpe_standard_error(0.1, 100, 0, bad),
        lambda: bi.probabilistic_sharpe(bad, 100),
        lambda: bi.probabilistic_sharpe(0.1, 100, benchmark=bad),
        lambda: bi.min_track_record_length(bad),
        lambda: bi.min_track_record_length(0.1, bad),
        lambda: bi.min_track_record_length(0.1, benchmark=bad),
        lambda: bi.min_track_record_length(0.1, confidence=bad),
        lambda: bi.expected_max_sharpe(bad, 1),
        lambda: bi.expected_max_sharpe(5, bad),
        lambda: bi.required_sharpe(bad, 100),
        lambda: bi.required_sharpe(5, 100, trial_variance=bad),
        lambda: bi.best_of_many(bad, 5),
        lambda: bi.best_of_many(0.1, bad),
        lambda: bi.sharpe_ratio([0.1, 0.2, bad]),
    ]
    for call in calls:
        with pytest.raises(ValueError):
            call()


def test_sharpe_ratio_input() -> None:
    assert float(bi.sharpe_ratio([1.0, 2.0, 3.0])) == 2
    for flat in ([1.0] * 9, [0.1] * 3, [[0.1, 0.2, 0.3], [0.1, 0.1, 0.1]]):
        with pytest.raises(ValueError, match="constant"):
            bi.sharpe_ratio(flat)
    for short in ([], [0.1]):
        with pytest.raises(ValueError, match="at least 2"):
            bi.sharpe_ratio(short)


def test_more_bad_inputs() -> None:
    with pytest.raises(ValueError, match="n must be"):
        bi.sharpe_standard_error(0.1, 1)
    with pytest.raises(ValueError, match="n must be"):
        bi.required_sharpe(10, 1)
    with pytest.raises(ValueError, match="n_trials"):
        bi.expected_max_sharpe(0.5, 1)
    with pytest.raises(ValueError, match="trial_variance"):
        bi.expected_max_sharpe(5, -1)
    with pytest.raises(ValueError, match="periods by trials"):
        bi.effective_trials([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="NaN"):
        bi.effective_trials([[1.0, 2.0], [np.nan, 1.0], [0.0, 3.0]])
    with pytest.raises(ValueError, match="constant"):
        bi.effective_trials([[1.0, 2.0], [1.0, 1.0], [1.0, 3.0]])
