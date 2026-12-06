import numpy as np
import pandas as pd
import pytest
import scipy.stats as sts
import statsmodels.api as sm

from glm.datasets import make_regression
from glm.families import (
    Bernoulli,
    Exponential,
    ExponentialFamily,
    Gamma,
    Gaussian,
    Poisson,
    QuasiPoisson,
)
from glm.glm import GLM

N = 500
FIT_TOL = 1e-20
FAMILIES = [Gaussian(), Bernoulli(), Poisson(), QuasiPoisson(), Gamma(), Exponential()]
# Residuals don't depend on the dispersion, so statsmodels' Poisson stands in
# for the QuasiPoisson, and its Gamma for the Exponential.
STATSMODELS_FAMILIES = {
    "Gaussian": sm.families.Gaussian(),
    "Bernoulli": sm.families.Binomial(),
    "Poisson": sm.families.Poisson(),
    "QuasiPoisson": sm.families.Poisson(),
    "Gamma": sm.families.Gamma(sm.families.links.Log()),
    "Exponential": sm.families.Gamma(sm.families.links.Log()),
}
STATSMODELS_RESIDUALS = {
    "response": "resid_response",
    "pearson": "resid_pearson",
    "deviance": "resid_deviance",
    "working": "resid_working",
}


def simulate(
    family: ExponentialFamily, n_samples: int = N
) -> tuple[np.ndarray, np.ndarray]:
    data = make_regression(
        family,
        n_samples=n_samples,
        n_uncorrelated=3,
        coef_range=(-0.5, 0.5),
        dispersion=0.5 if family.has_dispersion else 1.0,
        rng=np.random.default_rng(154),
    )
    return data.X, data.y.astype(np.float64)


def statsmodels_fit(
    family: ExponentialFamily,
    X: np.ndarray,
    y: np.ndarray,
    precision_weights: np.ndarray | None = None,
):  # type: ignore[no-untyped-def]
    kwargs = {} if precision_weights is None else {"var_weights": precision_weights}
    return sm.GLM(
        y, X, family=STATSMODELS_FAMILIES[type(family).__name__], **kwargs
    ).fit(scale="dev" if family.has_dispersion else 1.0, tol=1e-12)


@pytest.fixture
def precision_weights() -> np.ndarray:
    return np.random.default_rng(154).uniform(0.5, 3.0, size=N)


@pytest.fixture
def frequency_weights() -> np.ndarray:
    return np.random.default_rng(155).integers(1, 5, size=N).astype(np.float64)


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("kind", list(STATSMODELS_RESIDUALS))
@pytest.mark.parametrize("family", FAMILIES, ids=repr)
def test_residuals_match_statsmodels(
    family: ExponentialFamily,
    kind: str,
    weighted: bool,
    precision_weights: np.ndarray,
) -> None:
    X, y = simulate(family)
    weights = precision_weights if weighted else None
    model = GLM(family).fit(X, y, precision_weights=weights, tol=FIT_TOL)
    result = statsmodels_fit(family, X, y, weights)
    np.testing.assert_allclose(
        model.residuals(X, y, kind=kind, precision_weights=weights),  # type: ignore[arg-type]
        getattr(result, STATSMODELS_RESIDUALS[kind]),
        rtol=1e-6,
        atol=1e-9,
    )


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("family", FAMILIES, ids=repr)
def test_standardized_residuals_match_statsmodels(
    family: ExponentialFamily, weighted: bool, precision_weights: np.ndarray
) -> None:
    X, y = simulate(family)
    weights = precision_weights if weighted else None
    model = GLM(family).fit(X, y, precision_weights=weights, tol=FIT_TOL)
    result = statsmodels_fit(family, X, y, weights)
    # Leverages from the expected information, i.e. the working weights, as R's
    # rstandard. statsmodels defaults to the observed information, which
    # differs for non-canonical links, such as the Gamma's log link.
    influence = result.get_influence(observed=False)
    np.testing.assert_allclose(
        model.residuals(
            X, y, kind="pearson", standardized=True, precision_weights=weights
        ),
        influence.resid_studentized,
        rtol=1e-6,
    )
    # statsmodels has no standardized deviance residuals, but they're built
    # from the same leverages as its standardized Pearson residuals.
    np.testing.assert_allclose(
        model.residuals(X, y, standardized=True, precision_weights=weights),
        result.resid_deviance / np.sqrt(result.scale * (1 - influence.hat_matrix_diag)),
        rtol=1e-6,
    )


@pytest.mark.parametrize("family", FAMILIES, ids=repr)
def test_squared_deviance_residuals_sum_to_deviance(
    family: ExponentialFamily,
    frequency_weights: np.ndarray,
    precision_weights: np.ndarray,
) -> None:
    X, y = simulate(family)
    model = GLM(family).fit(
        X,
        y,
        frequency_weights=frequency_weights,
        precision_weights=precision_weights,
    )
    residuals = model.residuals(
        X,
        y,
        frequency_weights=frequency_weights,
        precision_weights=precision_weights,
    )
    # A row's residual is that of each observation it stands for.
    assert np.sum(frequency_weights * residuals**2) == pytest.approx(model.deviance_)


@pytest.mark.parametrize(
    "kind, standardized",
    [
        ("response", False),
        ("pearson", False),
        ("deviance", False),
        ("working", False),
        ("pearson", True),
        ("deviance", True),
    ],
)
@pytest.mark.parametrize("family", [Gaussian(), Poisson(), Gamma()], ids=repr)
def test_frequency_weights_match_expanded_data(
    family: ExponentialFamily,
    kind: str,
    standardized: bool,
    frequency_weights: np.ndarray,
) -> None:
    # Each row stands for f identical observations, so its residual is the
    # residual of each of its copies in the expanded data. This holds for the
    # standardized residuals too: each copy has the leverage of a single
    # observation, not the row's combined leverage.
    X, y = simulate(family)
    compressed = GLM(family).fit(X, y, frequency_weights=frequency_weights, tol=FIT_TOL)
    repeats = frequency_weights.astype(int)
    X_expanded, y_expanded = np.repeat(X, repeats, axis=0), np.repeat(y, repeats)
    expanded = GLM(family).fit(X_expanded, y_expanded, tol=FIT_TOL)
    np.testing.assert_allclose(
        np.repeat(
            compressed.residuals(
                X,
                y,
                kind=kind,  # type: ignore[arg-type]
                standardized=standardized,
                frequency_weights=frequency_weights,
            ),
            repeats,
        ),
        expanded.residuals(
            X_expanded, y_expanded, kind=kind, standardized=standardized  # type: ignore[arg-type]
        ),
        rtol=1e-6,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "family", [Gaussian(), Bernoulli(), Poisson(), Gamma(), Exponential()], ids=repr
)
def test_quantile_residuals_are_standard_normal(family: ExponentialFamily) -> None:
    X, y = simulate(family, n_samples=5000)
    model = GLM(family).fit(X, y)
    residuals = model.residuals(X, y, kind="quantile", rng=np.random.default_rng(154))
    assert sts.kstest(residuals, "norm").pvalue > 0.01


@pytest.mark.parametrize("family", [Bernoulli(), Poisson(), Gamma()], ids=repr)
def test_precision_weighted_quantile_residuals_are_standard_normal(
    family: ExponentialFamily,
) -> None:
    # Proportions of successes in their numbers of trials, averages of counts,
    # and averages of Gamma draws.
    rng = np.random.default_rng(154)
    n = 5000
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    μ = family.inv_link(X @ np.array([0.3, -0.5]))
    weights = rng.integers(1, 20, size=n).astype(np.float64)
    y = family.sample(μ, 0.5, weights, rng=rng)
    model = GLM(family).fit(X, y, precision_weights=weights)
    residuals = model.residuals(
        X, y, kind="quantile", precision_weights=weights, rng=rng
    )
    assert sts.kstest(residuals, "norm").pvalue > 0.01


def test_gaussian_quantile_residuals_are_scaled_pearson_residuals(
    precision_weights: np.ndarray,
) -> None:
    X, y = simulate(Gaussian())
    model = GLM(Gaussian()).fit(X, y, precision_weights=precision_weights)
    np.testing.assert_allclose(
        model.residuals(X, y, kind="quantile", precision_weights=precision_weights),
        model.residuals(X, y, kind="pearson", precision_weights=precision_weights)
        / np.sqrt(model.dispersion_),
    )


def test_quantile_residuals_follow_the_rng() -> None:
    X, y = simulate(Poisson())
    model = GLM(Poisson()).fit(X, y)

    def draw(seed: int) -> np.ndarray:
        return model.residuals(X, y, kind="quantile", rng=np.random.default_rng(seed))

    np.testing.assert_array_equal(draw(1), draw(1))
    assert not np.allclose(draw(1), draw(2))


def test_quantile_residuals_lie_within_each_count_probability_mass() -> None:
    # For a count k, u lies between F(k - 1) and F(k), so the residual between
    # their normal quantiles.
    X, y = simulate(Poisson())
    model = GLM(Poisson()).fit(X, y)
    μ = model.predict(X)
    residuals = model.residuals(X, y, kind="quantile")
    lower = sts.norm.ppf(sts.poisson.cdf(y - 1, μ))
    upper = sts.norm.ppf(sts.poisson.cdf(y, μ))
    assert np.all((lower <= residuals) & (residuals <= upper))


@pytest.mark.parametrize(
    "family, y, mu",
    [(Gamma(), 200.0, 1.0), (Poisson(), 60.0, 1.0), (Bernoulli(), 1.0, 1e-20)],
    ids=["gamma", "poisson", "bernoulli"],
)
def test_quantile_residuals_are_finite_in_far_tails(
    family: ExponentialFamily, y: float, mu: float
) -> None:
    # F(y) rounds to 1 here, but 1 - F(y) doesn't round to 0.
    residuals = family.quantile_residuals(
        np.array([y]), np.array([mu]), dispersion=0.5, rng=np.random.default_rng(1)
    )
    assert np.all(np.isfinite(residuals))
    assert np.abs(residuals[0]) > 8


def test_zero_count_residuals_are_finite() -> None:
    X, y = simulate(Poisson())
    assert np.any(y == 0)
    model = GLM(Poisson()).fit(X, y)
    μ = model.predict(X)
    zeros = y == 0
    deviance = model.residuals(X, y)
    np.testing.assert_allclose(deviance[zeros], -np.sqrt(2 * μ[zeros]))
    for kind in ["pearson", "working", "quantile"]:
        assert np.all(np.isfinite(model.residuals(X, y, kind=kind)))  # type: ignore[arg-type]
    # With a log link, every zero count's working residual is -1.
    np.testing.assert_allclose(model.residuals(X, y, kind="working")[zeros], -1.0)


def test_binary_deviance_residuals() -> None:
    X, y = simulate(Bernoulli())
    model = GLM(Bernoulli()).fit(X, y)
    μ = model.predict(X)
    expected = np.where(y == 1, np.sqrt(-2 * np.log(μ)), -np.sqrt(-2 * np.log(1 - μ)))
    np.testing.assert_allclose(model.residuals(X, y), expected)


def test_zero_precision_weight_rows() -> None:
    X, y = simulate(Poisson())
    weights = np.ones(N)
    weights[:10] = 0.0
    model = GLM(Poisson()).fit(X, y, precision_weights=weights)
    pearson = model.residuals(X, y, kind="pearson", precision_weights=weights)
    np.testing.assert_array_equal(pearson[:10], 0.0)
    quantile = model.residuals(X, y, kind="quantile", precision_weights=weights)
    assert np.all(np.isnan(quantile[:10]))
    assert np.all(np.isfinite(quantile[10:]))


def test_formula_model_residuals() -> None:
    X, y = simulate(Poisson())
    offset = np.full(N, 0.1)
    frame = pd.DataFrame(X[:, 1:], columns=["a", "b", "c"]).assign(y=y)
    formula_model = GLM(Poisson()).fit(frame, formula="y ~ a + b + c", offset=offset)
    array_model = GLM(Poisson()).fit(X, y, offset=offset)
    np.testing.assert_allclose(
        formula_model.residuals(frame, offset=offset, standardized=True),
        array_model.residuals(X, y, offset=offset, standardized=True),
    )
    # A Series offset is matched to the frame's rows by label.
    np.testing.assert_allclose(
        formula_model.residuals(frame, offset=pd.Series(offset, index=frame.index)),
        array_model.residuals(X, y, offset=offset),
    )
    with pytest.raises(ValueError, match="y must not be supplied"):
        formula_model.residuals(frame, y, offset=offset)


def test_regularized_model_residuals() -> None:
    X, y = simulate(Poisson())
    model = GLM(Poisson(), alpha=1.0).fit(X, y)
    np.testing.assert_allclose(
        model.residuals(X, y, kind="response"), y - model.predict(X)
    )
    with pytest.raises(ValueError, match="not available for regularized"):
        model.residuals(X, y, standardized=True)


def test_residuals_need_the_offset_the_model_was_fit_with() -> None:
    X, y = simulate(Poisson())
    offset = np.full(N, 0.5)
    with_offset = GLM(Poisson()).fit(X, y, offset=offset)
    with pytest.raises(ValueError, match="fit with offset"):
        with_offset.residuals(X, y)
    without_offset = GLM(Poisson()).fit(X, y)
    with pytest.raises(ValueError, match="fit without offset"):
        without_offset.residuals(X, y, offset=offset)


@pytest.mark.parametrize("kind", ["frequency_weights", "precision_weights"])
def test_residuals_need_the_weights_the_model_was_fit_with(kind: str) -> None:
    X, y = simulate(Poisson())
    weights = np.full(N, 2.0)
    weighted = GLM(Poisson()).fit(X, y, **{kind: weights})
    with pytest.raises(ValueError, match=f"fit with {kind}"):
        weighted.residuals(X, y)
    unweighted = GLM(Poisson()).fit(X, y)
    with pytest.raises(ValueError, match=f"fit without {kind}"):
        unweighted.residuals(X, y, **{kind: weights})
    with pytest.raises(ValueError, match=f"{kind} has shape"):
        weighted.residuals(X, y, **{kind: np.ones(N - 1)})


def test_standardized_residuals_need_the_training_data() -> None:
    X, y = simulate(Poisson())
    weights = np.full(N, 2.0)
    model = GLM(Poisson()).fit(X, y, precision_weights=weights)
    message = "only available for the data the model was fit to"
    with pytest.raises(ValueError, match=message):
        model.residuals(
            X[:100], y[:100], standardized=True, precision_weights=weights[:100]
        )
    with pytest.raises(ValueError, match=message):
        model.residuals(X, y, standardized=True, precision_weights=2 * weights)
    # Unstandardized residuals are fine on new data.
    assert model.residuals(X[:100], y[:100], precision_weights=weights[:100]).shape == (
        100,
    )


@pytest.mark.parametrize("kind", ["response", "working", "quantile"])
def test_only_pearson_and_deviance_residuals_standardize(kind: str) -> None:
    X, y = simulate(Poisson())
    model = GLM(Poisson()).fit(X, y)
    with pytest.raises(ValueError, match="Only Pearson and deviance"):
        model.residuals(X, y, kind=kind, standardized=True)  # type: ignore[arg-type]


def test_invalid_kind_raises() -> None:
    X, y = simulate(Poisson())
    model = GLM(Poisson()).fit(X, y)
    with pytest.raises(ValueError, match="kind must be one of"):
        model.residuals(X, y, kind="studentized")  # type: ignore[arg-type]


def test_unfit_model_raises() -> None:
    X, y = simulate(Poisson())
    with pytest.raises(ValueError, match="not fit"):
        GLM(Poisson()).residuals(X, y)


def test_quasi_poisson_has_no_quantile_residuals() -> None:
    X, y = simulate(QuasiPoisson())
    model = GLM(QuasiPoisson()).fit(X, y)
    with pytest.raises(NotImplementedError, match="doesn't define a distribution"):
        model.residuals(X, y, kind="quantile")


def test_quantile_residuals_of_proportions_need_trials() -> None:
    rng = np.random.default_rng(154)
    X = np.column_stack([np.ones(N), rng.normal(size=N)])
    trials = rng.integers(1, 20, size=N).astype(np.float64)
    y = Bernoulli().sample(Bernoulli().inv_link(X[:, 1]), 1.0, trials, rng=rng)
    model = GLM(Bernoulli()).fit(X, y)
    with pytest.raises(ValueError, match="number of trials as its precision weight"):
        model.residuals(X, y, kind="quantile")


def test_discrete_quantile_residuals_need_whole_number_weights() -> None:
    X, y = simulate(Poisson())
    weights = np.full(N, 1.5)
    model = GLM(Poisson()).fit(X, y, precision_weights=weights)
    with pytest.raises(ValueError, match="whole numbers for quantile residuals of"):
        model.residuals(X, y, kind="quantile", precision_weights=weights)
