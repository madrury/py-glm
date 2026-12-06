import numpy as np
import pandas as pd
import pytest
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

N = 300
FIT_TOL = 1e-20
FAMILIES = [Gaussian(), Bernoulli(), Poisson(), QuasiPoisson(), Gamma(), Exponential()]
STATSMODELS_FAMILIES = {
    "Gaussian": sm.families.Gaussian(),
    "Bernoulli": sm.families.Binomial(),
    "Poisson": sm.families.Poisson(),
    "QuasiPoisson": sm.families.Poisson(),
    "Gamma": sm.families.Gamma(sm.families.links.Log()),
    "Exponential": sm.families.Gamma(sm.families.links.Log()),
}


def simulate(family: ExponentialFamily) -> tuple[np.ndarray, np.ndarray]:
    data = make_regression(
        family,
        n_samples=N,
        n_uncorrelated=3,
        coef_range=(-0.5, 0.5),
        dispersion=0.5 if family.has_dispersion else 1.0,
        rng=np.random.default_rng(154),
    )
    return data.X, data.y.astype(np.float64)


@pytest.fixture
def precision_weights() -> np.ndarray:
    return np.random.default_rng(154).uniform(0.5, 3.0, size=N)


@pytest.fixture
def frequency_weights() -> np.ndarray:
    return np.random.default_rng(155).integers(1, 5, size=N).astype(np.float64)


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("family", FAMILIES, ids=repr)
def test_influence_matches_statsmodels(
    family: ExponentialFamily, weighted: bool, precision_weights: np.ndarray
) -> None:
    X, y = simulate(family)
    weights = precision_weights if weighted else None
    model = GLM(family).fit(X, y, precision_weights=weights, tol=FIT_TOL)
    result = sm.GLM(
        y,
        X,
        family=STATSMODELS_FAMILIES[type(family).__name__],
        **({} if weights is None else {"var_weights": weights}),
    ).fit(scale="dev" if family.has_dispersion else 1.0, tol=1e-12)
    # From the expected information, as R's; statsmodels defaults to the
    # observed, which differs for non-canonical links.
    influence = result.get_influence(observed=False)
    np.testing.assert_allclose(
        model.leverage(X, precision_weights=weights),
        influence.hat_matrix_diag,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        model.cooks_distance(X, y, precision_weights=weights),
        influence.cooks_distance[0],
        rtol=1e-6,
    )


@pytest.mark.parametrize("family", [Gaussian(), Poisson(), Gamma()], ids=repr)
def test_leverages_sum_to_p(
    family: ExponentialFamily,
    frequency_weights: np.ndarray,
    precision_weights: np.ndarray,
) -> None:
    X, y = simulate(family)
    model = GLM(family).fit(
        X, y, frequency_weights=frequency_weights, precision_weights=precision_weights
    )
    leverages = model.leverage(
        X, frequency_weights=frequency_weights, precision_weights=precision_weights
    )
    assert np.all((0 <= leverages) & (leverages <= 1))
    # The trace of the hat matrix of the expanded data.
    assert np.sum(frequency_weights * leverages) == pytest.approx(X.shape[1])


@pytest.mark.parametrize("family", [Gaussian(), Poisson(), Gamma()], ids=repr)
def test_frequency_weights_match_expanded_data(
    family: ExponentialFamily, frequency_weights: np.ndarray
) -> None:
    # Each of a row's f observations has the leverage and Cook's distance it
    # has in the expanded data.
    X, y = simulate(family)
    compressed = GLM(family).fit(X, y, frequency_weights=frequency_weights, tol=FIT_TOL)
    repeats = frequency_weights.astype(int)
    X_expanded, y_expanded = np.repeat(X, repeats, axis=0), np.repeat(y, repeats)
    expanded = GLM(family).fit(X_expanded, y_expanded, tol=FIT_TOL)
    np.testing.assert_allclose(
        np.repeat(compressed.leverage(X, frequency_weights=frequency_weights), repeats),
        expanded.leverage(X_expanded),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.repeat(
            compressed.cooks_distance(X, y, frequency_weights=frequency_weights),
            repeats,
        ),
        expanded.cooks_distance(X_expanded, y_expanded),
        rtol=1e-6,
    )


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_gaussian_cooks_distance_is_exact(
    weighted: bool, precision_weights: np.ndarray
) -> None:
    # For (weighted) least squares, the one step approximation is exact: it
    # equals the move in the coefficients from refitting without the row.
    X, y = simulate(Gaussian())
    weights = precision_weights if weighted else np.ones(N)
    model = GLM(Gaussian()).fit(X, y, precision_weights=weights)
    assert model.coef_ is not None and model.information_matrix_ is not None
    distances = model.cooks_distance(X, y, precision_weights=weights)
    for i in [0, int(np.argmax(distances)), N - 1]:
        keep = np.arange(N) != i
        refit = GLM(Gaussian()).fit(X[keep], y[keep], precision_weights=weights[keep])
        assert refit.coef_ is not None
        move = model.coef_ - refit.coef_
        expected = (
            move @ model.information_matrix_ @ move / (X.shape[1] * model.dispersion_)
        )
        assert distances[i] == pytest.approx(expected, rel=1e-8)


def test_cooks_distance_flags_an_influential_point() -> None:
    # A far out predictor value with a badly fit response.
    X, y = simulate(Poisson())
    X[0, 1], y[0] = 6.0, 30.0
    model = GLM(Poisson()).fit(X, y)
    distances = model.cooks_distance(X, y)
    assert np.argmax(distances) == 0
    assert distances[0] > 1
    assert np.argmax(model.leverage(X)) == 0


def test_formula_model_influence() -> None:
    X, y = simulate(Poisson())
    offset = np.full(N, 0.1)
    frame = pd.DataFrame(X[:, 1:], columns=["a", "b", "c"]).assign(y=y)
    formula_model = GLM(Poisson()).fit(frame, formula="y ~ a + b + c", offset=offset)
    array_model = GLM(Poisson()).fit(X, y, offset=offset)
    np.testing.assert_allclose(
        formula_model.leverage(frame, offset=offset),
        array_model.leverage(X, offset=offset),
    )
    np.testing.assert_allclose(
        formula_model.cooks_distance(frame, offset=offset),
        array_model.cooks_distance(X, y, offset=offset),
    )


def test_influence_needs_the_training_data() -> None:
    X, y = simulate(Poisson())
    offset = np.full(N, 0.1)
    model = GLM(Poisson()).fit(X, y, offset=offset)
    message = "only available for the data the model was fit to"
    with pytest.raises(ValueError, match=message):
        model.leverage(X[:100], offset=offset[:100])
    with pytest.raises(ValueError, match=message):
        model.cooks_distance(X, y, offset=offset + 1.0)
    with pytest.raises(ValueError, match="fit with offset"):
        model.cooks_distance(X, y)


def test_influence_not_available_for_regularized_models() -> None:
    X, y = simulate(Poisson())
    model = GLM(Poisson(), alpha=1.0).fit(X, y)
    with pytest.raises(ValueError, match="not available for regularized"):
        model.leverage(X)
    with pytest.raises(ValueError, match="not available for regularized"):
        model.cooks_distance(X, y)


def test_unfit_model_raises() -> None:
    X, y = simulate(Poisson())
    with pytest.raises(ValueError, match="not fit"):
        GLM(Poisson()).leverage(X)
    with pytest.raises(ValueError, match="not fit"):
        GLM(Poisson()).cooks_distance(X, y)
