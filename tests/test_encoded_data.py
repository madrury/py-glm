"""Per-row vectors (the response, offsets and weights) follow X's kind: numpy
arrays with an array X; with a DataFrame X, arrays by position, or Series by
index, which must equal X's."""

import numpy as np
import pandas as pd
import pytest

from glm.encoding import EncodedData, as_row_vector
from glm.families import Gamma, Poisson
from glm.glm import GLM
from glm.ridge import RidgePathCV
from glm.simulation import Simulation, coefficient_table

FORMULA = "y ~ x1 + x2"


@pytest.fixture
def df() -> pd.DataFrame:
    """Data whose index is a permutation, as after sorting a frame, so that
    label and position disagree."""
    rng = np.random.default_rng(0)
    n = 200
    frame = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "exposure": rng.uniform(0.5, 2.0, size=n),
            "w": rng.integers(1, 4, size=n).astype(float),
        }
    )
    frame["y"] = rng.poisson(frame["exposure"] * np.exp(0.3 + 0.5 * frame["x1"]))
    sorted_frame = frame.sort_values("x2")
    assert not sorted_frame.index.equals(pd.RangeIndex(n))
    return sorted_frame


def _fit(df: pd.DataFrame, as_series: bool) -> GLM:
    def vector(name: str) -> pd.Series | np.ndarray:
        column = df[name] if name != "exposure" else np.log(df["exposure"])
        return column if as_series else column.to_numpy()

    return GLM(Poisson()).fit(
        df,
        formula=FORMULA,
        offset=vector("exposure"),
        frequency_weights=vector("w"),
        precision_weights=vector("w"),
    )


# Series with X's index are matched by label, and give the same results as
# arrays matched by position.
def test_series_inputs_match_array_inputs(df: pd.DataFrame) -> None:
    by_series = _fit(df, as_series=True)
    by_array = _fit(df, as_series=False)
    np.testing.assert_array_equal(by_series.coef_, by_array.coef_)
    offset = np.log(df["exposure"])
    predictions = by_series.predict(df, offset=offset)
    assert isinstance(predictions, np.ndarray)
    np.testing.assert_array_equal(
        predictions, by_array.predict(df, offset=offset.to_numpy())
    )
    assert by_series.score(
        df, df["y"], offset=offset, precision_weights=df["w"]
    ) == by_array.score(
        df,
        df["y"].to_numpy(),
        offset=offset.to_numpy(),
        precision_weights=df["w"].to_numpy(),
    )


def test_series_with_another_index_raises(df: pd.DataFrame) -> None:
    model = _fit(df, as_series=False)
    reindexed = pd.Series(df["w"].to_numpy())
    with pytest.raises(ValueError, match="index doesn't match X's"):
        GLM(Poisson()).fit(df, formula=FORMULA, frequency_weights=reindexed)
    with pytest.raises(ValueError, match="offset.*index doesn't match X's"):
        model.predict(df, offset=reindexed)
    # Before, pandas aligned these by label, and the NaNs summed to a deviance
    # of zero.
    with pytest.raises(ValueError, match="index doesn't match X's"):
        model.score(df, df["y"], precision_weights=reindexed)


def test_series_with_array_X_raises(df: pd.DataFrame) -> None:
    X = np.column_stack([np.ones(len(df)), df["x1"], df["x2"]])
    y = df["y"].to_numpy()
    with pytest.raises(TypeError, match="offset must be a numpy array when X is"):
        GLM(Poisson()).fit(X, y, offset=np.log(df["exposure"]))
    with pytest.raises(TypeError, match="y must be a numpy array"):
        GLM(Poisson()).fit(X, df["y"])
    model = GLM(Poisson()).fit(X, y)
    with pytest.raises(TypeError, match="offset must be a numpy array when X is"):
        model.predict(X, offset=np.log(df["exposure"]))
    with pytest.raises(TypeError, match="y must be a numpy array when X is"):
        model.score(X, df["y"])


def test_list_raises(df: pd.DataFrame) -> None:
    weights = list(df["w"])
    with pytest.raises(TypeError, match="numpy array or a pandas Series"):
        GLM(Poisson()).fit(df, formula=FORMULA, frequency_weights=weights)  # type: ignore[arg-type]


def test_two_dimensional_vector_raises(df: pd.DataFrame) -> None:
    model = _fit(df, as_series=False)
    # Before, this broadcast to predictions of shape (n, n).
    column = np.log(df[["exposure"]].to_numpy())
    with pytest.raises(ValueError, match="one dimensional"):
        model.predict(df, offset=column)
    with pytest.raises(ValueError, match="one dimensional"):
        GLM(Poisson()).fit(df, formula=FORMULA, offset=column)


def test_non_numeric_vector_raises(df: pd.DataFrame) -> None:
    labels = np.array(["a"] * len(df))
    with pytest.raises(TypeError, match="must be numeric"):
        GLM(Poisson()).fit(df, formula=FORMULA, offset=labels)


# Resampling subsets the vectors by position, so a permuted index gives the
# same replicates for Series as for arrays.
def test_bootstrap_with_permuted_index(df: pd.DataFrame) -> None:
    model = GLM(Gamma()).fit(
        df.assign(y=df["y"] + 1.0),
        formula=FORMULA,
        offset=np.log(df["exposure"]),
        precision_weights=df["w"],
    )
    sim = Simulation(model)
    data = df.assign(y=df["y"] + 1.0)
    np.random.seed(1)
    by_series = sim.non_parametric_bootstrap(
        data, n_sim=5, offset=np.log(df["exposure"]), precision_weights=df["w"]
    )
    np.random.seed(1)
    by_array = sim.non_parametric_bootstrap(
        data,
        n_sim=5,
        offset=np.log(df["exposure"]).to_numpy(),
        precision_weights=df["w"].to_numpy(),
    )
    np.testing.assert_array_equal(
        coefficient_table(by_series).to_numpy(), coefficient_table(by_array).to_numpy()
    )


def test_cross_validation_with_permuted_index(df: pd.DataFrame) -> None:
    def cv_deviance(as_series: bool) -> np.ndarray:
        offset = np.log(df["exposure"])
        return (
            RidgePathCV(Poisson(), n_folds=3)
            .fit(
                df,
                formula=FORMULA,
                offset=offset if as_series else offset.to_numpy(),
                precision_weights=df["w"] if as_series else df["w"].to_numpy(),
                n_alphas=5,
                rng=np.random.default_rng(2),
            )
            .cv_deviance_
        )

    np.testing.assert_array_equal(cv_deviance(True), cv_deviance(False))


def test_take_subsets_by_position() -> None:
    X = np.arange(10.0).reshape(5, 2)
    data = EncodedData.from_inputs(X, X, np.arange(5.0), offset=np.arange(5.0) * 10)
    rows = np.array([4, 0])
    subset = data.take(rows)
    np.testing.assert_array_equal(subset.design, X[rows])
    np.testing.assert_array_equal(subset.offset_or_zeros(), [40.0, 0.0])
    assert subset.frequency_weights is None


def test_as_row_vector_converts_to_floats() -> None:
    X = pd.DataFrame({"x": [1.0, 2.0]}, index=[7, 3])
    vector = as_row_vector("w", pd.Series([1, 2], index=[7, 3]), X)
    assert vector.dtype == np.float64
    np.testing.assert_array_equal(vector, [1.0, 2.0])
