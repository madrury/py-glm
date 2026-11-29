"""This module contains top level functions for encoding data frames into design
matrices and responses using formulas.

Encoding happens in two steps.

1) Learning a formula on training data creates its specs (specifications):
opeartions to preform on tabular data to make a model design matrix. For
example: the categorical levels, and the state of stateful transforms such as
center(x) or spline knots.

2) Applying the specs to tabular data, training or otherwise, executes the
operations and so encodes it exactly in the same manner as the training data.

We deliberately keep these two steps seperated throughout the library, with the
exception that it is safe to learn and endode *training* data as one operation.
It is important that specs are only ever learned from *training* data, and
applied, never learned from, test data. Keeping the two concerns seperate
ensures we meet this standard.

The per-row vectors that accompany the data (the response, offsets and weights)
are converted and checked here too, once, into an encapsulating EncodedData
object. Everything downstream of encoding works with EncodedData, and can trust
that its respnose, offset, and weight arrays are aligned with the design
matrix's rows.
"""

import warnings
from dataclasses import dataclass
from typing import Any, Self

import formulaic
from formulaic.errors import DataMismatchWarning
import numpy as np
import numpy.typing as npt
import pandas as pd

from glm.types import (
    DesignFrame,
    DesignMatrix,
    DesignSpec,
    DevianceWeights,
    FrequencyWeights,
    ModelFormula,
    Offset,
    PrecisionWeights,
    ResponseVector,
    RowIndices,
    RowSeries,
    RowVectorName,
)
from glm.utils import check_finite


def as_row_vector(
    name: RowVectorName,
    value: npt.NDArray[Any] | RowSeries,
    X: DesignMatrix | DesignFrame,
) -> npt.NDArray[np.float64]:
    """Convert a per-row vector given alongside a design matrix or design frame
    X, such as an offset or weights, to a one dimensional float array, aligned
    with X's rows by position.

    Per-row vectors follow X's type. With a numpy array X, they must be numpy
    arrays. With a DataFrame X, a numpy array is matched to X's rows by
    position, and a Series by label, so its index must equal X's. A Series is
    never reordered to match: a mismatched index raises.

    Parameters
    ----------
    name: "y", "offset", "frequency_weights" or "precision_weights"
        The argument's name, for error messages.

    value: array or pd.Series, shape (n_samples, )
        The per-row vector.

    X: array or pd.DataFrame
        The data the vector accompanies.

    Returns
    -------
    vector: array, shape (n_samples, )
        The vector, as floats.
    """
    if isinstance(value, pd.Series):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                f"{name} must be a numpy array when X is a numpy array, got a "
                f"pandas Series. Pass {name}.to_numpy() to match its values to "
                f"X's rows by position."
            )
        if not value.index.equals(X.index):
            raise ValueError(
                f"{name} is a pandas Series whose index doesn't match X's, so "
                f"its values can't be matched to X's rows. Pass a Series with "
                f"X's index, or {name}.to_numpy() to match by position."
            )
        array = value.to_numpy()
    elif isinstance(value, np.ndarray):
        array = value
    else:
        allowed = (
            "a numpy array or a pandas Series"
            if isinstance(X, pd.DataFrame)
            else "a numpy array"
        )
        raise TypeError(f"{name} must be {allowed}, got a {type(value)}.")
    if array.ndim != 1:
        raise ValueError(
            f"{name} must be one dimensional, with one value per row, got "
            f"shape {array.shape}."
        )
    try:
        return array.astype(np.float64)
    except (TypeError, ValueError) as e:
        raise TypeError(f"{name} must be numeric, got dtype {array.dtype}.") from e


@dataclass(frozen=True, eq=False)
class EncodedData:
    """A dataset encoded for a model: its design matrix, and the per-row
    vectors that go with it, all aligned with the design matrix's rows by
    position.

    Construct one with from_inputs, which converts the vectors given with the
    raw data, and checks them for compatability and alignment. Code downstream
    can then rely on the arrays being finite, of matching lengths, and the
    weights non-negative.

    Attributes
    ----------
    design: array, shape (n_samples, n_coefficients)
        The design matrix.

    response: array, shape (n_samples, ), or None
        The response, or None when it isn't needed, as for predictions.

    offset: array, shape (n_samples, ), or None
        The offset, or None if none was given.

    frequency_weights: array, shape (n_samples, ), or None
        The frequency weights, or None if none were given.

    precision_weights: array, shape (n_samples, ), or None
        The precision weights, or None if none were given.
    """

    design: DesignMatrix
    response: ResponseVector | None
    offset: Offset | None
    frequency_weights: FrequencyWeights | None
    precision_weights: PrecisionWeights | None

    def __post_init__(self) -> None:
        n = self.design.shape[0]
        check_finite("X", self.design)
        for name, vector in [
            ("y", self.response),
            ("offset", self.offset),
            ("frequency_weights", self.frequency_weights),
            ("precision_weights", self.precision_weights),
        ]:
            if vector is None:
                continue
            if vector.shape != (n,):
                raise ValueError(
                    f"{name} has shape {vector.shape}, but X has {n} rows: "
                    f"there must be one value per row."
                )
            check_finite(name, vector)
        for name, weights in [
            ("frequency_weights", self.frequency_weights),
            ("precision_weights", self.precision_weights),
        ]:
            if weights is not None and np.any(weights < 0):
                raise ValueError(f"{name} must be non-negative.")

    @classmethod
    def from_inputs(
        cls,
        X: DesignMatrix | DesignFrame,
        design: DesignMatrix,
        response: ResponseVector | RowSeries | None = None,
        *,
        offset: Offset | RowSeries | None = None,
        frequency_weights: FrequencyWeights | RowSeries | None = None,
        precision_weights: PrecisionWeights | RowSeries | None = None,
    ) -> Self:
        """Encode the per-row vectors given with the raw data X.

        Parameters
        ----------
        X: array or pd.DataFrame
            The raw data, as given by the user. The vectors' kinds are checked
            against it (see as_row_vector).

        design: array, shape (n_samples, n_coefficients)
            X's design matrix: X itself, or X encoded by a formula.

        response, offset, frequency_weights, precision_weights:
            The per-row vectors, as given by the user, or None.

        Returns
        -------
        data: EncodedData
            The design and vectors, converted and checked.
        """

        def convert(
            name: RowVectorName, value: npt.NDArray[Any] | RowSeries | None
        ) -> npt.NDArray[np.float64] | None:
            return None if value is None else as_row_vector(name, value, X)

        return cls(
            design=design,
            response=convert("y", response),
            offset=convert("offset", offset),
            frequency_weights=convert("frequency_weights", frequency_weights),
            precision_weights=convert("precision_weights", precision_weights),
        )

    @property
    def n_rows(self) -> int:
        return int(self.design.shape[0])

    def take(self, rows: RowIndices) -> Self:
        """Subset the rows, by position."""

        def subset(vector: npt.NDArray[Any] | None) -> npt.NDArray[Any] | None:
            return None if vector is None else vector[rows]

        return type(self)(
            design=self.design[rows],
            response=subset(self.response),
            offset=subset(self.offset),
            frequency_weights=subset(self.frequency_weights),
            precision_weights=subset(self.precision_weights),
        )

    def offset_or_zeros(self) -> Offset:
        if self.offset is None:
            return np.zeros(self.n_rows)
        return self.offset

    def frequency_weights_or_ones(self) -> FrequencyWeights:
        if self.frequency_weights is None:
            return np.ones(self.n_rows)
        return self.frequency_weights

    def precision_weights_or_ones(self) -> PrecisionWeights:
        if self.precision_weights is None:
            return np.ones(self.n_rows)
        return self.precision_weights

    def deviance_weights(self) -> DevianceWeights:
        """Each row's weight on its contribution to the deviance: its
        frequency weight times its precision weight."""
        weights: DevianceWeights = (
            self.frequency_weights_or_ones() * self.precision_weights_or_ones()
        )
        return weights

    def required_response(self) -> ResponseVector:
        """The response, raising if this data was encoded without one."""
        if self.response is None:
            raise ValueError("A response y is required.")
        return self.response


def learn_formula(
    formula: ModelFormula, X: DesignFrame, *, penalized: bool
) -> formulaic.ModelMatrices:
    """Learn a formula's specs from training data, and encode that data.

    Parameters
    ----------
    formula: str
        A formula with a response, e.g. 'y ~ x'.

    X: pd.DataFrame
        The training data. Every row is used to learn the specs, whatever its
        weight, so leave out any rows the specs must not learn from.

    penalized: bool
        Will the model fit to the encoding be penalized? Penalized models encode
        every level of a categorical variable, rather than dropping a reference
        level, so that the penalty treats all levels alike. This does not cause
        any rank deficiency, the penalty keeps the fit well defined.

    Returns
    -------
    matrices: formulaic.ModelMatrices
        The encoded design matrix (rhs) and response (lhs), each carrying the
        learned model_spec.
    """
    # Raise on missing values rather than dropping rows, which would silently
    # misalign the data with any offset or sample weights.
    matrices = formulaic.model_matrix(
        formula,
        X,
        output="numpy",
        na_action="raise",
        ensure_full_rank=not penalized,
    )
    if not isinstance(matrices, formulaic.ModelMatrices):
        raise ValueError(f"Formula {formula!r} must specify a response, e.g. 'y ~ x'.")
    return matrices


def encode_design(spec: DesignSpec, X: DesignFrame) -> DesignMatrix:
    """Encode a data frame into a design matrix with learned specs.

    Parameters
    ----------
    spec: formulaic.ModelSpec
        The learned specs of a formula's right hand side.

    X: pd.DataFrame
        The data to encode. Nothing is learned from it.

    Returns
    -------
    design_matrix: array, shape (n_samples, n_coefficients)
        The design matrix.
    """
    # When a model is unpenalized, we check for a new level, one not seen during
    # learning the spec.
    #
    # Formulaic encodes a level it didn't see in training as all zero
    # indicators. With reference coding (formulaic's ensure_full_rank), that's
    # exactly the reference level's encoding, so an unseen level would be
    # silently predicted as the reference level. We check explicitly before
    # encoding, and raise an informative error.
    #
    # We run this check before calling get_model_matrix from formulaic, so as to
    # supply a more detailed contextual error message to the caller.
    if spec.ensure_full_rank:
        unseen = unseen_categories(spec, X)
        if unseen:
            described = "; ".join(
                f"{factor}: {levels}" for factor, levels in unseen.items()
            )
            raise ValueError(
                f"X contains categorical levels the model wasn't fit with "
                f"({described}). An unpenalized model encodes each level "
                f"relative to a reference level, so it can't predict for "
                f"levels it hasn't seen: refit with them, or merge them into "
                f"levels the model has seen."
            )
    with warnings.catch_warnings():
        # With every level encoded, as for penalized models, all zero
        # indicators for an unseen level are intended (see GLM.predict), so
        # formulaic's warning that they will skew the results is not needed.
        warnings.simplefilter("ignore", DataMismatchWarning)
        # Raise on missing values rather than dropping rows, which would
        # silently misalign the design matrix with the rows of X.
        design_matrix: DesignMatrix = np.asarray(
            spec.get_model_matrix(X, output="numpy", na_action="raise")
        )
    return design_matrix


def encode_response(spec: DesignSpec, X: DesignFrame) -> ResponseVector:
    """Take the response from a data frame with learned specs.

    Parameters
    ----------
    spec: formulaic.ModelSpec
        The learned specs of a formula's left hand side.

    X: pd.DataFrame
        The data holding the response.

    Returns
    -------
    response: array, shape (n_samples, )
        The response vector.
    """
    response: ResponseVector = np.asarray(
        spec.get_model_matrix(X, output="numpy", na_action="raise")
    ).squeeze(axis=1)
    return response


def unseen_categories(spec: DesignSpec, X: DesignFrame) -> dict[str, list[Any]]:
    """The levels of each categorical variable in X that the model's learned
    spec has not yet seen, keyed by the variable's expression in the formula."""
    unseen = {}
    for factor, (kind, state) in spec.encoder_state.items():
        if kind.value != "categorical":
            continue
        # Let formulaic evaluate the factor's expression on X, so that a
        # categorical variable is handled however it appears in the formula.
        observed_spec = formulaic.model_matrix(f"0 + {factor}", X).model_spec
        if observed_spec is None:
            raise ValueError(f"Could not evaluate the factor {factor} on X.")
        _, observed_state = observed_spec.encoder_state[factor]
        new_levels = [
            level
            for level in observed_state["categories"]
            if level not in state["categories"]
        ]
        if new_levels:
            unseen[str(factor)] = new_levels
    return unseen
