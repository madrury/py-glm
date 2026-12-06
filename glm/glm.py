import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd

from glm.encoding import EncodedData, encode_design, encode_response, learn_formula
from glm.families import ExponentialFamily, TestDistribution
from glm.standardize import Standardizer, check_standardizer
from glm.hypothesis import HypothesisTests
from glm.types import (
    CoefficientMask,
    CoefficientPath,
    CoefficientSummary,
    CoefficientVector,
    CooksDistances,
    CovarianceMatrix,
    DesignFrame,
    DesignMatrix,
    DesignSpec,
    Deviance,
    DeviancePath,
    DevianceGradient,
    DevianceHessian,
    DevianceWeights,
    ModelFormula,
    FrequencyWeights,
    InformationMatrix,
    LeverageVector,
    LinearPredictor,
    MeanVector,
    Offset,
    RelativeDecrements,
    RowSeries,
    PValueVector,
    PrecisionWeights,
    ResidualKind,
    ResidualVector,
    ResponseVector,
    ScoringStep,
    StandardErrorVector,
    Standardization,
)
from glm.utils import (
    check_full_rank,
    check_intercept,
    check_residual_kind,
    check_standardization,
    default_X_names,
    default_y_name,
    has_intercept_column,
    hash_array,
)

NON_FINITE_ESTIMATES_MESSAGE = (
    "Fitting failed: the coefficient estimates are not finite. This can happen "
    "when the maximum likelihood estimate does not exist, e.g. a binary response "
    "that is all zeros or all ones, or one perfectly separated by the predictors."
)
FAILED_FIT_DIAGNOSTICS_HINT = (
    " The model's fit_diagnostics_ has the path of the deviance and coefficients"
    " up to the failure."
)
REGULARIZED_INFERENCE_MESSAGE = (
    "Standard errors, covariances and p-values are not available for "
    "regularized models: the penalty biases the estimates, so intervals built "
    "from their sampling variance don't cover the true coefficients. Use the "
    "bootstrap (see Simulation) for the variability of a ridge fit."
)


class ConvergenceWarning(UserWarning):
    """Fisher scoring stopped at max_iter iterations before meeting its
    convergence tolerance, so the estimates may not be the maximum likelihood
    (or penalized maximum likelihood) estimates."""


@dataclass(frozen=True, eq=False)
class FitDiagnostics:
    """How Fisher scoring evolved: the path of the penalized deviance over the
    iterations, the coefficients over the iterations, and the relative Newton
    decrement at each step (which decides convergence). Useful for investigating
    a fit that didn't converge:

      - A deviance decreasing steadily toward zero, with coefficients growing
        without bound, suggests the maximum likelihood estimate doesn't exist,
        e.g. a binary response separated by the predictors.
      - Decrements falling steadily on a log scale suggest the fit simply
        needs more iterations.
      - A deviance that rises and falls suggests the full Fisher steps
        overshoot.

    Attributes
    ----------
    deviances: array, shape (n_iter + 1, )
        The penalized deviance at each iterate. The first entry is the deviance
        of the chosen initial model coefficients.

    coefficients: array, shape (n_iter + 1, p)
        The coefficients at each iterate, on the original scale.

    relative_decrements: array, shape (n_iter, )
        The squared Newton decrement at each step, relative to the penalized
        deviance, λ²/|F|. The fit converges at the first step where it is at
        most tol.

    tol: float
        The convergence tolerance the fit used.

    converged: bool
        Whether the fit met the tolerance within max_iter iterations.
    """

    deviances: DeviancePath
    coefficients: CoefficientPath
    relative_decrements: RelativeDecrements
    tol: float
    converged: bool

    @property
    def n_iter(self) -> int:
        """The count of Fisher scoring iterations the fit took."""
        return int(self.relative_decrements.shape[0])


@dataclass(frozen=True)
class FitInputs:
    """Records which optional inputs were used at the time a model was fit. This
    is used so that a bootstrap resapling, or the residuals, can validate they
    are given the same ones. A bootstrap refits the model to data like the
    original's, so leaving out an offset or weights used during fitting with
    would silently change the model being bootstrapped; leaving them out of the
    residuals would silently compute them from the wrong means or scales.

    The has_binary_response flag records whether every response was 0 or 1. Then
    is used during bootstrap sampling: it determines whether precision weights
    are needed to simulate a Bernoulli model's responses in a parametric
    bootstrap.

    The X_hash attribute contains a 16 byte hash of the training array. This is
    used downstream when the same training array is needed again, such as when
    computing the contranint equation describing a hypothesis test on nested
    models.
    """

    has_offset: bool
    has_frequency_weights: bool
    has_precision_weights: bool
    has_binary_response: bool
    X_hash: str

    def check(self, data: EncodedData) -> None:
        """Raise if the optional inputs encoded in data don't match those the
        model was fit with."""
        mismatches = []
        for name, was_given, is_given in [
            ("offset", self.has_offset, data.offset is not None),
            (
                "frequency_weights",
                self.has_frequency_weights,
                data.frequency_weights is not None,
            ),
            (
                "precision_weights",
                self.has_precision_weights,
                data.precision_weights is not None,
            ),
        ]:
            if was_given and not is_given:
                mismatches.append(
                    f"the model was fit with {name}, so pass them here too"
                )
            elif is_given and not was_given:
                mismatches.append(
                    f"the model was fit without {name}, so don't pass them here"
                )
        if mismatches:
            raise ValueError(
                "The inputs must match those the model was fit with: "
                + "; ".join(mismatches)
                + "."
            )


class GLM:
    """A generalized linear model.

    GLMs are a generalization of the classical linear and logistic models to
    other conditional distributions of response y. A GLM is specified by a
    family of *conditional distributions* dist (forming an exponential family),
    and a *link function* g, which relates the conditional mean of y to a
    linear function of the predictors:

        g(E[y | X]) = X @ β,  or equivalently  E[y | X] = g⁻¹(X @ β)

    so that the model specification is

        y | X ~ dist(μ = g⁻¹(X @ β))

    Here β are the parameters fit in the model, with X @ β a matrix
    multiplication just like in linear regression, and μ is the mean of the
    distribution dist. Some families also have a dispersion parameter, such as
    the Gaussian's variance, which is shared by every observation and estimated
    from the fit.

    In this implementation, a specific GLM is specified with a *family* object
    of ExponentialFamily type, which contains the information about the
    conditional distribution of y (and its connection to X) needed to construct
    the model. See the documentation for ExponentialFamily for details.

    The model is fit to data using the well known Fisher Scoring algorithm,
    which is a Quasi Newton's method where the hessian is replaced with its
    expectation with respect to the assumed distribution of Y | X. This expected
    hessian is called the Fisher Information in statistical literature. When
    using a canonical link function for an exponential family, this reduces to
    exactly Newton's method and thus has quadratic convergence guarentees. When
    using a non-canonical link, such as with Gamma GLM's (which use log, not the
    reciporical function) convergence is sub-quadratic.

    Parameters
    ----------
    family: ExponentialFamily object
        The exponential family used in the model.

    alpha: float, non-negative
        The ridge regularization strength. If non-zero, the loss function
        minimized is a penalized deviance, where the penalty is alpha times
        the sum of the squared coefficients, excluding the intercept, of the
        (by default, standardized) columns of the design matrix.

    standardize: "none", "continuous", or "all"
        Which columns of the design matrix to standardize, to unit standard
        deviation, before a penalized fit, so that the penalty does not depend
        on the predictors' units. "continuous" (the default) leaves indicator
        columns, those of zeros and ones, unscaled; "all" scales them too, as
        glmnet does. Coefficients are always reported on the original scale.
        Standardizing does not change unpenalized fits, so it is skipped when
        alpha is zero.

    Attributes
    ----------
    family: ExponentialFamily object
        The exponential family used in the model.

    alpha: float, non-negative
        The regularization strength.

    formula: str
        An (optional) formula specifying the model.  Used in the case that X is
        passed to fit as a DataFrame. For model formulas, please see the
        formulaic library documentation.

    tests: HypothesisTests
        Namespace encapsulating various tests on the fit coefficients.

    X_spec: formulaic.ModelSpec
        The learned mapping from a data frame to the design matrix, including
        categorical levels and stateful transforms fit on the training data.
        Used to encode new data consistently when making predictions.

    y_spec: formulaic.ModelSpec
        The learned mapping from a data frame to the response vector, from the
        left hand side of the formula.

    X_names: List[str]
        Names for the predictors.

    y_names: str
        Name for the target varaible.

    coef_: array, shape (n_features, )
        The fit parameter estimates. None if the model has not yet been fit.

    deviance_: float
        The final deviance of the fit model on the training data.

    information_matrix_: array, shape (n_features, n_features)
        The estimated information matrix XᵗWX, evaluated at the fit
        coefficients. This is the Fisher information times the dispersion, so
        for an unpenalized fit, the coefficients' covariance is dispersion_
        times its inverse.

    n: float, positive
        The number of observations the model was fit to: the sum of the
        frequency weights of the rows with a non-zero weight. Precision weights
        don't add observations: a precise or imprecise row is still one row
        either way.

    p: integer, positive
        The number of fit parameters in the model.

    fit_inputs_: FitInputs
        Which optional inputs (an offset, and each kind of weights) the model
        was fit with, so that a bootstrap can check it's given the same ones.

    fit_diagnostics_: FitDiagnostics
        How Fisher scoring went: whether it converged, its count of iterations,
        and the path of the deviance and coefficients over time. If the fit
        didn't converge, `fit` warns with a ConvergenceWarning. If fitting
        fails, e.g. with non-finite estimates, we raise an exception, but still
        set this attribute with the path up to the failure. This allows the user
        to diagnose the failure.

    Notes
    -----
    Instead of supplying a `fit_intercept` argument, we have instead assumed the
    programmer has included a column of ones as column 0 of X, X[:, 0]. The fit
    method will throw an exception if this is not the case. When using a
    formula, formulaic will add an intercept by default.
    """

    def __init__(
        self,
        family: ExponentialFamily,
        alpha: float = 0.0,
        standardize: Standardization = "continuous",
    ) -> None:
        check_standardization(standardize)
        self.family = family
        self.alpha = alpha
        self.standardize: Standardization = standardize
        self.formula: ModelFormula | None = None
        self.X_spec: DesignSpec | None = None
        self.y_spec: DesignSpec | None = None
        self.X_names: list[str] | None = None
        self.y_name: str | None = None
        self.coef_: CoefficientVector | None = None
        self.deviance_: Deviance | None = None
        self.n: float | None = None
        self.p: int | None = None
        self.information_matrix_: InformationMatrix | None = None
        self.fit_inputs_: FitInputs | None = None
        self.fit_diagnostics_: FitDiagnostics | None = None

    def fit(
        self,
        X: DesignMatrix | DesignFrame,
        y: ResponseVector | None = None,
        formula: ModelFormula | None = None,
        *,
        X_names: list[str] | None = None,
        y_name: str | None = None,
        warm_start: CoefficientVector | None = None,
        offset: Offset | RowSeries | None = None,
        frequency_weights: FrequencyWeights | RowSeries | None = None,
        precision_weights: PrecisionWeights | RowSeries | None = None,
        max_iter: int = 100,
        tol: float = 1e-8,
        validate_intercept: bool = True,
    ) -> Self:
        """Fit the GLM model to training data.

        Fitting the model uses the well known Fisher scoring algorithm.

        The per-row vectors, offset and weights, must follow X's type. With a
        numpy array X, they must be numpy arrays. With a DataFrame X, a numpy
        array is matched to X's rows by position, and a pandas Series by label:
        its index must equal X's, or fit raises. The same holds wherever these
        vectors are passed: predict, score, the bootstraps, and the ridge paths.

        Parameters
        ----------
        X: array, shape (n_samples, n_features) or pd.DataFrame
            Training data.

        y: array, shape (n_samples, )
            Response /Target vector.

        formula: str
            A formula specifying the model.  Used in the case that X is passed
            as a DataFrame. For documentation on model formulas, please see
            the formulaic library documentation. For penalized models (alpha
            > 0), categorical variables are encoded with a column for every
            level, rather than dropping a reference level, so that the penalty
            treats all levels alike.

        warm_start: array, shape (n_features, )
            Initial values to use for the parameter estimates in the
            optimization, useful when fitting an entire regulatization path of
            models. If not supplied, the initial intercept estimate will be the
            mean of the target array, and all other parameter estimates will be
            initialized to zero.

        offset: array or pd.Series, shape (n_samples, )
            Offsets for samples. If provided, the model fit is
                E[Y|X] = family.inv_link(X @ coef + offset)
            This is specially useful in models with exposures, as in Poisson
            regression.

        frequency_weights: array or pd.Series, shape (n_samples, )
            How many identical observations each row stands for, e.g. for data
            compressed by storing repeated records once, with a count. Fitting
            with them is equivalent to fitting to the expanded data.

        precision_weights: array or pd.Series, shape (n_samples, )
            How much more precise each row's response is than a single
            observation's: the response's variance is the family's variance
            divided by the weight. For example, a proportion of successes,
            weighted by its number of trials, or an average, weighted by the
            number of values averaged. These are what R's glm calls prior
            weights.

        max_iter: positive integer
            The maximum number of iterations for the fitting algorithm.

        tol: float, non-negative and less than one
            The convergence tolerance for the fitting algorithm. Fitting stops
            when the decrease in the penalized deviance that the next step
            predicts, relative to the current penalized deviance, is within this
            tolerance (see relative_decrement). The default, 1e-8, matches the
            relative tolerance of R's glm.control and of statsmodels.

        validate_intercept: bool
            Should we defensively check that column 0 of the design matrix,
            X[:, 0], is an intercept? Defaults to True.

        Returns
        -------
        self: GLM object
            The fit model.

        Notes
        -----
        Frequency and precision weights give the same coefficients, but
        different degrees of freedom: only frequency weights record the number
        of observations.

        Precision weights are used when a row of data represents a mean of
        multiple units. So a row is one observation of an average, and as such,
        has smaller variance than a single observed instance. For example, a row
        may record y = k/m as the proportion of successes in m binomial trials.
        Here the variance of a single observed proportion is:

            var(y) = var(k)/m² = m μ(1 - μ) / m² = μ(1 - μ)/m

        The family's variance function alone would overestimate it as μ(1 - μ).
        Passing precision weights m fixes this issue, which leads to appropriate
        standard errors (and dispersions for families that estimate one).

        The two weights can be combined: each row's weight in the deviance is
        their product.
        """
        # This protects against calling fit twice, having the model not raise,
        # and leaving the initial fit's final state behind.
        self._clear_fit_results()
        data = self._encode_training_data(
            X,
            y,
            formula,
            X_names=X_names,
            y_name=y_name,
            offset=offset,
            frequency_weights=frequency_weights,
            precision_weights=precision_weights,
        )
        return self._fit(
            data,
            warm_start=warm_start,
            max_iter=max_iter,
            tol=tol,
            validate_intercept=validate_intercept,
        )

    def _encode_training_data(
        self,
        X: DesignMatrix | DesignFrame,
        y: ResponseVector | None,
        formula: ModelFormula | None,
        *,
        X_names: list[str] | None,
        y_name: str | None,
        offset: Offset | RowSeries | None,
        frequency_weights: FrequencyWeights | RowSeries | None,
        precision_weights: PrecisionWeights | RowSeries | None,
    ) -> EncodedData:
        """Learn the model's encoding from its training data, and encode it.

        With a formula, the formula's specs are learned from X, and stored on
        the model with the column names. Without one, X is already the design
        matrix, and only the names are stored. Either way, the per-row vectors
        are then encoded with the design matrix (see EncodedData.from_inputs).
        """
        if formula:
            if not isinstance(X, pd.DataFrame):
                raise TypeError(
                    f"X must be a DataFrame if a formula is "
                    f"supplied, got a {type(X)}"
                )
            matrices = learn_formula(formula, X, penalized=self._is_regularized())
            self.formula = formula
            self.X_spec = matrices.rhs.model_spec
            self.y_spec = matrices.lhs.model_spec
            self.X_names = list(matrices.rhs.model_spec.column_names)
            self.y_name = matrices.lhs.model_spec.column_names[0]
            design_matrix: DesignMatrix = np.asarray(matrices.rhs)
            response: ResponseVector = np.asarray(matrices.lhs).squeeze(axis=1)
        else:
            if not isinstance(X, np.ndarray):
                raise TypeError(
                    f"X must be a numpy array if no formula is "
                    f"supplied, got a {type(X)}"
                )
            if not isinstance(y, np.ndarray):
                raise TypeError(
                    f"y must be a numpy array if no formula is "
                    f"supplied, got a {type(y)}"
                )
            if X_names:
                self.X_names = X_names
            else:
                self.X_names = default_X_names(X)
            if y_name:
                self.y_name = y_name
            else:
                self.y_name = default_y_name()
            design_matrix, response = X, y
        return EncodedData.from_inputs(
            X,
            design_matrix,
            response,
            offset=offset,
            frequency_weights=frequency_weights,
            precision_weights=precision_weights,
        )

    def _fit(
        self,
        data: EncodedData,
        *,
        warm_start: CoefficientVector | None,
        max_iter: int,
        tol: float,
        validate_intercept: bool,
        standardizer: Standardizer | None = None,
    ) -> Self:
        """Fit the GLM model to some encoded training data, which must have a
        response.

        A caller fitting several penalized models to the same X, such as a
        RidgePath fitting to the same data with various alphas, may pass a fit
        Standardizer. This allows learning a standardizer only once.

        If no standardizer is passed, one is learned here then discarded, the
        coefficients are stored on the original scale, so standardization is not
        needed to score the model.
        """
        X = data.design
        y = data.required_response()
        # Record which optional inputs were given, before using defaults for
        # the missing ones.
        fit_inputs = FitInputs(
            has_offset=data.offset is not None,
            has_frequency_weights=data.frequency_weights is not None,
            has_precision_weights=data.precision_weights is not None,
            has_binary_response=bool(np.all((y == 0) | (y == 1))),
            X_hash=hash_array(X),
        )
        if validate_intercept:
            check_intercept(X)
        offset = data.offset_or_zeros()
        frequency_weights = data.frequency_weights_or_ones()
        # Each row's weight on its contribution to the deviance.
        deviance_weights = data.deviance_weights()
        # A ridge penalty makes the fit well defined even when the matrix is
        # rank deficient.
        if not self._is_regularized():
            # Zero weight rows do not influence the fit, so don't need to be
            # accounted for in the rank.
            # We note that we require the information matricies X^t W X (where W
            # is the diagonal matrix of working weights) to be full rank at each
            # iteration. It sufficies to ensure that X itself is full rank,
            # because rank(XᵗWX) = rank(√WX) = rank(X).
            check_full_rank(X[deviance_weights > 0], self.X_names or default_X_names(X))
        penalized_coefficients = self._penalized_coefficients(X)
        # We're gonna reference self.family a lot, so cache a local variable for
        # a bit of efficiency.
        family = self.family
        if warm_start is None:
            warm_start = self._cold_start(X, y, offset, deviance_weights)
        # Penalized fits work on standardized columns, so that the penalty does
        # not depend on the predictors' units. Unpenalized fits are unchanged
        # by standardizing, so skip it for them.
        active_standardizer: Standardizer | None = None
        design, β = X, warm_start
        if self._is_regularized() and self.standardize != "none":
            if standardizer is None:
                standardizer = Standardizer(self.standardize).fit(X, frequency_weights)
            check_standardizer(standardizer, self.standardize, X)
            active_standardizer = standardizer
            design = active_standardizer.transform(X)
            β = active_standardizer.coef_to_standardized(warm_start)

        # Closure to help convert coefficients back to their native scale.
        def original_scale(β: CoefficientVector) -> CoefficientVector:
            if active_standardizer is None:
                return β
            return active_standardizer.coef_to_original(β)

        # ------------------------------------------------------------------------------
        # Begin main loop:
        # ------------------------------------------------------------------------------
        η = design @ β + offset
        μ = family.inv_link(η)
        penalized_deviance = self._penalized_deviance(
            y, μ, β, penalized_coefficients, deviance_weights
        )
        # Record each iterate, for the fit's diagnostics.
        deviance_path = [penalized_deviance]
        coefficient_path = [original_scale(β)]
        relative_decrements: list[float] = []

        def diagnostics(converged: bool) -> FitDiagnostics:
            return FitDiagnostics(
                deviances=np.array(deviance_path),
                coefficients=np.vstack(coefficient_path),
                relative_decrements=np.array(relative_decrements),
                tol=tol,
                converged=converged,
            )

        is_converged = False
        n_iter = 0
        while n_iter < max_iter and not is_converged:
            # The gradient and expected Hessian of half the penalized deviance.
            gradient = self._deviance_gradient(design, y, η, μ, deviance_weights)
            hessian: DevianceHessian = self._information_matrix(
                design, η, μ, deviance_weights
            )
            if self._is_regularized():
                gradient = gradient + self._penalty_gradient(β, penalized_coefficients)
                hessian = self._add_penalty_hessian(hessian, penalized_coefficients)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError as e:
                # Keep the path so far, so the caller can investigate the
                # failure.
                self.fit_diagnostics_ = diagnostics(converged=False)
                raise ValueError(
                    NON_FINITE_ESTIMATES_MESSAGE + FAILED_FIT_DIAGNOSTICS_HINT
                ) from e
            # Check before stepping, as the convergence check uses predicted
            # decrease, which is the first order estimate of the decrease using
            # the current β. Take the step either way: at convergence it is
            # tiny, and refines the estimate.
            decrement = relative_decrement(gradient, step, penalized_deviance)
            relative_decrements.append(decrement)
            is_converged = decrement <= tol
            β = β - step
            # Update the fit values using the new coefficients for the next run
            # throught the loop. In case we terminate: the coefficients and
            # penalized deviance are the correct final values. The deviance is
            # used later to update to the final information matrix.
            η = design @ β + offset
            μ = family.inv_link(η)
            penalized_deviance = self._penalized_deviance(
                y, μ, β, penalized_coefficients, deviance_weights
            )
            deviance_path.append(penalized_deviance)
            coefficient_path.append(original_scale(β))
            n_iter += 1

        β = original_scale(β)
        if not np.all(np.isfinite(β)):
            # Keep the paths, so the caller may investigate the failure.
            self.fit_diagnostics_ = diagnostics(converged=False)
            raise ValueError(NON_FINITE_ESTIMATES_MESSAGE + FAILED_FIT_DIAGNOSTICS_HINT)
        if not is_converged:
            warnings.warn(
                f"Fisher scoring did not converge within max_iter={max_iter} "
                f"iterations (tol={tol}), so the estimates may be inaccurate. "
                f"Consider a larger max_iter, and see the model's "
                f"fit_diagnostics_ for the path of the fit.",
                ConvergenceWarning,
                stacklevel=3,
            )
        self.fit_diagnostics_ = diagnostics(converged=is_converged)
        self.coef_ = β
        self.deviance_ = family.deviance(y, μ, deviance_weights)
        self.n = float(np.sum(frequency_weights[deviance_weights > 0]))
        self.p = X.shape[1]
        # η and μ come from the loop, which may have worked on standardized
        # columns, while the information matrix is wanted on the original ones.
        # Mixing them is fine: standardizing changes the coefficients but not
        # the linear predictor, design @ β = X @ coef_, so η and μ, and with
        # them the working weights, are the same in either coordinates.
        self.information_matrix_ = self._information_matrix(X, η, μ, deviance_weights)
        self.fit_inputs_ = fit_inputs
        return self

    def predict(
        self, X: DesignMatrix | DesignFrame, offset: Offset | RowSeries | None = None
    ) -> MeanVector:
        """Return predictions from a fit model (estimates of E[y | X]).

        Predictions are computed using the inverse link function in the family
        used to fit the model:

            preds = family.inv_link(X @ self.coef_)

        In the case of binary models, predict *does not* make class assignments,
        it returns a probability of class membership.

        For a model fit with a formula, new data may contain a level of a
        categorical variable that the training data did not. The different
        encoding for penalized and unpenalized models has an effect here:

        - An unpenalized model encodes each level relative to a reference level,
        whose indicators are all zero. So an unseen level would be
        indistinguishable from the reference level.
        - A penalized model encodes every level with its own indicator, and
        shrinks each level's coefficient toward zero. So a level with no
        training data gets no effect at all: its indicators are all zero, and
        its prediction is the baseline.

        In the unpenalized case, we raise an error instead of silently falling
        back to the reference level prediction. In the penalized case, we do not
        raise, since the predictions fall back to the baseline case.

        Parameters
        ----------
        X: array, shape (n_samples, n_features) or pd.DataFrame
            Inference data.

        offset: array or pd.Series, shape (n_samples, )
            Offsets to add on the linear predictor when making predictions.

        Returns
        -------
        preds: array, shape (n_samples, )
            Model predictions.
        """
        if self.coef_ is None:
            raise ValueError(
                "Model is not fit, and cannot be used to make predictions."
            )
        data = EncodedData.from_inputs(X, self.design_matrix(X), offset=offset)
        return self._mean(data)

    def score(
        self,
        X: DesignMatrix | DesignFrame,
        y: ResponseVector | RowSeries,
        *,
        offset: Offset | RowSeries | None = None,
        frequency_weights: FrequencyWeights | RowSeries | None = None,
        precision_weights: PrecisionWeights | RowSeries | None = None,
    ) -> Deviance:
        """Return the deviance of a fit model on a given dataset.

        Parameters
        ----------
        X: array, shape (n_samples, n_features) or pd.DataFrame
            Data set.

        y: array, shape (n_samples, )
            Response vector aligned to X.

        offset: array or pd.Series, shape (n_samples, )
            Offsets to add on the linear predictor, as for predict.

        frequency_weights, precision_weights: arrays or pd.Series, shape (n_samples, )
            Weights on each row's contribution to the deviance, as for fit.

        Returns
        -------
        deviance: float
            The model's deviance on the data.
        """
        if self.coef_ is None:
            raise ValueError("Model is not fit, and cannot be scored.")
        data = EncodedData.from_inputs(
            X,
            self.design_matrix(X),
            y,
            offset=offset,
            frequency_weights=frequency_weights,
            precision_weights=precision_weights,
        )
        return self.family.deviance(
            data.required_response(), self._mean(data), data.deviance_weights()
        )

    def residuals(
        self,
        X: DesignMatrix | DesignFrame,
        y: ResponseVector | None = None,
        *,
        kind: ResidualKind = "deviance",
        standardized: bool = False,
        offset: Offset | RowSeries | None = None,
        frequency_weights: FrequencyWeights | RowSeries | None = None,
        precision_weights: PrecisionWeights | RowSeries | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResidualVector:
        """Return the residuals of a fit model on a given dataset, one per row.

        A GLM's variance depends on its mean, so the raw miss y - μ means more
        for a row with a small variance than for one with a large variance.
        Each kind of residual measures the miss on a different scale. With
        weights w (the precision weights; see below), V the family's variance
        function, and d the unit deviance:

          - "response": y - μ, in the response's units. Easy to explain, but
            rows with large variances have large residuals, so they don't
            compare across rows.
          - "pearson": √w (y - μ) / √V(μ), the miss in standard deviations, up
            to the dispersion. Their sum of squares over n - p is the Pearson
            estimate of the dispersion.
          - "deviance": sign(y - μ) √(w d(y, μ)), each row's signed share of
            the deviance: their squares sum to deviance_. Usually closer to
            normal than Pearson residuals, so the usual choice for plots.
          - "working": (y - μ) dη/dμ, the miss on the scale of the linear
            predictor, as Fisher scoring sees it. Added to a predictor's term
            in the linear predictor, these give partial residuals, which show
            whether the predictor needs a transformation, such as a spline.
          - "quantile": Φ⁻¹ of each response's probability under its fit
            distribution (see ExponentialFamily.quantile_residuals). They are
            exactly standard normal if the model is right, even for a
            discrete response, whose other residuals form stripes in plots,
            one for each value of y. For discrete families they are
            randomized, so each call gives different residuals unless rng is
            seeded. Not available for QuasiPoisson, which has no distribution.

        The offset and weights must be those the model was fit with, as for the
        bootstraps. Leaving out an offset silently computes residuals from the
        wrong means, so it raises instead.

        Parameters
        ----------
        X: array, shape (n_samples, n_features) or pd.DataFrame
            Data set.

        y: array, shape (n_samples, )
            The response. Required for a model fit without a formula, and must
            not be supplied for a model fit with one, as the formula
            determines the response.

        kind: "response", "pearson", "deviance", "working" or "quantile"
            The kind of residuals, as described above. Defaults to "deviance".

        standardized: bool
            Divide Pearson or deviance residuals by √(φ (1 - h)), where φ is
            the dispersion_ and h the row's leverage, the diagonal of the hat
            matrix. A row with high leverage pulls the fit toward itself, so
            its residual is smaller than its response's spread alone suggests;
            standardizing corrects for that, so that every row's residual has
            about unit variance. These are R's rstandard. Only available for
            the data the model was fit to, and not for regularized models, as
            for leverage.

        offset: array or pd.Series, shape (n_samples, )
            Offsets to add on the linear predictor, as for fit.

        frequency_weights: array or pd.Series, shape (n_samples, )
            How many identical observations each row stands for, as for fit.
            Each of a row's observations has the same residual, so they don't
            change the residuals: a row with frequency weight f has the
            residual of each of its f observations. Sum a statistic over the
            observations by weighting the rows: the squared deviance residuals,
            weighted by the frequency weights, sum to deviance_.

        precision_weights: array or pd.Series, shape (n_samples, )
            How much more precise each row's response is, as for fit. A more
            precise response has a smaller variance, so they scale the Pearson
            and deviance residuals by √w, and set the spread of each
            response's distribution for quantile residuals. Rows with zero
            precision weight have no distribution, so their quantile
            residuals are NaN.

        rng: numpy Generator
            The source of randomness for the quantile residuals of a discrete
            family. Without one, draws come from numpy's global random state.
            Unused by the other kinds.

        Returns
        -------
        residuals: array, shape (n_samples, )
            The residuals.
        """
        if self.coef_ is None:
            raise ValueError("Model is not fit, and has no residuals.")
        check_residual_kind(kind)
        if standardized and kind not in ("pearson", "deviance"):
            raise ValueError(
                f"Only Pearson and deviance residuals can be standardized, got "
                f"kind={kind!r}. Quantile residuals are already on a unit "
                f"scale, and response and working residuals aren't meant to be."
            )
        if standardized:
            self._check_influence_available()
        data = self._encode_like_fit(
            X,
            self.response_vector(X, y),
            offset=offset,
            frequency_weights=frequency_weights,
            precision_weights=precision_weights,
        )
        η = self._linear_predictor(data)
        μ = self.family.inv_link(η)
        residuals = self._residuals(data, η, μ, kind, rng=rng)
        if standardized:
            leverages = self._leverage(data, η, μ)
            residuals = residuals / np.sqrt(self.dispersion_ * (1 - leverages))
        return residuals

    def leverage(
        self,
        X: DesignMatrix | DesignFrame,
        *,
        offset: Offset | RowSeries | None = None,
        frequency_weights: FrequencyWeights | RowSeries | None = None,
        precision_weights: PrecisionWeights | RowSeries | None = None,
    ) -> LeverageVector:
        """Return the leverage of each row of the data the model was fit to:
        the diagonal of the hat matrix, at the fit means,

            h = w x (XᵗWX)⁻¹ xᵗ,

        where x is the row of the design matrix, XᵗWX the information matrix,
        and w the row's working weight (see ExponentialFamily.working_weights).

        A row's leverage measures how strongly its own response pulls its fit
        mean toward itself: a row far from the others in predictor space, or
        with a large working weight, has high leverage. Leverages lie between
        0 and 1, and sum to p, so a typical row has leverage p / n; rows with
        a few times that are worth a look.

        Only available for the data the model was fit to, with the offset and
        weights it was fit with, as leverage measures a row's pull on the fit;
        and not for regularized models, whose penalty changes each row's pull.

        Parameters
        ----------
        X: array, shape (n_samples, n_features) or pd.DataFrame
            The data the model was fit to.

        offset: array or pd.Series, shape (n_samples, )
            The offset the model was fit with.

        frequency_weights: array or pd.Series, shape (n_samples, )
            The frequency weights the model was fit with. A row with frequency
            weight f stands for f observations, each with the leverage given
            here, as in the expanded data. So the leverages, weighted by the
            frequency weights, sum to p.

        precision_weights: array or pd.Series, shape (n_samples, )
            The precision weights the model was fit with. A more precise row
            has a larger working weight, and so more leverage.

        Returns
        -------
        leverages: array, shape (n_samples, )
            The leverage of a single observation at each row.
        """
        if self.coef_ is None:
            raise ValueError("Model is not fit, and has no leverages.")
        self._check_influence_available()
        data = self._encode_like_fit(
            X,
            None,
            offset=offset,
            frequency_weights=frequency_weights,
            precision_weights=precision_weights,
        )
        η = self._linear_predictor(data)
        return self._leverage(data, η, self.family.inv_link(η))

    def cooks_distance(
        self,
        X: DesignMatrix | DesignFrame,
        y: ResponseVector | None = None,
        *,
        offset: Offset | RowSeries | None = None,
        frequency_weights: FrequencyWeights | RowSeries | None = None,
        precision_weights: PrecisionWeights | RowSeries | None = None,
    ) -> CooksDistances:
        """Return Cook's distance for each row of the data the model was fit
        to: how far the fit moves when the row's observation is left out.

        Leaving out observation i moves the coefficients from β to β₍ᵢ₎. Cook's
        distance measures that move in the metric of the coefficients'
        covariance, so that it doesn't depend on the predictors' units:

            D = (β - β₍ᵢ₎)ᵗ XᵗWX (β - β₍ᵢ₎) / (p φ).

        Refitting once per row would be slow, so, as R's cooks.distance does,
        we use the one step approximation to β₍ᵢ₎ from the full fit [1], which
        gives

            D = r² h / (p (1 - h)),

        with r the row's standardized Pearson residual, h its leverage, φ the
        dispersion_ and p the count of coefficients. For a Gaussian model it is
        exact. So an observation is influential when it is poorly fit (large
        r) *and* has leverage to pull the fit (large h): either alone is not
        enough. Values above about 1, or far above the rest, mark observations
        whose removal would change the conclusions, and are worth checking.

        Only available for the data the model was fit to, and not for
        regularized models, as for leverage.

        Parameters
        ----------
        X: array, shape (n_samples, n_features) or pd.DataFrame
            The data the model was fit to.

        y: array, shape (n_samples, )
            The response. Required for a model fit without a formula, and must
            not be supplied for a model fit with one, as the formula
            determines the response.

        offset: array or pd.Series, shape (n_samples, )
            The offset the model was fit with.

        frequency_weights: array or pd.Series, shape (n_samples, )
            The frequency weights the model was fit with. A row with frequency
            weight f stands for f observations, and its distance is that of
            leaving out one of them, as in the expanded data. Leaving out all
            f at once would move the fit further.

        precision_weights: array or pd.Series, shape (n_samples, )
            The precision weights the model was fit with.

        Returns
        -------
        distances: array, shape (n_samples, )
            Cook's distance for each row.

        References
        ----------
        .. [1] D. A. Williams, "Generalized Linear Model Diagnostics Using the
           Deviance and Single Case Deletions", Journal of the Royal
           Statistical Society, Series C, 36(2), 1987, pp. 181-191.
        """
        if self.coef_ is None or self.p is None:
            raise ValueError("Model is not fit, and has no Cook's distances.")
        self._check_influence_available()
        data = self._encode_like_fit(
            X,
            self.response_vector(X, y),
            offset=offset,
            frequency_weights=frequency_weights,
            precision_weights=precision_weights,
        )
        η = self._linear_predictor(data)
        μ = self.family.inv_link(η)
        pearson = self._residuals(data, η, μ, "pearson")
        leverages = self._leverage(data, η, μ)
        distances: CooksDistances = (
            pearson**2 * leverages / (self.dispersion_ * self.p * (1 - leverages) ** 2)
        )
        return distances

    def _encode_like_fit(
        self,
        X: DesignMatrix | DesignFrame,
        response: ResponseVector | None,
        *,
        offset: Offset | RowSeries | None,
        frequency_weights: FrequencyWeights | RowSeries | None,
        precision_weights: PrecisionWeights | RowSeries | None,
    ) -> EncodedData:
        """Encode data for a fit model, raising unless it comes with the same
        optional inputs, an offset and each kind of weights, that the model was
        fit with (see FitInputs)."""
        # Set together with coef_ when fitting.
        assert self.fit_inputs_ is not None
        data = EncodedData.from_inputs(
            X,
            self.design_matrix(X),
            response,
            offset=offset,
            frequency_weights=frequency_weights,
            precision_weights=precision_weights,
        )
        self.fit_inputs_.check(data)
        return data

    def _residuals(
        self,
        data: EncodedData,
        η: LinearPredictor,
        μ: MeanVector,
        kind: ResidualKind,
        rng: np.random.Generator | None = None,
    ) -> ResidualVector:
        """The unstandardized residuals of the given kind; see residuals."""
        y = data.required_response()
        weights = data.precision_weights_or_ones()
        residuals: ResidualVector
        match kind:
            case "response":
                residuals = y - μ
            case "pearson":
                residuals = (
                    np.sqrt(weights) * (y - μ) / np.sqrt(self.family.variance(μ))
                )
            case "deviance":
                # Rounding can leave a unit deviance a hair below zero when y
                # is very near μ.
                unit_deviances = np.maximum(self.family.unit_deviance(y, μ), 0.0)
                residuals = np.sign(y - μ) * np.sqrt(weights * unit_deviances)
            case "working":
                residuals = (y - μ) / self.family.d_inv_link(η, μ)
            case "quantile":
                residuals = np.full(data.n_rows, np.nan)
                has_weight = weights > 0
                residuals[has_weight] = self.family.quantile_residuals(
                    y[has_weight],
                    μ[has_weight],
                    self.dispersion_,
                    (
                        None
                        if data.precision_weights is None
                        else data.precision_weights[has_weight]
                    ),
                    rng=rng,
                )
        return residuals

    def _check_influence_available(self) -> None:
        """Raise for a regularized model, for which the leverages, and the
        statistics built on them, aren't available."""
        if self._is_regularized():
            raise ValueError(
                "Leverages, standardized residuals and Cook's distances are not "
                "available for regularized models: the penalty changes each "
                "row's leverage on the fit."
            )

    def _leverage(
        self, data: EncodedData, η: LinearPredictor, μ: MeanVector
    ) -> LeverageVector:
        """The leverage of a single observation at each row of the training
        data, at the fit means; see leverage. The working weight w includes
        the row's precision weight, but not its frequency weight, so that each
        of the observations a row stands for has the leverage it has in the
        expanded data.

        The leverages are only meaningful for the data the model was fit to,
        so this raises unless data gives back the information matrix of the
        fit: the same design matrix, offset, and weights.
        """
        assert self.information_matrix_ is not None
        X = data.design
        information = self._information_matrix(X, η, μ, data.deviance_weights())
        if information.shape != self.information_matrix_.shape or not np.allclose(
            information, self.information_matrix_, rtol=1e-8, atol=0.0
        ):
            raise ValueError(
                "Leverages, and the standardized residuals and Cook's distances "
                "built on them, measure each row's pull on the fit, so they're "
                "only available for the data the model was fit to: pass the "
                "same X, offset and weights as to fit."
            )
        working_weights = self.family.working_weights(
            η, μ, data.precision_weights_or_ones()
        )
        # x (XᵗWX)⁻¹ xᵗ for each row, without forming the n x n hat matrix.
        solved = np.linalg.solve(self.information_matrix_, X.T)
        leverages: LeverageVector = working_weights * np.einsum("ij,ji->i", X, solved)
        return leverages

    def _linear_predictor(self, data: EncodedData) -> LinearPredictor:
        """The fit model's linear predictor, Xβ + offset, for encoded data."""
        assert self.coef_ is not None
        η: LinearPredictor = data.design @ self.coef_ + data.offset_or_zeros()
        return η

    def _mean(self, data: EncodedData) -> MeanVector:
        """The fit model's estimate of E[y | X] for encoded data."""
        return self.family.inv_link(self._linear_predictor(data))

    def design_matrix(self, X: DesignMatrix | DesignFrame) -> DesignMatrix:
        """Return the design matrix a fit model uses for the given data.

        For a model fit with a formula, the data frame is encoded with the
        formula's specs learned when fitting, so that categorical levels and
        stateful transforms such as center(x) are encoded as they were in
        training. For a model fit without a formula, the data is already a
        design matrix, and is returned as it is.

        Parameters
        ----------
        X: array, shape (n_samples, n_features) or pd.DataFrame
            Data, a DataFrame for a model fit with a formula, and a numpy array
            for a model fit without one.

        Returns
        -------
        design_matrix: array, shape (n_samples, n_coefficients)
            The design matrix.
        """
        if not self.is_fit():
            raise ValueError("Model is not fit, and cannot encode data.")
        if self.X_spec is not None:
            if not isinstance(X, pd.DataFrame):
                raise self._X_type_error(X)
            return encode_design(self.X_spec, X)
        if not isinstance(X, np.ndarray):
            raise self._X_type_error(X)
        return X

    def response_vector(
        self, X: DesignMatrix | DesignFrame, y: ResponseVector | None = None
    ) -> ResponseVector:
        """Return the response a fit model uses for the given data.

        For a model fit with a formula, the response is taken from the data
        frame by the formula's left hand side, so y must not be supplied. For
        a model fit without a formula, y is the response, and is returned as
        it is.

        Parameters
        ----------
        X: array, shape (n_samples, n_features) or pd.DataFrame
            Data, a DataFrame for a model fit with a formula, and a numpy array
            for a model fit without one.

        y: array, shape (n_samples, )
            The response, for a model fit without a formula only.

        Returns
        -------
        response: array, shape (n_samples, )
            The response vector.
        """
        if not self.is_fit():
            raise ValueError("Model is not fit, and cannot encode data.")
        if self.X_spec is not None:
            if y is not None:
                raise ValueError(
                    "y must not be supplied for a model fit with a formula, as "
                    "the response is taken from the formula."
                )
            if not isinstance(X, pd.DataFrame):
                raise self._X_type_error(X)
            # A formula fit learns both specs together.
            assert self.y_spec is not None
            return encode_response(self.y_spec, X)
        if not isinstance(y, np.ndarray):
            raise TypeError(
                f"y must be a numpy array for a model fit without a formula, "
                f"got a {type(y)}"
            )
        return y

    @property
    def tests(self) -> HypothesisTests:
        """Returns a HypothesisTests object encapsulating various tests of
        linear constraint null hypotheses.
        """
        return HypothesisTests(self)

    @property
    def dispersion_(self) -> float:
        """Return an estimate of the dispersion parameter phi."""
        if self.deviance_ is None or self.n is None or self.p is None:
            raise ValueError(
                "Dispersion parameter can only be estimated for a fit model."
            )
        if self.family.has_dispersion:
            return self.deviance_ / (self.n - self.p)
        else:
            return 1.0

    @property
    def coef_covariance_matrix_(self) -> CovarianceMatrix:
        """The estimated covariance matrix of the coefficients, dispersion_
        times the inverse of information_matrix_. Not available for
        regularized models."""
        if self._is_regularized():
            raise ValueError(REGULARIZED_INFERENCE_MESSAGE)
        if self.information_matrix_ is None:
            raise ValueError(
                "Parameter covariances can only be estimated for a fit model."
            )
        return self.dispersion_ * np.linalg.inv(self.information_matrix_)

    @property
    def coef_standard_error_(self) -> StandardErrorVector:
        """The estimated standard errors of the coefficients. Not available for
        regularized models."""
        return np.sqrt(np.diag(self.coef_covariance_matrix_))

    @property
    def p_values_(self) -> PValueVector:
        """Return an array of p-values for the fit coefficients, testing the
        hypothesis that each true coefficient is zero. The test statistic,
        estimate / standard error, is compared with the family's reference
        distribution: Student's t if it estimates a dispersion, the standard
        normal if not (see ExponentialFamily.coefficient_test). summary_frame
        gives the p-values along with the coefficients' names.
        """
        if self._is_regularized():
            raise ValueError(REGULARIZED_INFERENCE_MESSAGE)
        if self.coef_ is None:
            raise ValueError("p-values can only be computed for a fit model.")
        statistics = self.coef_ / self.coef_standard_error_
        if self.n is None or self.p is None:
            raise ValueError("p-values can only be computed for a fit model.")
        # Two tailed: the chance of a statistic at least this far from zero.
        d: TestDistribution = self.family.coefficient_test(residual_df=self.n - self.p)
        return 2 * d.distribution.sf(np.abs(statistics))

    def summary_frame(self, level: float = 0.95) -> CoefficientSummary:
        """A table of the fit coefficients, one row per coefficient.

        The columns are the estimate, its standard error, the test statistic
        for the hypothesis that the coefficient is zero (labelled "t" or "z",
        as the family's reference distribution is Student's t or the standard
        normal; see ExponentialFamily.coefficient_test), its two tailed
        p-value, and the bounds of a confidence interval. For regularized
        models, only the estimates are given, as the standard errors, tests
        and intervals aren't valid (see coef_covariance_matrix_).

        Parameters
        ----------
        level: float, between 0 and 1
            The confidence level of the intervals, e.g. 0.99 for 99% intervals.
            A level below 0.5 warns, as it's likely a significance level.
        """
        if self.coef_ is None:
            raise ValueError("A summary is only available for a fit model.")
        if self.n is None or self.p is None:
            raise ValueError("p-values can only be computed for a fit model.")
        if not 0 < level < 1:
            raise ValueError(f"level must be between 0 and 1, got {level}.")
        if level < 0.5:
            # Almost always a significance level passed by mistake, e.g. 0.01
            # meaning a 99% interval.
            warnings.warn(
                f"level is the confidence level, so level={level:g} gives "
                f"very narrow {100 * level:g}% intervals. For {100 * (1 - level):g}% "
                f"intervals, pass level={1 - level:g}.",
                stacklevel=2,
            )
        if self._is_regularized():
            return pd.DataFrame({"estimate": self.coef_}, index=self.X_names)
        standard_errors = self.coef_standard_error_
        frame = pd.DataFrame(
            {"estimate": self.coef_, "std error": standard_errors},
            index=self.X_names,
        )
        test: TestDistribution = self.family.coefficient_test(
            residual_df=self.n - self.p
        )
        frame[test.statistic] = self.coef_ / standard_errors
        frame["p-value"] = self.p_values_
        quantile = float(test.distribution.ppf((1 + level) / 2))
        percent = f"{100 * level:g}%"
        frame[f"lower {percent}"] = self.coef_ - quantile * standard_errors
        frame[f"upper {percent}"] = self.coef_ + quantile * standard_errors
        return frame

    def summary(self) -> None:
        """Print a summary of the model's coefficients; see summary_frame."""
        frame = self.summary_frame()
        # Annotated, as an inferred type would include the lambda's parameter
        # name, which a formatter with a differently named parameter breaks.
        formatters: dict[str, Callable[[float], str]] = {
            column: (lambda v: f"{v:.3f}") for column in frame.columns
        }
        if "p-value" in frame.columns:
            formatters["p-value"] = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
        print(f"{self.family.__class__.__name__} GLM Model Summary.")
        print(frame.to_string(formatters=formatters))

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(family={self.family!r}, alpha={self.alpha!r}, "
            f"standardize={self.standardize!r})"
        )

    def clone(self) -> Self:
        return self.__class__(self.family, self.alpha, self.standardize)

    def is_fit(self) -> bool:
        return self.coef_ is not None

    def _clear_fit_results(self) -> None:
        """Clear final fit state."""
        self.coef_ = None
        self.deviance_ = None
        self.n = None
        self.p = None
        self.information_matrix_ = None
        self.fit_inputs_ = None
        self.fit_diagnostics_ = None

    def _cold_start(
        self,
        X: DesignMatrix,
        y: ResponseVector,
        offset: Offset,
        deviance_weights: DevianceWeights,
    ) -> CoefficientVector:
        """Starting coefficients when none are supplied.

        With an intercept, start from the intercept-only model: its estimate of
        the mean is the weighted mean response, so its intercept is that mean
        on the linear predictor scale, net of the average offset. Without one,
        start from all zero coefficients, where the linear predictor is the
        offset; putting the intercept's value on column 0 would multiply it by
        a predictor, which can overflow the inverse link.

        Parameters
        ----------
        X: array, shape (n_samples, n_features)
            The design matrix.

        y: array, shape (n_samples, )
            The response.

        offset: array or pd.Series, shape (n_samples, )
            The offset on the linear predictor.

        deviance_weights: array, shape (n_samples, )
            Each row's weight on its contribution to the deviance.

        Returns
        -------
        β: array, shape (n_features, )
            The starting coefficients.
        """
        β: CoefficientVector = np.zeros(X.shape[1])
        if not has_intercept_column(X):
            return β
        ȳ = np.average(y, weights=deviance_weights)
        # The intercept-only model fits the same mean, ȳ, for every
        # observation, so its linear predictor is constant.
        μ_null = np.full(X.shape[0], ȳ)
        with np.errstate(divide="ignore"):
            # We just need a scalar, family.link transforms arrays into arrays.
            intercept = self.family.link(μ_null)[0]
        # E.g. an all-zero Poisson or binary response: the intercept-only
        # estimate is infinite, so no finite estimate can exist.
        if not np.isfinite(intercept):
            raise ValueError(NON_FINITE_ESTIMATES_MESSAGE)
        β[0] = intercept - np.average(offset, weights=deviance_weights)
        return β

    def _is_regularized(self) -> bool:
        return self.alpha > 0.0

    def _deviance_gradient(
        self,
        X: DesignMatrix,
        y: ResponseVector,
        η: LinearPredictor,
        μ: MeanVector,
        deviance_weights: DevianceWeights,
    ) -> DevianceGradient:
        """The gradient of half the deviance with respect to the coefficients,
        -Xᵗ (y - μ) dμ / V(μ), deviance weighted. This is -φ times the score,
        the gradient of the log likelihood."""
        working_residuals = (y - μ) * self.family.score_weights(η, μ, deviance_weights)
        return -np.sum(X * working_residuals.reshape(-1, 1), axis=0)

    def _information_matrix(
        self,
        X: DesignMatrix,
        η: LinearPredictor,
        μ: MeanVector,
        deviance_weights: DevianceWeights,
    ) -> InformationMatrix:
        """The expected Hessian of half the deviance, XᵗWX. This is φ times the
        Fisher information. With a canonical link it equals the actual Hessian,
        and Fisher scoring is Newton's method."""
        working_weights = self.family.working_weights(η, μ, deviance_weights)
        information: InformationMatrix = X.T @ (X * working_weights[:, None])
        return information

    def _penalized_coefficients(self, X: DesignMatrix) -> CoefficientMask:
        """Which coefficients are penalized.

        The penalty applies to every coefficient except the intercept, if the
        model has one."""
        penalized_coefficients = np.ones(X.shape[1], dtype=np.bool_)
        if has_intercept_column(X):
            penalized_coefficients[0] = False
        return penalized_coefficients

    def _penalized_deviance(
        self,
        y: ResponseVector,
        μ: MeanVector,
        β: CoefficientVector,
        penalized_coefficients: CoefficientMask,
        deviance_weights: DevianceWeights,
    ) -> Deviance:
        penalty = self.alpha * float(np.sum(β[penalized_coefficients] ** 2))
        return self.family.deviance(y, μ, deviance_weights) + penalty

    def _penalty_gradient(
        self, β: CoefficientVector, penalized_coefficients: CoefficientMask
    ) -> DevianceGradient:
        # Like _deviance_gradient, the gradient of half the penalty.
        penalty_gradient: DevianceGradient = np.where(
            penalized_coefficients, self.alpha * β, 0.0
        )
        return penalty_gradient

    def _add_penalty_hessian(
        self, hessian: InformationMatrix, penalized_coefficients: CoefficientMask
    ) -> DevianceHessian:
        # Like _information_matrix, the Hessian of half the penalty, added to
        # the diagonal in place.
        idxs = np.flatnonzero(penalized_coefficients)
        hessian[idxs, idxs] += self.alpha
        return hessian

    def _X_type_error(self, X: object) -> TypeError:
        if self.X_spec is not None:
            return TypeError(
                f"X must be a DataFrame for a model fit with a formula, "
                f"got a {type(X)}"
            )
        return TypeError(
            f"X must be a numpy array for a model fit without a formula, "
            f"got a {type(X)}"
        )

    def _copy_encoding(self, other: "GLM") -> None:
        """Inject another model's formula, specs and column names, so that this
        model, fit to that model's design matrix, has the same names, and can
        make predictions from data frames."""
        self.formula = other.formula
        self.X_spec, self.y_spec = other.X_spec, other.y_spec
        self.X_names, self.y_name = other.X_names, other.y_name


def relative_decrement(
    gradient: DevianceGradient,
    step: ScoringStep,
    penalized_deviance: Deviance,
) -> float:
    """The squared Newton decrement relative to the penalized deviance, λ²/|F|,
    which decides when Fisher scoring has converged: at the first step where it
    is at most tol.

    Fisher scoring minimizes a quadratic model of the penalized deviance F
    around the current coefficients. With g the gradient of ½F, and H its
    expected Hessian (the Fisher information, up to the dispersion, plus the
    penalty's Hessian), the model is:

        ½F(β - s) ≈ ½F(β) - gᵗs + ½ sᵗHs,

    minimized by the step s = H⁻¹g. That step decreases the quadratic
    approximation of F (twice the model above) by

        λ² = gᵗH⁻¹g = sᵗHs = gᵗs,

    This is the squared Newton decrement [1], the decrease in F that the step
    anticipates. Fitting stops when this predicted decrease is small relative
    to F itself, λ²/|F| ≤ tol, so that tol is unitless.

    Two other views of λ²:

      - The squared length of the step, in the norm defined by H:
        λ² = sᵗHs.
      - The squared length of the gradient, in the norm defined by H⁻¹:
        λ² = gᵗH⁻¹g.

    From this point of view, the stopping criterion is a condition on the size
    of the step, or of the gradient, scaled by how precisely the data and the
    penalty determine the coefficients in each direction.

    Since H is positive definite, λ² is zero exactly when the gradient is, and
    shrinks to zero with it as the fit converges. This justifies the condition
    as a stopping criterion.

    Both norms are invariant under invertible linear changes of coordinates, so
    the rule is too. For example, in an unpenalized fit, rescaling a column of
    the design matrix, or fitting with or without standardization, doesn't
    change when fitting stops, as it would for a rule on the plain Euclidean
    norm of the gradient.

    Parameters
    ----------
    gradient: array, shape (n_features, )
        The gradient of half the penalized deviance, g.

    step: array, shape (n_features, )
        The Fisher scoring step, H⁻¹g, to be subtracted from the
        coefficients.

    penalized_deviance: float
        The penalized deviance F, at the coefficients the gradient was
        computed at.

    Returns
    -------
    relative_decrement: float
        λ²/|F|. It is zero when both are zero (a perfect fit), infinite when F
        is zero but λ² isn't, and NaN when F isn't finite. In the last case NaN
        ≤ tol is always false, so we never trigger convergence.

    References
    ----------
    .. [1] S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge
       University Press, 2004, Section 9.5.1, "The Newton decrement".
    """
    if not np.isfinite(penalized_deviance):
        return float("nan")
    newton_decrement_squared = float(gradient @ step)
    if penalized_deviance == 0.0:
        return 0.0 if newton_decrement_squared == 0.0 else float("inf")
    return newton_decrement_squared / abs(float(penalized_deviance))
