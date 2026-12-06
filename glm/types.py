"""Domain type aliases for generalized linear models.

Shapes are given in terms of n, the number of observations, and p, the number
of coefficients in the model (including the intercept).

Conventions for the shape of an array:

  - n: The number of rows in a training array.
  - p: The number of columns in a training array, also the number of
  coefficients in a model.
  - q: The number of contraint equations in a test of a linear hypothesis.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import formulaic
import numpy as np
import numpy.typing as npt
import pandas as pd

if TYPE_CHECKING:
    from scipy.stats._distn_infrastructure import rv_continuous_frozen

# Model inputs.
type DesignMatrix = npt.NDArray[np.float64]
"""The design matrix X, shape (n, p). Column 0, X[:, 0], is the intercept."""

type DesignFrame = pd.DataFrame
"""A data frame of raw variables, turned into a design matrix by a formula."""

type ModelFormula = str
"""A model formula, e.g. "y ~ x1 + x2"."""

type DesignSpec = formulaic.ModelSpec
"""The learned mapping from a DesignFrame to a DesignMatrix. Captures state fit
on the training data, such as categorical levels and centering constants, so
new data is encoded consistently."""

type ResponseVector = npt.NDArray[np.floating[Any] | np.integer[Any]]
"""The observed response y, shape (n,). May be integer valued, e.g. counts or
binary outcomes."""

type RowSeries = pd.Series
"""A per-row numeric vector given as a pandas Series, such as a column of the
data frame X: y, an offset, or weights. It's only accepted at point of use when
X is a DataFrame, and its index must equal X's, so its values are matched to X's
rows by label."""

type RowVectorName = Literal["y", "offset", "frequency_weights", "precision_weights"]
"""The name of a per-row vector that accompanies X, as its argument is named in
fit, predict and the other public methods. Used in error messages."""

type Offset = npt.NDArray[np.float64]
"""A known term added to the linear predictor, shape (n,)."""

type FrequencyWeights = npt.NDArray[np.float64]
"""How many identical observations each row stands for, shape (n,): the data
have been compressed, and a row with weight 3 is three observations."""

type PrecisionWeights = npt.NDArray[np.float64]
"""How much more precise each row's response is than a single observation's,
shape (n,): Var[y | X] = dispersion * V(μ) / weight. Typical when a response
is an average or proportion over several units, e.g. a proportion of successes
weighted by its number of trials. R's glm calls these prior weights."""

type DevianceWeights = npt.NDArray[np.float64]
"""Each row's weight in a fit, its frequency weight times its precision weight,
shape (n,): the weight on its contribution to the deviance."""

type WorkingWeights = npt.NDArray[np.float64]
"""The weights W of Fisher scoring's weighted least squares step, shape (n,):
W = deviance weight * (dμ/dη)² / V(μ), so that the information matrix is
XᵗWX. Unlike the deviance weights, they depend on the current fit."""

# Penalized fitting.
type AlphaGrid = npt.NDArray[np.float64]
"""Ridge penalty strengths along a regularization path, in decreasing order,
shape (n_alphas,)."""

type InformationEigenvalues = npt.NDArray[np.float64]
"""The eigenvalues of an information matrix, which measure how much the data
say about each of its eigen-directions."""

type EffectiveDegreesOfFreedom = npt.NDArray[np.float64]
"""The effective degrees of freedom of each model along a regularization
path, shape (n_alphas,)."""

type FoldFrequencyWeights = npt.NDArray[np.float64]
"""How many of each row's observations each cross-validation fold holds out,
shape (n_folds, n): each column sums to the row's frequency weight, so a row
standing for several observations can be split across folds."""

type RowIndices = npt.NDArray[np.intp]
"""Positions of a subset of the rows of the data, such as those a
cross-validation fold trains on."""

type FoldWeights = npt.NDArray[np.float64]
"""The total deviance weight held out in each cross-validation fold, shape
(n_folds,)."""

type FoldDeviances = npt.NDArray[np.float64]
"""The held-out deviance per unit of deviance weight, for each
cross-validation fold and penalty strength, shape (n_folds, n_alphas)."""

type CVDeviances = npt.NDArray[np.float64]
"""A cross-validated summary of the held-out deviance per unit of observation
weight, such as its mean or standard error over the folds, at each penalty
strength, shape (n_alphas,)."""

type PathAxis = Literal["log_alpha", "df"]
"""The horizontal axis of a regularization path plot: the penalty strength,
on a log scale, or the effective degrees of freedom."""

type CoefficientScale = Literal["standardized", "original"]
"""The scale on which to plot coefficients: standardized, as the penalty
sees them, or the original scale of the predictors."""

type TermColumns = dict[str, list[str]]
"""The names of the penalized coefficients belonging to each term of a model,
e.g. {"C(g)": ["C(g)[a]", "C(g)[b]"]}, used to plot coefficients in groups."""

type CoefficientMask = npt.NDArray[np.bool_]
"""Which coefficients a penalty applies to, shape (p,): all of them, except
the intercept when the model has one."""

type Standardization = Literal["none", "continuous", "all"]
"""Which design matrix columns to standardize before penalized fitting: none;
continuous columns only, leaving 0/1 indicator columns unscaled; or all
columns, as glmnet does. The intercept is never standardized."""

type ColumnCenters = npt.NDArray[np.float64]
"""The value subtracted from each design matrix column when standardizing,
shape (p,)."""

type ColumnScales = npt.NDArray[np.float64]
"""The value each centered design matrix column is divided by when
standardizing, shape (p,)."""

# Model structure.
type CoefficientVector = npt.NDArray[np.float64]
"""The coefficients β, shape (p,)."""

type LinearPredictor = npt.NDArray[np.float64]
"""The linear predictor η = Xβ + offset, shape (n,)."""

type MeanVector = npt.NDArray[np.float64]
"""The conditional mean μ = E[y | X], shape (n,)."""

type InverseLinkDerivative = npt.NDArray[np.float64]
"""The derivative of the mean with respect to the linear predictor, dμ/dη,
evaluated at each observation, shape (n,)."""

type VarianceVector = npt.NDArray[np.float64]
"""The variance function evaluated at the mean, V(μ), shape (n,)."""

# Inference.
type DevianceGradient = npt.NDArray[np.float64]
"""The gradient of half the (penalized) deviance with respect to β, shape
(p,)."""

type ScoringStep = npt.NDArray[np.float64]
"""A Fisher scoring step, shape (p,): the inverse of the expected Hessian of
half the (penalized) deviance applied to its gradient, H⁻¹g. It is subtracted
from the coefficients, and lives in the same coordinates as them, but is a
change in the coefficients rather than an estimate of them."""

type InformationMatrix = npt.NDArray[np.float64]
"""The information matrix XᵗWX, shape (p, p): the expected Hessian of half the
deviance. This is the Fisher information times the dispersion φ, so the
coefficients' covariance is φ times its inverse."""

type DevianceHessian = npt.NDArray[np.float64]
"""The expected Hessian of half the penalized deviance, shape (p, p): the
information matrix plus the penalty's Hessian, which Fisher scoring inverts to
take a step."""

type CovarianceMatrix = npt.NDArray[np.float64]
"""The estimated covariance matrix of the coefficients, shape (p, p)."""

type StandardErrorVector = npt.NDArray[np.float64]
"""The estimated standard errors of the coefficients, shape (p,)."""

type PValueVector = npt.NDArray[np.float64]
"""P-values for the hypotheses that each coefficient is zero, shape (p,)."""

type ReferenceDistribution = "rv_continuous_frozen"
"""The distribution of a coefficient's test statistic under the hypothesis
that the coefficient is zero: a frozen scipy.stats distribution."""

type ReferenceDistributionName = str
"""The string name of the statistic distriubtion of a hypothesis test."""

type TestStatisticName = Literal["z", "t", "W", "W/q"]
"""The string name of a test statistic."""

type CoefficientSummary = pd.DataFrame
"""A table of a fit model's coefficients, one row per coefficient: their
estimates, standard errors, test statistics, p-values, and confidence
intervals."""

type UnitDeviances = npt.NDArray[np.float64]
"""Each observation's contribution to the deviance, shape (n,)."""

# Residuals.
type ResidualKind = Literal["response", "pearson", "deviance", "working", "quantile"]
"""The scale on which to measure each row's departure from the fit: y - μ in
the response's units; scaled by its standard deviation (Pearson); its signed
share of the deviance; on the linear predictor's scale (working); or the normal
quantile of its probability under the fit (randomized quantile)."""

type ResidualVector = npt.NDArray[np.float64]
"""A residual for each row of the data, shape (n,)."""

type LeverageVector = npt.NDArray[np.float64]
"""The leverage of a single observation at each row of the training data, the
diagonal of the hat matrix, shape (n,). A row with frequency weight f stands for
f observations, each with this leverage."""

type CooksDistances = npt.NDArray[np.float64]
"""Cook's distance for a single observation at each row of the training data,
shape (n,): how far the fit's coefficients move when it is left out, in the
metric of their covariance."""

type Deviance = float
"""A (possibly penalized) deviance."""

# Fit diagnostics.
type DeviancePath = npt.NDArray[np.float64]
"""The penalized deviance at each Fisher scoring iterate, starting point first,
shape (n_iter + 1,)."""

type CoefficientPath = npt.NDArray[np.float64]
"""The coefficients at each Fisher scoring iterate, on the original scale,
starting point first, shape (n_iter + 1, p)."""

type RelativeDecrements = npt.NDArray[np.float64]
"""The squared Newton decrement at each Fisher scoring step, relative to the
penalized deviance, λ²/|F|; a fit converges at the first step where it is at most
tol, shape (n_iter,)."""

# Hypothesis test specification.
type ConstraintMatrix = npt.NDArray[np.float64]
"""The left hand side of a linear constraint equation Cβ = c, shape (q, p)."""

type ConstraintValues = npt.NDArray[np.float64]
"""The right hand side of a linear constraint equation Cβ = c, shape (q,)."""

type NestingMatrix = npt.NDArray[np.float64]
"""Expresses the nesting of one null model within another parent model. If  X₀
is the design of the null model, and X the design of the parent, than the matrix
A with X₀ = X A. For example, if X₀ simply drops some columns, than each column
of A is all zeros except for a single one. Shape (p, p₀)."""

type ConstraintFormula = str
"""A fomrula describing the linear constraint in a hypothesis test. For example
x1 = 0 is the standard test a true coefficient is zero, x1 - x2 is a
contrast."""

# Simulation.
type CategoricalLevels = int | Sequence[float] | Sequence[str] | Mapping[str, float]
"""The levels of a simulated categorical variable: their number, each equally
likely; each level's probability; their names, each equally likely; or each
named level's probability. The first level is the reference level."""

type SimulatedResponses = npt.NDArray[np.float64]
"""Responses simulated from a fit model, shape (n_sim, n). Each row is one
simulated response vector, so iterating yields one replicate at a time."""

type CoefficientTable = pd.DataFrame
"""Coefficient estimates from several fit models, such as bootstrap
replicates: one row per model, and one column per coefficient, named by the
models' X_names."""
