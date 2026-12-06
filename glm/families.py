"""Exponential families for GLMs"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import numpy.typing as npt
import scipy.stats as sts
from scipy.special import expit, rel_entr

if TYPE_CHECKING:
    from scipy.stats._distn_infrastructure import (
        rv_continuous_frozen,
        rv_discrete_frozen,
    )

from glm.types import (
    Deviance,
    InverseLinkDerivative,
    LinearPredictor,
    MeanVector,
    ResidualVector,
    ResponseVector,
    DevianceWeights,
    PrecisionWeights,
    WorkingWeights,
    UnitDeviances,
    VarianceVector,
    ReferenceDistribution,
    ReferenceDistributionName,
    TestStatisticName,
)


@dataclass(frozen=True)
class TestDistribution:
    """The reference distribution for a test of linear hypothesis. Encapsulates
    the test statistic's name, the reference distribution's name, and its
    distribution under the linear hypothesis.

    This is placed here, instead of hypothesis.py, to avoid circular importing.
    """

    statistic: TestStatisticName
    name: ReferenceDistributionName
    distribution: ReferenceDistribution


class ExponentialFamily(ABC):
    """An exponential family is a one or two parameter family of probability
    distributions with a flexible parametric form that covers many common named
    families of distributions. For example, the Gaussian, Bernoulli, and Gamma
    families of distributions are exponential families.

    A Generalized Linear Model assumes the conditional distribution y | X of the
    response given the features is an exponential family, with the parameters of
    said family modeled as a function of the features X.

    An ExponentialFamily object must implement the methods below and define one
    attribute.

    Methods
    -------
    link:
        The link function, mapping the conditional mean μ = E[y | X] to the
        linear predictor η = X @ β.

    inv_link:
        The inverse link function.

    d_inv_link:
        The derivative of the inverse link function: dμ/dη.

    variance:
        The variance function linking the mean to the variance of the
        distribution.

    unit_deviance:
        Each observation's contribution to the deviance: twice the difference
        between the log-likelihoods of a saturated model, fitting every
        observation exactly, and the model, for that observation.

    deviance:
        The (optionally weighted) sum of the unit deviances, a measure of the
        model's fit. Implemented once, here, from unit_deviance.

    working_weights:
        The diagonal weight matrix W of the information matrix XᵗWX. Implemented
        here as:
            W = weight * (dμ/dη)² / V(μ)
        canonical link families should override it using the algebraic
        cancellation from dμ/dη = V:
            W = weight * dμ/dη
        This form avoids 0/0 when μ reaches a boundary.

    score_weights:
        The factor multiplying y - μ in the score (gradient of the
        log-likelihood, so up to proportionality, the gradient of the deviance):
            w = weight * (dμ/dη) / V(μ)
        canonical link families should override it using the algebraic
        cancellation from dμ/dη = V:
            w = weight
        This form avoids 0/0 when μ reaches a boundary.

    coefficient_test:
        The reference distribution for testing that a coefficient is zero:
        Student's t if the dispersion is estimated, the standard normal if
        not.

    sample:
        A sampler from the conditional distribution of the response. With
        precision weights w, each response is the average of w draws, with
        variance: dispersion * V(μ) / w. E.g. a proportion of successes in w
        trials. Discrete families need whole-number weights for this to make
        sense. Pass a numpy Generator as rng to make draws reproducible; without
        one, draws come from numpy's global random state, so np.random.seed
        controls them.

    quantile_residuals:
        Randomized quantile residuals: each response's probability under its
        fit distribution, mapped to the standard normal scale. Optional: the
        default raises, as a family that specifies only a mean and variance,
        such as QuasiPoisson, has no distribution function to compute them
        from.

    Attributes
    ----------
    has_dispersion:
        Whether the family has a dispersion parameter that must be estimated.
    """

    has_dispersion: ClassVar[bool]

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def coefficient_test(self, residual_df: float) -> TestDistribution:
        """The reference distribution of a coefficient's Wald test statistic for
        a non-zero single coefficient.  The test statistic is estimate /
        standard error.

        A family with an estimated dispersion uses Student's t distribution with
        the residual degrees of freedom, n - p, accounting for the uncertainty
        in the dispersion estimate. For the Gaussian family this is exact; for
        others it's the standard approximation. A family with a fixed dispersion
        uses the standard normal: its statistics are asymptotically normal, and
        nothing extra was estimated. This is the convention of R's summary.glm.

        This *is* a special case of joint test with a single constraint, but we
        choose to keep it seperate since it is common and conventional.

        Parameters
        ----------
        residual_df: float
            The residual degrees of freedom. Used in the case where dispersion
            is estimated, becomes the parameter of the null t distribution.

        Returns
        -------
        distribution: TestDistribution
            Assumed distribution of test staistic under the null hypothesis.
        """
        if self.has_dispersion:
            return TestDistribution("t", "t", sts.t(df=residual_df))
        return TestDistribution("z", "gaussian", sts.norm())

    def joint_test(self, q: int, residual_dof: float) -> TestDistribution:
        """The reference distribution of a test of a linear hypothesis, i.e. a
        null hypothesis of the shape Cβ = c.

        A family with an estimated dispersion uses the F distribution with the
        numerator degrees of freedom q (the count of linearly independent
        constraints), and denominator degrees of freedom n - p. A family with no
        dispersion uses the χ² distribution with q degrees of freedom.

        Parameters
        ----------
        q: int
            Count of linearly independent constraints.

        residual_df: float
            The residual degrees of freedom. Used in the case where dispersion
            is estimated, becomes the dof parameter for the denominator of F.

        Returns
        -------
        distribution: TestDistribution
            Assumed distribution of test staistic under the null hypothesis.
        """
        if self.has_dispersion:
            return TestDistribution(
                "W/q", f"F({q}, {residual_dof:g})", sts.f(dfn=q, dfd=residual_dof)
            )
        return TestDistribution("W", f"χ²({q})", sts.chi2(df=q))

    def joint_test_statistic(self, T: float, q: int) -> float:
        """
        Given the χ² test statistic T (χ²(q) distributed under the null when the
        dispersion is known), and the count q of linearly independent
        constraints, return the appropriate statistic to pass into the null
        distribution.

        Parameters
        ----------
        T: float
            Test statistic.

        q: int
            Count of linearly independent constraints.

        Returns
        -------
        statistic: float
            Test statistic.
        """
        if self.has_dispersion:
            return T / q
        return T

    def deviance(
        self,
        y: ResponseVector,
        mu: MeanVector,
        weights: DevianceWeights | None = None,
    ) -> Deviance:
        """The sum of the unit deviances, each multiplied by its weight, if
        weights are given: each row's frequency weight times its precision
        weight."""
        unit_deviances = self.unit_deviance(y, mu)
        if weights is not None:
            unit_deviances = weights * unit_deviances
        return float(np.sum(unit_deviances))

    def working_weights(
        self,
        eta: LinearPredictor,
        mu: MeanVector,
        weights: DevianceWeights,
    ) -> WorkingWeights:
        """The diagonal weight matrix W of the information matrix XᵗWX.
        Implemented here as:

            W = weight * (dμ/dη)² / V(μ)

        canonical link families should override this method using the algebraic
        cancellation following from dμ/dη = V:

            W = weight * dμ/dη

        This form avoids 0/0 when μ reaches a boundary.

        These weight each row's contribution to the expected second derivative
        of half the deviance, so the `weight` above are the row's deviance
        weights. They are also the weights of Fisher scoring's weighted least
        squares step.

        Parameters
        ----------
        eta: array, shape (n_samples, )
            The linear predictor η.

        mu: array, shape (n_samples, )
            The means μ, the inverse link of η.

        weights: array, shape (n_samples, )
            Each row's weight on its contribution to the deviance: its
            frequency weight times its precision weight.
        """
        working_weights: WorkingWeights = (
            weights * self.d_inv_link(eta, mu) ** 2 / self.variance(mu)
        )
        return working_weights

    def score_weights(
        self,
        eta: LinearPredictor,
        mu: MeanVector,
        weights: DevianceWeights,
    ) -> WorkingWeights:
        """
        The factor w multiplying y - μ in the score (gradient of the
        log-likelihood, so up to proportionality, the gradient of the deviance):

            w = weight * (dμ/dη) / V(μ)

        canonical link families should override it using the algebraic
        cancellation following from dμ/dη = V:

            w = weight

        This form avoids 0/0 when μ reaches a boundary.

        Parameters
        ----------
        eta: array, shape (n_samples, )
            The linear predictor η.

        mu: array, shape (n_samples, )
            The means μ, the inverse link of η.

        weights: array, shape (n_samples, )
            Each row's weight on its contribution to the deviance: its
            frequency weight times its precision weight.
        """
        score_weights: WorkingWeights = (
            weights * self.d_inv_link(eta, mu) / self.variance(mu)
        )
        return score_weights

    def quantile_residuals(
        self,
        y: ResponseVector,
        mu: MeanVector,
        dispersion: float,
        precision_weights: PrecisionWeights | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResidualVector:
        """Randomized quantile residuals [1]: each response's probability
        under its fit distribution F, mapped to the standard normal scale.

        For a continuous response, the residual is Φ⁻¹(F(y)), where Φ is the
        standard normal distribution function. If the model is right, F(y) is
        uniform, so the residual is exactly standard normal, whatever the
        family.

        A discrete response has gaps between its values, so F(y) is not
        uniform. Instead, the residual is Φ⁻¹(u), where u is drawn uniformly
        from F(y⁻) to F(y), between the probabilities of a response below y and
        of a response at most y. Spreading each response over its probability
        mass makes u exactly uniform, so the residuals are exactly standard
        normal when the model is right. This removes the stripes that other
        residuals of a Poisson or Bernoulli model form in plots, one for each
        value of y. As the residuals are random, look at more than one draw
        before reading much into a single point.

        Parameters
        ----------
        y: array, shape (n_samples, )
            The response.

        mu: array, shape (n_samples, )
            The fit means.

        dispersion: float
            The dispersion φ, the fit model's dispersion_. It is 1 for families
            without one.

        precision_weights: array, shape (n_samples, )
            How much more precise each response is than a single observation's,
            as in sample: each response is the average of that many draws,
            with variance dispersion * V(μ) / w. Discrete families need them to
            be whole numbers, e.g. the trials behind a proportion of successes.

        rng: numpy Generator
            The source of the uniform draws for discrete families, as in
            sample.

        Returns
        -------
        residuals: array, shape (n_samples, )
            The quantile residuals.

        References
        ----------
        .. [1] P. K. Dunn and G. K. Smyth, "Randomized Quantile Residuals",
           Journal of Computational and Graphical Statistics, 5(3), 1996,
           pp. 236-244.
        """
        raise NotImplementedError(
            f"{self!r} doesn't define a distribution function, which quantile "
            "residuals need. Quasi-likelihood families, such as QuasiPoisson, "
            "specify only a mean and variance, not a distribution."
        )

    @abstractmethod
    def link(self, mu: MeanVector) -> LinearPredictor:
        pass

    @abstractmethod
    def inv_link(self, eta: LinearPredictor) -> MeanVector:
        pass

    @abstractmethod
    def d_inv_link(self, eta: LinearPredictor, mu: MeanVector) -> InverseLinkDerivative:
        pass

    @abstractmethod
    def variance(self, mu: MeanVector) -> VarianceVector:
        pass

    @abstractmethod
    def unit_deviance(self, y: ResponseVector, mu: MeanVector) -> UnitDeviances:
        pass

    @abstractmethod
    def sample(
        self,
        mu: MeanVector,
        dispersion: float,
        precision_weights: PrecisionWeights | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResponseVector:
        pass


class Gaussian(ExponentialFamily):
    """A Gaussian exponential family, used to fit a classical linear model.

    The GLM fit with this family has the following structure equation:

        y | X ~ Gaussian(μ = X @ β, σ² = dispersion)

    Here, the variance σ² is a nuisance parameter.
    """

    has_dispersion = True

    def link(self, mu: MeanVector) -> LinearPredictor:
        return mu

    def inv_link(self, eta: LinearPredictor) -> MeanVector:
        return eta

    def d_inv_link(self, eta: LinearPredictor, mu: MeanVector) -> InverseLinkDerivative:
        return np.ones(shape=eta.shape)

    def variance(self, mu: MeanVector) -> VarianceVector:
        return np.ones(shape=mu.shape)

    def unit_deviance(self, y: ResponseVector, mu: MeanVector) -> UnitDeviances:
        unit_deviances: UnitDeviances = (y - mu) ** 2
        return unit_deviances

    def sample(
        self,
        mu: MeanVector,
        dispersion: float,
        precision_weights: PrecisionWeights | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResponseVector:
        weights = 1.0 if precision_weights is None else precision_weights
        return _generator(rng).normal(mu, np.sqrt(dispersion / weights))

    def quantile_residuals(
        self,
        y: ResponseVector,
        mu: MeanVector,
        dispersion: float,
        precision_weights: PrecisionWeights | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResidualVector:
        # Φ⁻¹(F(y)) undoes the normal distribution function exactly, leaving
        # the response's standardized distance from its mean, with no
        # randomness.
        weights = 1.0 if precision_weights is None else precision_weights
        residuals: ResidualVector = (y - mu) * np.sqrt(weights / dispersion)
        return residuals


class Bernoulli(ExponentialFamily):
    """A Bernoulli exponential family, used to fit a classical logistic model.

    The GLM fit with this family has the following structure equation:

        y | X ~ Bernoulli(p = 1 / (1 + exp(-X @ β)))
    """

    has_dispersion = False

    def link(self, mu: MeanVector) -> LinearPredictor:
        return np.log(mu / (1 - mu))

    def inv_link(self, eta: LinearPredictor) -> MeanVector:
        return np.asarray(expit(eta), dtype=np.float64)

    def d_inv_link(self, eta: LinearPredictor, mu: MeanVector) -> InverseLinkDerivative:
        return mu * (1 - mu)

    def variance(self, mu: MeanVector) -> VarianceVector:
        return mu * (1 - mu)

    def working_weights(
        self,
        eta: LinearPredictor,
        mu: MeanVector,
        weights: DevianceWeights,
    ) -> WorkingWeights:
        working_weights: WorkingWeights = weights * mu * (1 - mu)
        return working_weights

    def score_weights(
        self,
        eta: LinearPredictor,
        mu: MeanVector,
        weights: DevianceWeights,
    ) -> WorkingWeights:
        return weights

    def unit_deviance(self, y: ResponseVector, mu: MeanVector) -> UnitDeviances:
        # The binomial unit deviance, so that a response may also be a
        # proportion of successes, weighted by its number of trials (i.e.
        # binomial data). rel_entr(y, mu) evaluates y log(y / mu) with
        # 0 log(0 / mu) = 0 even when mu = 0, avoiding 0/0 at the boundaries.
        # For a 0/1 response, the y log(y) terms are always 0, leaving:
        #     -2 (y log(mu) + (1 - y) log(1 - mu))
        # which is maybe more familiar in ML tradition as twice the log loss
        # (binary cross-entropy).
        unit_deviances: UnitDeviances = np.asarray(
            2 * (rel_entr(y, mu) + rel_entr(1 - y, 1 - mu)),
            dtype=np.float64,
        )
        return unit_deviances

    def sample(
        self,
        mu: MeanVector,
        dispersion: float,
        precision_weights: PrecisionWeights | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResponseVector:
        if precision_weights is None:
            return _generator(rng).binomial(1, mu)
        # The proportion of successes in w trials.
        trials = _are_whole_numbers(precision_weights, self)
        return _generator(rng).binomial(trials, mu) / trials

    def quantile_residuals(
        self,
        y: ResponseVector,
        mu: MeanVector,
        dispersion: float,
        precision_weights: PrecisionWeights | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResidualVector:
        # Each response is a proportion of successes in w trials (one, without
        # precision weights), so their count is binomial.
        trials = (
            np.ones(y.shape, dtype=np.int64)
            if precision_weights is None
            else _are_whole_numbers(
                precision_weights, self, "for quantile residuals of"
            )
        )
        successes = _whole_number_totals(
            y,
            trials,
            "Each response must be 0 or 1, or a proportion of successes with its "
            "number of trials as its precision weight, so that y times the "
            "precision weights are whole numbers of successes.",
        )
        return _discrete_quantile_residuals(sts.binom(trials, mu), successes, rng)


class QuasiPoisson(ExponentialFamily):
    """A QuasiPoisson exponential family, used to fit a possibly overdispersed
    Poisson regression.

    The GLM fit with this family has the following structure equation:

        y | X ~ Poisson(μ = exp(X @ β))

    The parameter esimtates of this model are the same as a Poisson model, but
    a dispersion parameter is estimated, allowing for possibly larger standards
    errors when overdispersion is present.
    """

    has_dispersion = True

    def link(self, mu: MeanVector) -> LinearPredictor:
        return np.log(mu)

    def inv_link(self, eta: LinearPredictor) -> MeanVector:
        return np.exp(eta)

    def d_inv_link(self, eta: LinearPredictor, mu: MeanVector) -> InverseLinkDerivative:
        return mu

    def variance(self, mu: MeanVector) -> VarianceVector:
        return mu

    def working_weights(
        self,
        eta: LinearPredictor,
        mu: MeanVector,
        weights: DevianceWeights,
    ) -> WorkingWeights:
        working_weights: WorkingWeights = weights * mu
        return working_weights

    def score_weights(
        self,
        eta: LinearPredictor,
        mu: MeanVector,
        weights: DevianceWeights,
    ) -> WorkingWeights:
        return weights

    def unit_deviance(self, y: ResponseVector, mu: MeanVector) -> UnitDeviances:
        # rel_entr evaluates y log(y / mu) with 0 log(0 / mu) = 0 even when
        # mu = 0, avoiding 0/0 when a count and mean are both zero.
        unit_deviances: UnitDeviances = np.asarray(
            2 * (rel_entr(y, mu) - (y - mu)),
            dtype=np.float64,
        )
        return unit_deviances

    def sample(
        self,
        mu: MeanVector,
        dispersion: float,
        precision_weights: PrecisionWeights | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResponseVector:
        if precision_weights is None:
            return _generator(rng).poisson(mu)
        # The average of w counts: their total is Poisson, with mean w * mu.
        counts = _are_whole_numbers(precision_weights, self)
        return _generator(rng).poisson(counts * mu) / counts


class Poisson(QuasiPoisson):
    """A Poisson exponential family, used to fit a Poisson regression.

    The GLM fit with this family has the following structure equation:

        y | X ~ Poisson(μ = exp(X @ β))

    The Poisson model does not estimate a dispersion parameter; if
    overdispersion is present, the standard errors estimated in this model may
    be too small. If this is the case, consider fitting a QuasiPoisson model.
    """

    has_dispersion = False

    def quantile_residuals(
        self,
        y: ResponseVector,
        mu: MeanVector,
        dispersion: float,
        precision_weights: PrecisionWeights | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResidualVector:
        # Each response is the average of w counts (one, without precision
        # weights), so their total is Poisson, with mean w * mu.
        counts = (
            np.ones(y.shape, dtype=np.int64)
            if precision_weights is None
            else _are_whole_numbers(
                precision_weights, self, "for quantile residuals of"
            )
        )
        totals = _whole_number_totals(
            y,
            counts,
            "Each response must be a count, or an average of counts with their "
            "number as its precision weight, so that y times the precision "
            "weights are whole numbers.",
        )
        return _discrete_quantile_residuals(sts.poisson(counts * mu), totals, rng)


class Gamma(ExponentialFamily):
    """A Gamma exponential family.

    The GLM fit with this family has the following structure equation:

        y | X ~ Gamma(shape = 1 / dispersion, scale = exp(X @ β) * dispersion)

    so that E[y | X] = exp(X @ β) and Var[y | X] = dispersion * E[y | X]**2.

    Note: In this family we use the logarithmic link function, instead of the
    reciprocal link function. Although the reciprocal is the canonical link,
    the logarithmic link is more commonly used in Gamma regression.
    """

    has_dispersion = True

    def link(self, mu: MeanVector) -> LinearPredictor:
        return np.log(mu)

    def inv_link(self, eta: LinearPredictor) -> MeanVector:
        return np.exp(eta)

    def d_inv_link(self, eta: LinearPredictor, mu: MeanVector) -> InverseLinkDerivative:
        return mu

    def variance(self, mu: MeanVector) -> VarianceVector:
        return mu * mu

    def unit_deviance(self, y: ResponseVector, mu: MeanVector) -> UnitDeviances:
        unit_deviances: UnitDeviances = 2 * ((y - mu) / mu - np.log(y / mu))
        return unit_deviances

    def sample(
        self,
        mu: MeanVector,
        dispersion: float,
        precision_weights: PrecisionWeights | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResponseVector:
        # The shape is dimensionless and sets the coefficient of variation,
        # CV**2 = 1 / shape = dispersion. The scale carries the units of y.
        shape: float | PrecisionWeights = 1 / dispersion
        scale = mu * dispersion
        # The average of w draws: its shape is w times as large, and its scale
        # w times smaller, keeping the mean, with a w times smaller variance.
        if precision_weights is not None:
            shape, scale = shape * precision_weights, scale / precision_weights
        return _generator(rng).gamma(shape=shape, scale=scale)

    def quantile_residuals(
        self,
        y: ResponseVector,
        mu: MeanVector,
        dispersion: float,
        precision_weights: PrecisionWeights | None = None,
        rng: np.random.Generator | None = None,
    ) -> ResidualVector:
        # The shape and scale of each response's distribution, as in sample.
        shape: float | PrecisionWeights = 1 / dispersion
        scale = mu * dispersion
        if precision_weights is not None:
            shape, scale = shape * precision_weights, scale / precision_weights
        return _continuous_quantile_residuals(sts.gamma(a=shape, scale=scale), y)


class Exponential(Gamma):
    """An Exponential distribution exponential family.

    The GLM fit with this family has the following structure equation:

        y | X ~ Exponential(scale = exp(X @ β))

    The only difference between this family and the Gamma family is that the
    dispersion is fixed at 1.0.
    """

    has_dispersion = False


def _are_whole_numbers(
    precision_weights: PrecisionWeights,
    family: ExponentialFamily,
    purpose: str = "to sample from",
) -> npt.NDArray[np.int64]:
    """Precision weights as counts of draws to be averaged, which a discrete
    family needs to be whole numbers. purpose completes the error message,
    e.g. "precision_weights must be whole numbers to sample from Poisson()"."""
    if not np.all(precision_weights == np.round(precision_weights)):
        raise ValueError(
            f"precision_weights must be whole numbers {purpose} {family!r}, "
            "as each response is the average of that many draws."
        )
    return precision_weights.astype(np.int64)


def _whole_number_totals(
    y: ResponseVector, counts: npt.NDArray[np.int64], requirement: str
) -> npt.NDArray[np.int64]:
    """The totals behind responses that are averages over counts of draws, e.g.
    the successes behind proportions of successes in counts of trials. Rounds
    away the floating point error in y = total / count, and raises with the
    requirement if a total isn't a whole number."""
    totals = y * counts
    rounded = np.round(totals)
    if not np.allclose(totals, rounded, rtol=1e-9, atol=1e-9):
        raise ValueError(requirement)
    return rounded.astype(np.int64)


def _continuous_quantile_residuals(
    distribution: "rv_continuous_frozen", y: ResponseVector
) -> ResidualVector:
    """Φ⁻¹(F(y)) for each response's continuous distribution function F.

    Each residual is computed from whichever tail is smaller, Φ⁻¹(F(y)) or
    -Φ⁻¹(1 - F(y)), so that far tails keep their precision: F(y) rounds to
    exactly 1 for a response only nine standard deviations above its mean,
    while 1 - F(y) is still representable.
    """
    below, above = distribution.cdf(y), distribution.sf(y)
    return np.asarray(
        np.where(below < above, sts.norm.ppf(below), sts.norm.isf(above)),
        dtype=np.float64,
    )


def _discrete_quantile_residuals(
    distribution: "rv_discrete_frozen",
    k: npt.NDArray[np.int64],
    rng: np.random.Generator | None,
) -> ResidualVector:
    """Φ⁻¹(u), with u drawn uniformly between F(k - 1) and F(k), for each
    whole number response k's discrete distribution function F.

    As for continuous responses, each residual is computed from the smaller
    tail: 1 - u is drawn alongside u, from the same uniform, between the
    survival probabilities P(K > k) and P(K ≥ k).
    """
    below, at_most = distribution.cdf(k - 1), distribution.cdf(k)
    above, at_least = distribution.sf(k), distribution.sf(k - 1)
    v = _generator(rng).uniform(size=k.shape)
    u = below + v * (at_most - below)
    one_minus_u = at_least - v * (at_least - above)
    return np.asarray(
        np.where(u < one_minus_u, sts.norm.ppf(u), sts.norm.isf(one_minus_u)),
        dtype=np.float64,
    )


def _generator(rng: np.random.Generator | None) -> np.random.Generator:
    """The generator to draw samples with. Without one, seed a new generator
    from numpy's global random state, so that np.random.seed still makes the
    draws reproducible."""
    if rng is not None:
        return rng
    return np.random.default_rng(np.random.randint(np.iinfo(np.int64).max))
