"""This module encapsulates various hypothesis tests associated with generalized
linear models.
"""

from __future__ import annotations
from bisect import bisect_left
from collections.abc import Iterator, Mapping
from typing import cast, TYPE_CHECKING
import numpy as np
import scipy.linalg as linalg

import warnings
from typing import Self
from dataclasses import dataclass
from formulaic.parser.algos.tokenize import tokenize
from formulaic.parser.types import Term, Token
from formulaic.utils.code import format_expr
from formulaic.utils.constraints import LinearConstraints

from glm.families import TestDistribution
from glm.types import (
    DesignFrame,
    ConstraintMatrix,
    ConstraintValues,
    ConstraintFormula,
    ModelFormula,
    DesignMatrix,
    CoefficientVector,
)
from glm.utils import check_constraint_formula, hash_array
from glm.encoding import encode_design, learn_formula

if TYPE_CHECKING:
    from glm.glm import GLM


@dataclass(frozen=True, eq=False)
class ConstraintEquation:
    """Encapsulates a linear constraint equation Cβ = c, and provides various
    methods to construct one.
    """

    C: ConstraintMatrix
    c: ConstraintValues
    description: str

    def __post_init__(self) -> None:
        C, c = self.C, self.c
        if C.ndim != 2:
            raise ValueError(f"C is not a matrix, its shape is {C.shape}.")
        if c.ndim != 1:
            raise ValueError(f"c is not a vector, its shape is {c.shape}.")
        if C.shape[0] != c.shape[0]:
            raise ValueError(
                f"Arrays are unaligned with C shape {C.shape} and c shape {c.shape}."
            )
        if not np.isfinite(C).all():
            raise ValueError(f"Constraint matrix C is not finite.")
        if not np.isfinite(c).all():
            raise ValueError(f"Constraint values c is not finite.")
        rC = np.linalg.matrix_rank(C)
        if rC != C.shape[0]:
            raise ValueError(
                f"Constraint matrix C is not full rank, rank = {rC}."
                " A constraint may be repeated."
            )

    def __repr__(self) -> str:
        return f"ConstraintEquation({self.description})"

    @classmethod
    def from_arrays(cls, C: ConstraintMatrix, c: ConstraintValues | None) -> Self:
        """Construct a ConstraintEquation from explicit left and right hand
        sides.

        Parameters
        ----------
        C: ConstraintMatrix
            Left hand side, matrix of shape (q, p).

        c: ConstraintValues
            Right hand side, vector of shape (q,). Defaults to zero.
        """
        if c is None:
            c = np.zeros(C.shape[0])
        return cls(C, c, f"Cβ = c, C of shape {C.shape}")

    @classmethod
    def from_constraint_formula(cls, formula: ConstraintFormula, model: GLM) -> Self:
        """Construct a ConstraintEquation from a formula listing explicit
        constraint equations on a model's coefficients.

        Valid examples:
            from_constraint_formula('x1 = x2, x2 = x3', model)
            from_constraint_formula('x1 = 0, x2 = 0', model)
            from_constraint_formula('x1, x2', model)
            from_constraint_formula('C(x)[T.a] = 0', model)
            from_constraint_formula('cs(x, df=3)[1] = 0', model)

        For a model fit with a formula, a term of the model that stands for
        other coefficients, such as a categorical variable or a spline, may
        stand alone in a constraint, set to zero, to say that all of its
        coefficients are zero:
            from_constraint_formula('C(x) = 0', model)
            from_constraint_formula('C(x)', model)
            from_constraint_formula('cs(x, df=3) = 0, x2 = 0', model)

        An interaction term must be quoted with backticks, as in
        '`C(x):x2` = 0'. Testing a term that is part of an interaction the
        model keeps, such as testing C(x) = 0 when the model has C(x):x2, warns:
        that hypothesis depends on how the variables are coded.

        Invalid examples:
            from_constraint_formula('x1 = x2 = x3', model)
            from_constraint_formula('x1 = x2 = 0', model)
            from_constraint_formula('C(x) = 1', model)
            from_constraint_formula('C(x) + x1 = 0', model)

        Parameters
        ----------
        formula: ConstraintFormula
            Formula listing the linear constraints.

        model: GLM
            The fit model whose coefficients are being constrained. Its
            coefficient names, and its formula's terms (if it has any), may
            appear in the constraint formula.
        """
        if model.X_names is None:
            raise ValueError("Constraint formulas require a fit model.")
        names = model.X_names
        check_constraint_formula(formula)
        expanded = _expand_terms(formula, model)
        # formulaic raises a bare KeyError for a name that isn't one of
        # variable_names: LinearConstraintParser.get_matrix looks each name up
        # in a dict from the names to their unit vectors (formulaic 1.2.2,
        # formulaic/utils/constraints.py). We re-raise it with the model's
        # coefficient and term names.
        try:
            lc = LinearConstraints.from_spec(expanded, variable_names=names)
        except KeyError as e:
            terms = list(_ExpandableTerms(model))
            listed_terms = (
                f" Its terms that stand for other coefficients are {terms}."
                if terms
                else ""
            )
            raise ValueError(
                f"Constraint formula {formula!r} names {e.args[0]!r}, which is"
                f" not a coefficient of the model. The coefficients are {names}."
                + listed_terms
            ) from e
        return cls(lc.constraint_matrix, lc.constraint_values, formula)

    @classmethod
    def from_null_model_formula(
        cls, model: GLM, formula: ModelFormula, X: DesignFrame, tol: float = 1e-6
    ) -> Self:
        """Construct a ConstraintEquation from a formula specifying a null model
        nested within a full model.

        For example:
            model = GLM(family=Gaussian()).fit(X, formula='y ~ x1 + x2 + x3')
            ConstraintEquation.from_null_model_formula(model, 'y ~ x1', X)

        In the example, the null hypothesis being asserted is equivalent to:
            ConstraintEquation.from_constraint_formula('x2 = 0, x3 = 0', model)

        but more sophisticated uses are possible, for example:
            model = GLM(family=Gaussian()).fit(
                X, formula='y ~ cs(x, df=3, constraints="center")'
            )
            ConstraintEquation.from_null_model_formula(model, 'y ~ x', X)

        asserts the null that the effect of x on y is linear. This still works
        because the models are *nested*: there is a linear mapping A from the
        parameter space of the null model into the parameter space of the
        full model that preserves model predictions. For example: linear
        functions are within the span of cubic spline basis functions, there is
        a choice of spline parameters that give every possible linear function.

        This method constructs the constraint matrix C by first constructing the
        mapping A by least squares, c is always zero. The constraint equations
        then span the null space of Aᵗ.

        It is important to note that constructing C from the null model
        specification requires learning the design matrix of the null model, so
        this method requires the training frame for the full model. This
        training frame must result in the exact same design matrix for the full
        model, else this method raises.

        We require the model formula to be complete with a left hand and right
        hand side, so `~ x1` is not allowed.

        Parameters
        ----------
        model: GLM
            The full model, within which the null model is nested.

        formula: ModelFormula
            Formula specification for the null model.

        X: DesignFrame
            The design frame used to train the full model. This will raise if
            the exact same training data is not recovered, checked with a hash.

        tol: float
            Tolerance for the relative residuals used when testing if the
            designs are nested.
        """
        if model.X_spec is None:
            raise ValueError(
                f"The full model is required to be fit using a model formula."
            )
        X_full = encode_design(model.X_spec, X)
        if (
            model.fit_inputs_ is not None
            and hash_array(X_full) != model.fit_inputs_.X_hash
        ):
            raise ValueError(
                "Design matrix for full model differs from the training design."
                " The X passed in here should be *exactly* that on which the"
                " model was trained.\n"
                f"Training hash: {model.fit_inputs_.X_hash}\n"
                f"X hash: {hash_array(X_full)}"
            )
        X_null = cast(
            DesignMatrix, np.asarray(learn_formula(formula, X, penalized=False).rhs)
        )
        A, _, rank, _ = np.linalg.lstsq(X_full, X_null)
        residuals = X_full @ A - X_null
        is_nested = all(
            np.linalg.norm(residuals, axis=0) <= tol * np.linalg.norm(X_null, axis=0)
        )
        # TODO: Is it worth providing an example vector that is not
        # representable?
        if not is_nested:
            raise ValueError("Full and null models are not nested.")
        if np.linalg.matrix_rank(A) == rank:
            raise ValueError(
                "The null model and the full model are equivalent, so the null"
                " hypothesis is vacuously true."
            )
        C = linalg.null_space(A.T).T
        return cls(C, np.zeros(C.shape[0]), formula)

    def meets(self, β: CoefficientVector) -> bool:
        return np.allclose(self.C @ β, self.c)


@dataclass(frozen=True)
class _ExpandableTerm:
    """The value type stored in the mapping type _ExpandableTerms.

    This type represents a term (summand) in a model formula that expands into
    multiple columns in a design matrix. Examples are:

    - A categorical term like C(g) expands into one column per level (with
    one possibly left out).
    - A spline term like cs(x, df=3) expands into one column per basis function.
    - An interaction term like C(g):cs(x, df=3) expands into one column per pair
    of level and basis function.
    """

    term: Term
    columns: list[str]


class _ExpandableTerms(Mapping[str, _ExpandableTerm]):
    """A mapping type container that keys off a generic string representation of
    a model formula term and returns the associated _ExpandableTerm object if
    one exists, otherwise raises a KeyError.

    The lookup is generic over possible representations of the same term. So
    keying off any of cs(x, df=3), cs(x,df=3), cs(x, df = 3), etc all lookup the
    same value. The same is true of interactions, C(g):x and x:C(g) both lookup
    the same value.

    A model fit without a formula has no terms, so this is empty.
    """

    def __init__(self, model: GLM) -> None:
        # Internal dict:
        # Keys off the set of a term's factors (see _key), so that lookups don't
        # depend on how the factors are represented as strings, or the order of
        # the factors in the term.
        self._terms: dict[frozenset[str], _ExpandableTerm] = {}
        if model.X_spec is None or model.X_names is None:
            return
        for term, columns in model.X_spec.term_slices.items():
            names = model.X_names[columns]
            is_expandable = names != ["Intercept"] and names != [str(term)]
            # A term with one column of its own name, such as x, is already a
            # coefficient name, so it needs no expanding.
            if is_expandable:
                self._terms[self._key(str(term))] = _ExpandableTerm(term, names)

    def __getitem__(self, expression: str) -> _ExpandableTerm:
        return self._terms[self._key(expression)]

    def __iter__(self) -> Iterator[str]:
        return (str(t.term) for t in self._terms.values())

    def __len__(self) -> int:
        return len(self._terms)

    def first_term_mentioned_in(self, tokens: list[Token]) -> _ExpandableTerm | None:
        """The first term whose name appears among a constraint equation's
        tokens, if any. Only name and python tokens can be terms; operators and
        values can't."""
        for token in tokens:
            if (
                token.kind in (Token.Kind.NAME, Token.Kind.PYTHON)
                and token.token in self
            ):
                return self[token.token]
        return None

    @staticmethod
    def _key(expression: str) -> frozenset[str]:
        """The unordered, normalized names of a term's factors. An interaction
        has several, e.g. C(g):x has factors C(g) and x, x:C(g) has the same
        factors up to ordering."""
        return frozenset(_canonical(factor) for factor in expression.split(":"))


def _canonical(expression: str) -> str:
    """Return a canonical form for an expression in a model formula. For
    example: 'cs(x,df=3)' canonizes to 'cs(x, df=3)'. When comparing model
    terms (represented as strings), we can safely compare canonical forms for
    equality.
    """
    try:
        return str(format_expr(expression))
    except SyntaxError:
        # Not a Python expression, so not a term formulaic could name.
        return expression


def _expand_terms(formula: ConstraintFormula, model: GLM) -> ConstraintFormula:
    """Rewrite each constraint equation that sets a term to zero as one
    constraint equation per coefficient of the term. For example rewrite the
    shorthand 'C(g) = 0', which sets the term C(g) to zero, as '`C(g)[T.b]` = 0,
    `C(g)[T.c]` = 0' (assuming that g has levels a, b, c, with level a the
    baseline).

    Each such constraint equation must name one and only one formula term,
    optionally followed by '= 0': any other use raises, as it has no unique
    meaning.

    Constraining a term that is a factor of an interaction the model keeps warns
    about marginality.
    """
    # Step 1:
    # Collect the model's terms that stand for other coefficients, such as
    # categorical variables, splines and interactions, along with the
    # coefficients each expands into. A model without any has nothing to
    # expand.
    expandable_terms = _ExpandableTerms(model)
    if not expandable_terms:
        return formula

    # Step 2:
    # Tokenize the formula. Find the top level commas that split the formula
    # into the individual constraint equations, find their positions in the
    # original formula, and split the formula at those positions into the
    # individual constraint equations.
    formula_tokens = list(tokenize(formula))
    # The constraints are separated by top level commas, which the tokenizer
    # tells apart from commas inside names and function calls.
    comma_positions = [
        _position(t)
        for t in formula_tokens
        if t.kind is Token.Kind.OPERATOR and t.token == ","
    ]
    bounds = [-1, *comma_positions, len(formula)]
    # formula[a] is the literal comma, so slicing formula[a + 1 : b] gets the
    # constraint equation.
    constraints = [formula[a + 1 : b] for a, b in zip(bounds, bounds[1:])]

    # Step 3:
    # Gather together the tokens comprising each individual constraint equation.
    constraint_tokens: list[list[Token]] = [[] for _ in constraints]
    for t in formula_tokens:
        if t.kind is Token.Kind.OPERATOR and t.token == ",":
            continue
        constraint_tokens[bisect_left(comma_positions, _position(t))].append(t)

    # Step 4:
    # For each constraint equation, find the expandable term it mentions, if
    # any. An equation mentioning none needs no change. An equation mentioning
    # one must set exactly that term to zero, as in 'C(g) = 0': raise for any
    # other use, and otherwise replace it with one '= 0' equation for each of
    # the term's coefficients.
    rewritten = []
    for text, tokens in zip(constraints, constraint_tokens):
        term = expandable_terms.first_term_mentioned_in(tokens)
        # No expandable term found: the constraint equation does not need
        # modification.
        if term is None:
            rewritten.append(text)
            continue
        name = str(term.term)
        if not _exactly_sets_single_term_to_zero(tokens):
            raise ValueError(
                f"The term {name!r} expands to the coefficients "
                f"{term.columns}, so it can only stand alone in a "
                f"constraint, as '{name} = 0', meaning every associated "
                "coefficient is zero. "
                f"Got {text.strip()!r}. To constrain the coefficients "
                "some other way, name the coefficients themselves."
            )
        _warn_if_not_marginal(term.term, model)
        # Now we know that the constraint equation is of the proper form, and
        # have the single expandable term named. We get the names of each of the
        # coefficients in the expansion, and write one constraint equation for
        # each.
        rewritten.append(", ".join(f"`{c}` = 0" for c in term.columns))
    return ", ".join(part.strip() for part in rewritten)


def _position(token: Token) -> int:
    """Where a token starts in its formula. Tokens from tokenize always have a
    position; the type allows None only for tokens built by hand."""
    # Since we're always calling this with a token provided by
    # tokenize(formula), the inside of this conditional should not be reachable.
    if token.source_start is None:
        raise ValueError(f"The token {token.token!r} has no position in its formula.")
    return int(token.source_start)


def _exactly_sets_single_term_to_zero(tokens: list[Token]) -> bool:
    """Is a constraint's token list exactly a term, optionally followed by
    '= 0'?"""
    if len(tokens) == 1:
        return True
    if len(tokens) != 3:
        return False
    _, equals, value = tokens
    return (
        equals.kind is Token.Kind.OPERATOR
        and equals.token == "="
        and value.kind is Token.Kind.VALUE
        and _is_zero(value.token)
    )


def _is_zero(value: str) -> bool:
    try:
        return float(value) == 0.0
    except ValueError:
        return False


def _warn_if_not_marginal(term: Term, model: GLM) -> None:
    """Warn if a term in a constraint equation like `C(g) = 0` is part of a
    higher order interaction term the model keeps, such as C(g):x.

    In this case the test depends on how the *other* variables in the
    interaction are coded: C(g) = 0 then says the levels of g don't differ
    where those variables are zero. For example, at the origin chosen for x in
    C(g):x, or at the reference level of h in C(g):C(h). The coding of g itself
    doesn't matter. This is called the principle of marginality:

    https://en.wikipedia.org/wiki/Principle_of_marginality
    """
    assert model.X_spec is not None
    factors = set(term.factors)
    containing = [
        str(other) for other in model.X_spec.term_slices if factors < set(other.factors)
    ]
    if containing:
        warnings.warn(
            f"The principle of marginality may be violated: Testing that "
            f"{str(term)!r} has no effect, while the model keeps the terms "
            f"{containing}, which contain it. The hypothesis depends on how "
            f"the other variables in those terms are coded, e.g. on the origin of "
            f"a continuous variable, or the reference level of a categorical one, "
            f"so it is rarely meaningful. Consider testing the higher order terms "
            f"too, or nested models."
        )


@dataclass(frozen=True)
class WaldTestResult:
    """Encapsulates the result of a Wald test.

    Parameters
    ----------
    constraint: ConstraintEquation
        The left and right hand side of the constraint equation defining the
        null hypothesis.

    reference: TestDistribution
        Probability distribution of the test statistic under the null hypothesis.

    statistic: float
        Value of the test statistic.

    q: int
        The number of linearly independent constraints defining the null.

    rdof: float
        Residual degrees of freedom.

    p_value: float
        P-value.
    """

    constraint: ConstraintEquation
    reference: TestDistribution
    statistic: float
    q: int
    rdof: float
    p_value: float

    def __repr__(self) -> str:
        return (
            f"WaldTestResult({self.reference.name},"
            f" {self.reference.statistic}={self.statistic:.3g},"
            f" p_value={self.p_value:#.3g})"
        )

    def summary(self) -> None:
        message = (
            "Wald Test\n"
            f"  Null Hypothesis: {self.constraint.description}\n"
            f"  Constraints:     q = {self.q}\n"
            f"  Statistic:       {self.reference.statistic} = {self.statistic:.3g}\n"
            f"  Reference:       {self.reference.name}\n"
            f"  p-value:         {self.p_value:#.3g}\n"
        )
        print(message)


def _wald(model: GLM, constraint: ConstraintEquation) -> WaldTestResult:
    """Core calculation for Wald tests."""
    if (
        model.coef_ is None
        or model.information_matrix_ is None
        or model.n is None
        or model.p is None
    ):
        raise ValueError("Model is not fit.")
    if model.alpha > 0:
        raise ValueError("Penalized models do not support hypothesis testing.")
    C, c = constraint.C, constraint.c
    if C.shape[1] != model.coef_.shape[0]:
        raise ValueError(
            f"The constraint matrix C has {C.shape[1]} columns, but the model"
            f" has {model.coef_.shape[0]} coefficients."
        )
    q, rdof = C.shape[0], model.n - model.p
    r = C @ model.coef_ - c
    W = float(r.T @ np.linalg.solve(C @ model.coef_covariance_matrix_ @ C.T, r))
    statistic = model.family.joint_test_statistic(W, q)
    null = model.family.joint_test(q, rdof)
    p_value = float(null.distribution.sf(statistic))
    return WaldTestResult(constraint, null, statistic, q, rdof, p_value)


class HypothesisTests:
    """Encapsulates various tests of linear constraint null hypotheses on model
    coefficients.

    Each public method here provides a specific flavor of test: wald
    (implemented), likelihood (pending), and score/rao (pending). All methods
    share the same interface, which provides three ways to specify each test:

    Method 1: Constraint equations:
    Specify explicit constraint equations with the `hypothesis` keyword, which
    is also the first argument when passing by position. For example:

        model.tests.wald('x1 = x2, x2 = x3')
        model.tests.wald('x1 = 0, x2 = 0')
        model.tests.wald('x1, x2')              <- Zero right hand side inferred
        model.tests.wald('C(x)[T.a] = 0')       <- Category level `a`
        model.tests.wald('cs(x, df=3)[1] = 0')  <- One spline basis coefficient

    A term of the model's formula that stands for other coefficients, such as a
    categorical variable or a spline, may stand alone set to zero, meaning all
    of its coefficients are zero. Quote interaction terms with backticks:

        model.tests.wald('C(x) = 0')            <- No effect of x
        model.tests.wald('cs(x, df=3) = 0, x2 = 0')
        model.tests.wald('`C(x):x2` = 0')       <- No interaction

    Shorthands that use multiple = signs in one constraint equation are not
    supported. These are invalid:

        model.tests.wald('x1 = x2 = x3')
        model.tests.wald('x1 = x2 = 0')

    The special case model.tests.wald('x1 = 0') is the usual null test on single
    coefficients.

    Method 2: Nested Models:
    Specify a formula for a sub-model of a full model using the `null` keyword.
    This method requires re-supplying the training data for the full model, as
    it is needed to compute the implied constraint equations. For example:

        model = GLM(Poisson()).fit(X, formula='y ~ x1 + x2 + x3')
        model.tests.wald(null='y ~ x1', X=X)

    Testing that an effect is linear:

        model = GLM(Poisson()).fit(
            X, formula='y ~ cs(x, df=5, constraints="center")'
        )
        model.tests.wald(null='y ~ x', X=X)

    Method 3: Explicit constraint arrays:
    This is intended to be an uncommonly used escape hatch. You may construct
    your own constraint equation Cβ = c:

        model.tests.wald(constraint=ConstraintEquation.from_arrays(C, c))

    For details of each flavor of test, see the corresponding method.
    """

    def __init__(self, model: GLM):
        self.model = model

    def wald(
        self,
        hypothesis: ConstraintFormula | None = None,
        *,
        null: ModelFormula | None = None,
        constraint: ConstraintEquation | None = None,
        X: DesignFrame | None = None,
    ) -> WaldTestResult:
        """A Wald test whose null hypothesis is a linear constraint equation on
        model coefficients Cβ = c.

        Assuming that β̂ is asymptotically Gaussian(β, V), then the wald test
        statistic:

                W = (Cβ̂ − c)ᵗ (C V Cᵗ)⁻¹ (Cβ̂ − c)

        is asymptotically χ²(q) distributed, where q is the count of linearly
        independent constraints. In case the model estimates a dispersion, the
        test statistic is W/q, which is asymptotically F(q, n - p) distributed
        under the null.

        Exactly one of the parameters `hypothesis`, `null`, or `constraint` must
        be supplied.

        Parameters
        ----------
        hypothesis: ConstraintFormula | None
            Constraint equations. For example `x1 = 0, x2 = 0`.

        null: ModelFormula | None
            Formula specification of null model nested inside of full model.

        constraint: ConstraintEquation | None
            Explicit arrays for constraint equation Cβ = c.

        X: DesignFrame | None
            Training data for full model, needed to construct the constraint
            equations in the nested case.

        Returns
        -------
        result: WaldTestResult
            Encapsulates the test result.
        """
        if not self.model.is_fit():
            raise ValueError("Hypothesis tests require a fit model.")
        constraint = self._construct_constraints(hypothesis, null, constraint, X)
        return _wald(self.model, constraint)

    def _construct_constraints(
        self,
        hypothesis: ConstraintFormula | None = None,
        null: ModelFormula | None = None,
        constraint: ConstraintEquation | None = None,
        X: DesignFrame | None = None,
    ) -> ConstraintEquation:
        which_args = [hypothesis is not None, null is not None, constraint is not None]
        if sum(which_args) != 1:
            raise ValueError(
                "Exactly one of hypothesis, null, or constraint must be supplied."
            )
        if constraint is not None:
            if X is not None:
                warnings.warn(
                    "The data X is not needed when `constraint` is supplied, so is"
                    " being ignored."
                )
        if hypothesis is not None:
            if X is not None:
                warnings.warn(
                    "The data X is not needed when `hypothesis` is supplied, so is"
                    " being ignored."
                )
            constraint = ConstraintEquation.from_constraint_formula(
                hypothesis, self.model
            )
        if null is not None:
            if X is None:
                raise ValueError(
                    "Test of nested models requires X to construct the"
                    " constraint equations."
                )
            constraint = ConstraintEquation.from_null_model_formula(
                model=self.model, formula=null, X=X
            )
        assert constraint is not None
        return constraint
