"""The constraint formula language: turning a string of linear constraint
equations on a model's coefficients, such as 'x1 = x2, C(g) = 0', into the right
hand side matrix and left hand side values of the linear equation Cβ = c.

Much of this work is offloaded to formulaic, which parses the equations
themselves (see LinearConstraints). This module adds what py-glm needs on top:

- Checks for syntax that formulaic handles badly (check_constraint_formula).
- Terms of a model's formula that stand for other (potentially multiple)
coefficients, such as a categorical variable or a spline, which may be set to
zero as a whole: 'C(g) = 0' is rewritten as one '= 0' equation per coefficient
of C(g).  
- Error messages in terms of the model's coefficient and term names.

Checks and messaging around what a constraint *means* statistically, such as the
marginality of a tested term, is in hypothesis module.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

from formulaic.parser.algos.tokenize import tokenize
from formulaic.parser.types import Term, Token
from formulaic.utils.code import format_expr
from formulaic.utils.constraints import LinearConstraints

from glm.types import ConstraintFormula, ConstraintMatrix, ConstraintValues

if TYPE_CHECKING:
    from glm.glm import GLM


@dataclass(frozen=True, eq=False)
class ParsedConstraints:
    """A constraint formula, parsed against a model.

    Attributes
    ----------
    C: array, shape (q, p)
        The constraint matrix.

    c: array, shape (q, )
        The constraint values.

    expanded_terms: list of formulaic Term
        The terms of the model's formula that the formula set to zero as a
        whole, such as C(g) in 'C(g) = 0'.
    """

    C: ConstraintMatrix
    c: ConstraintValues
    expanded_terms: list[Term]


def parse_constraint_formula(
    formula: ConstraintFormula, model: GLM
) -> ParsedConstraints:
    """Parse a constraint formula on a fit model's coefficients.

    Parameters
    ----------
    formula: ConstraintFormula
        The constraint equations, e.g. 'x1 = x2, C(g) = 0'.

    model: GLM
        The fit model. Its coefficient names, and its formula's terms if it has
        one, may appear in the formula.

    Returns
    -------
    parsed: ParsedConstraints
        The constraint matrix and values, and the terms set to zero as a whole.
    """
    if model.X_names is None:
        raise ValueError("Constraint formulas require a fit model.")
    names = model.X_names
    check_constraint_formula(formula)
    expanded, expanded_terms = _expand_terms(formula, model)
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
    return ParsedConstraints(lc.constraint_matrix, lc.constraint_values, expanded_terms)


def check_constraint_formula(formula: ConstraintFormula) -> None:
    """Raise for constraint formula syntax that formulaic handles badly.

    - Chained equals signs, as in 'x = y = z': formulaic silently builds the
      wrong constraint.
    - An unquoted ':', as in 'C(g)[T.b]:x = 0': formulaic's constraint grammar
      has no ':' operator, so it raises an unhelpful syntax error. Names with a
      ':', such as interaction coefficients and terms, need backticks.
    """
    tokens = list(tokenize(formula))
    if any(t.kind is Token.Kind.OPERATOR and t.token == ":" for t in tokens):
        raise ValueError(
            f"Constraint formula {formula!r} has an unquoted ':'. Quote "
            f"interaction terms and coefficients with backticks in constraint "
            f"equations, as in '`C(g):x` = 0'."
        )
    ts: list[str] = []
    for t in tokens:
        if t.kind is Token.Kind.OPERATOR and t.token in {",", "="}:
            ts.append(t.token)
    # Two equals signs in a row with no , in between them.
    is_bad = any(a == b == "=" for a, b in pairwise(ts))
    if is_bad:
        raise ValueError(
            f"Constraint formula {formula!r} chains = signs within a single"
            " constraint."
            " Formulaic creates the incorrect constraint matrix in this case."
            " This is common with abbreviations like 'x = y = z',"
            " write these as two equations like 'x = y, y = z'."
        )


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


def _expand_terms(
    formula: ConstraintFormula, model: GLM
) -> tuple[ConstraintFormula, list[Term]]:
    """Rewrite each constraint equation that sets a term to zero as one
    constraint equation per coefficient of the term. For example rewrite the
    shorthand 'C(g) = 0', which sets the term C(g) to zero, as '`C(g)[T.b]` = 0,
    `C(g)[T.c]` = 0' (assuming that g has levels a, b, c, with level a the
    baseline).

    Each such constraint equation must name one and only one formula term,
    optionally followed by '= 0': any other use raises, as it has no unique
    meaning.

    Returns the rewritten formula, and the terms that were expanded.
    """
    # Step 1:
    # Collect the model's terms that stand for other coefficients, such as
    # categorical variables, splines and interactions, along with the
    # coefficients each expands into. A model without any has nothing to
    # expand.
    expandable_terms = _ExpandableTerms(model)
    if not expandable_terms:
        return formula, []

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
    expanded: list[Term] = []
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
        expanded.append(term.term)
        # Now we know that the constraint equation is of the proper form, and
        # have the single expandable term named. We get the names of each of the
        # coefficients in the expansion, and write one constraint equation for
        # each.
        rewritten.append(", ".join(f"`{c}` = 0" for c in term.columns))
    return ", ".join(part.strip() for part in rewritten), expanded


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
