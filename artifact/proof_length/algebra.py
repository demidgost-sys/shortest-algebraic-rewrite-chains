from dataclasses import dataclass
from typing import Iterator, Sequence, TypeAlias


Term: TypeAlias = str | tuple[str, "Term", "Term"]
MAX_LEAVES = 8
SYMBOLS = "abcd"
ASCII_WHITESPACE = str.maketrans("", "", " \t\r\n")

RULE_PAIRS: tuple[tuple[str, str, Term, Term], ...] = (
    ("assoc_right", "assoc_left", ("+", ("+", "x", "y"), "z"), ("+", "x", ("+", "y", "z"))),
    ("distribute", "factor", ("*", "x", ("+", "y", "z")), ("+", ("*", "x", "y"), ("*", "x", "z"))),
)
RULES = tuple(
    rule
    for forward, reverse, left, right in RULE_PAIRS
    for rule in ((forward, left, right), (reverse, right, left))
)


class TermSyntaxError(ValueError):
    pass


class TermSizeError(ValueError):
    pass


class ChainError(ValueError):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status


@dataclass(frozen=True, slots=True)
class Step:
    rule: str
    position: str


def parse_term(text: str, max_leaves: int = MAX_LEAVES) -> Term:
    compact = text.translate(ASCII_WHITESPACE)
    # A well-formed term with n leaves has exactly 4n - 3 characters.
    if len(compact) > 4 * max_leaves - 3:
        raise TermSizeError(f"Term exceeds the {max_leaves}-leaf encoding bound.")

    def parse_at(index: int) -> tuple[Term, int]:
        token = compact[index:index + 1]
        if token and token in SYMBOLS:
            return token, index + 1
        if token != "(":
            raise TermSyntaxError(f"Expected a variable or '(' at offset {index}.")

        left, index = parse_at(index + 1)
        operator = compact[index:index + 1]
        if operator not in ("+", "*"):
            raise TermSyntaxError(f"Expected '+' or '*' at offset {index}.")
        right, index = parse_at(index + 1)
        if compact[index:index + 1] != ")":
            raise TermSyntaxError(f"Expected ')' at offset {index}.")
        return (operator, left, right), index + 1

    term, end = parse_at(0)
    if end != len(compact):
        raise TermSyntaxError(f"Unexpected input at offset {end}.")
    return term


def render(term: Term) -> str:
    if isinstance(term, str):
        return term
    operator, left, right = term
    return f"({render(left)}{operator}{render(right)})"


def leaf_count(term: Term) -> int:
    if isinstance(term, str):
        return 1
    return leaf_count(term[1]) + leaf_count(term[2])


def _match(pattern: Term, term: Term, bindings: dict[str, Term]) -> bool:
    if isinstance(pattern, str):
        return bindings.setdefault(pattern, term) == term
    return (
        not isinstance(term, str)
        and pattern[0] == term[0]
        and _match(pattern[1], term[1], bindings)
        and _match(pattern[2], term[2], bindings)
    )


def _substitute(pattern: Term, bindings: dict[str, Term]) -> Term:
    if isinstance(pattern, str):
        return bindings[pattern]
    operator, left, right = pattern
    return operator, _substitute(left, bindings), _substitute(right, bindings)


def _root_rewrites(term: Term) -> Iterator[tuple[str, Term]]:
    for name, left, right in RULES:
        bindings: dict[str, Term] = {}
        if _match(left, term, bindings):
            yield name, _substitute(right, bindings)


def _rewrite_once(term: Term) -> Iterator[Term]:
    for _, result in _root_rewrites(term):
        yield result
    if isinstance(term, tuple):
        operator, left, right = term
        for result in _rewrite_once(left):
            yield operator, result, right
        for result in _rewrite_once(right):
            yield operator, left, result


def neighbors(term: Term, max_leaves: int = MAX_LEAVES) -> list[Term]:
    legal = {
        result for result in _rewrite_once(term)
        if result != term and leaf_count(result) <= max_leaves
    }
    return sorted(legal, key=render)


def explain_step(before: Term, after: Term, position: str = "") -> Step | None:
    """Find a root rewrite or descend through the single changed child."""
    if before == after:
        return None
    for rule, replacement in _root_rewrites(before):
        if replacement == after:
            return Step(rule, position)
    if isinstance(before, tuple) and isinstance(after, tuple) and before[0] == after[0]:
        if before[1] == after[1]:
            return explain_step(before[2], after[2], position + "R")
        if before[2] == after[2]:
            return explain_step(before[1], after[1], position + "L")
    return None


def check_chain(
    chain: Sequence[Term], start: Term, goal: Term, max_leaves: int = MAX_LEAVES
) -> tuple[Step, ...]:
    if not chain:
        raise ChainError("no_chain", "The chain is empty.")
    for index, term in enumerate(chain):
        if leaf_count(term) > max_leaves:
            raise ChainError("size", f"Term {index + 1} exceeds {max_leaves} leaves.")
    if (chain[0], chain[-1]) != (start, goal):
        raise ChainError("endpoints", "The first and last terms must match the requested direction.")
    steps = []
    for index, (before, after) in enumerate(zip(chain, chain[1:]), start=1):
        step = explain_step(before, after)
        if step is None:
            raise ChainError("step", f"Transition {index} is not a single legal rewrite.")
        steps.append(step)
    return tuple(steps)
