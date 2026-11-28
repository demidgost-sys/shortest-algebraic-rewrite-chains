from collections import deque
from dataclasses import dataclass
from typing import Literal

from .algebra import MAX_LEAVES, Term, leaf_count, neighbors


STATE_LIMIT = 25_000


@dataclass(frozen=True, slots=True)
class SearchResult:
    status: Literal["exact", "disconnected", "limit"]
    visited: int
    chain: tuple[Term, ...] | None = None

    @property
    def distance(self) -> int | None:
        if self.chain is None:
            return None
        return len(self.chain) - 1


def reconstruct(parents: dict[Term, Term | None], destination: Term) -> tuple[Term, ...]:
    path = []
    cursor: Term | None = destination
    while cursor is not None:
        path.append(cursor)
        cursor = parents[cursor]
    return tuple(reversed(path))


def shortest_chain(
    start: Term,
    goal: Term,
    max_leaves: int = MAX_LEAVES,
    state_limit: int = STATE_LIMIT,
) -> SearchResult:
    if state_limit < 1:
        raise ValueError("state_limit must be positive.")
    if max(leaf_count(start), leaf_count(goal)) > max_leaves:
        raise ValueError("Both endpoints must be vertices of the bounded graph.")
    if start == goal:
        return SearchResult("exact", 1, (start,))

    parents: dict[Term, Term | None] = {start: None}
    frontier = deque([start])
    while frontier:
        current = frontier.popleft()
        for neighbor in neighbors(current, max_leaves):
            if neighbor in parents:
                continue
            if len(parents) >= state_limit:
                return SearchResult("limit", len(parents))
            parents[neighbor] = current
            if neighbor == goal:
                return SearchResult("exact", len(parents), reconstruct(parents, goal))
            frontier.append(neighbor)
    return SearchResult("disconnected", len(parents))
