from pddl.core import Problem
from pddl.custom_types import parse_name
from pddl.logic import Predicate
from pddl.logic.base import Formula
from typing import Collection

class PartiallyObservableProblem(Problem):
    def __init__(self, problem: Problem, hidden_predicates: Collection[set[Formula]] = None):
        super().__init__(name=problem.name, domain=problem.domain, objects=problem.objects, init=problem.init, goal=problem.goal)
        self.hidden_predicates = hidden_predicates or []

    def with_hidden_predicates(
        self, name: str, hidden_predicates: Collection[set[Formula]] = None
    ) -> "PartiallyObservableProblem":
        """A copy of this problem with another name and other hidden predicates.

        Skips the consistency check of the pddl Problem, which is slow for large initial states and does
        not depend on the name or the hidden predicates.
        """
        copy = PartiallyObservableProblem.__new__(PartiallyObservableProblem)
        copy.__dict__.update(self.__dict__)
        copy._name = parse_name(name)
        copy.hidden_predicates = hidden_predicates or []
        return copy
