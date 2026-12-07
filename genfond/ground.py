import functools
import itertools
from typing import Optional

from pddl.action import Action
from pddl.core import Domain, Problem
from pddl.custom_types import name as name_type
from pddl.logic import Predicate, Variable, SensingModel
from pddl.logic.base import And, BinaryOp, Formula, UnaryOp, QuantifiedCondition, ForallCondition, ExistsCondition, Or, Not
from pddl.logic.effects import When
from pddl.logic.functions import BinaryFunction, NumericFunction, NumericValue
from pddl.logic.predicates import EqualTo
from pddl.logic.terms import Constant, Term

from genfond.partially_observable_problem import PartiallyObservableProblem

TypeTag = Optional[name_type]


def _ground_term(term: Term, mapping: dict[Variable, Constant]) -> Constant:
    term_type = type(term)
    if isinstance(term, Constant):
        return term
    elif isinstance(term, Variable):
        #hard code for localize domain where there's quantified action effects and the second variable does not get a type.
        if len(term.type_tags) == 0:
            for var in mapping.keys():
                if var.name == term.name:
                    return mapping[var]
        try:
            return mapping[term]
        except KeyError as e:
            raise NameError(
                f'Unknown variable {term}, known variables: {", ".join([str(k) for k in mapping.keys()])}'
            ) from e
    else:
        raise TypeError(f"{term}: unknown term type: {term_type}")


def _ground_formula(op: Formula, mapping: dict[Variable, Constant], domain: Domain = None, problem: Problem = None) -> Formula:
    #print(f"Grounding formula: {op} with mapping: {mapping}")
    optype = type(op)
    if optype == Predicate:
        return Predicate(op.name, *[_ground_term(t, mapping) for t in op.terms])
    elif optype == EqualTo:
        return EqualTo(_ground_term(op.left, mapping), _ground_term(op.right, mapping))
    elif issubclass(optype, UnaryOp):
        return optype(_ground_formula(op.argument, mapping))
    elif issubclass(optype, BinaryOp):
        return optype(*[_ground_formula(t, mapping, domain, problem) for t in op.operands])
    elif optype == And:
        return optype(*[_ground_formula(t, mapping, domain, problem) for t in op.operands])
    elif optype == Or:
        return optype(*[_ground_formula(t, mapping, domain, problem) for t in op.operands])
    elif optype == When:
        return optype(_ground_formula(op.condition, mapping), _ground_formula(op.effect, mapping))
    elif issubclass(optype, BinaryFunction):
        return optype(*[_ground_formula(t, mapping) for t in op.operands])
    elif optype == NumericValue:
        return op
    elif issubclass(optype, NumericFunction):
        return optype(op.name, *[_ground_term(t, mapping) for t in op.terms])
    elif issubclass(optype, QuantifiedCondition):
        return _ground_quantified_formula(op, domain, problem, mapping)
    else:
        raise TypeError(f"{op}: unknown operator type: {optype}")

def _ground_quantified_formula(op: QuantifiedCondition, domain, problem, mapping: dict[Variable, Constant]) -> Formula:
    constants = domain.constants | problem.objects
    grounded_clauses = []
    for grounding in itertools.product(constants, repeat=len(op.variables)):
        if not all(_check_types(c, v, domain.types) for v, c in zip(op.variables, grounding)):
            continue
        else:
            local_mapping = mapping.copy()
            for var, const in zip(op.variables, grounding):
                local_mapping[var] = const
            grounded_clause = _ground_formula(op.condition, local_mapping, domain, problem)
            grounded_clauses.append(grounded_clause)
    if isinstance(op, ForallCondition):
        cnf_result = And(*grounded_clauses)
        return cnf_result
    elif isinstance(op, ExistsCondition):
        return Or(*grounded_clauses)
    raise TypeError(f"{op}: unknown quantified condition type: {type(op)}")


def _is_subtype(subtype: TypeTag, supertype: TypeTag, type_dict: dict[TypeTag, TypeTag]) -> bool:
    if subtype == supertype:
        return True
    if subtype in type_dict:
        return _is_subtype(type_dict[subtype], supertype, type_dict)
    return False


def _check_types(constant: Constant, variable: Variable, type_dict: dict[TypeTag, TypeTag]) -> bool:
    if not type_dict:
        # There are no types, so we assume everything is of the same type.
        return True
    return any(_is_subtype(constant.type_tag, v_type, type_dict) for v_type in variable.type_tags)



def check_formula_unsatisfiable(formula: Formula, init: Formula, static_predicates: set[Predicate]) -> bool:
    if isinstance(formula, And):
        return any(check_formula_unsatisfiable(op, init, static_predicates) for op in formula.operands)
    if isinstance(formula, Not):
        if isinstance(formula.argument, Predicate):
            if formula.argument.name not in static_predicates:
                return False 
            if formula.argument in init:
                return True
            return False
    if isinstance(formula, Predicate):
        if formula.name in static_predicates and formula not in init:
            return True
    return False

def cleanup_action_effect(effect: Formula, init: Formula, static_predicates: set[Predicate]) -> Formula:
    if isinstance(effect, And):
        #print(f"Cleaning up effect: {effect}")
        cleaned_operands = [cleanup_action_effect(op, init, static_predicates) for op in effect.operands]
        cleaned_operands = [op for op in cleaned_operands if op is not None]
        return And(*cleaned_operands)
    elif isinstance(effect, When):
        if check_formula_unsatisfiable(effect.condition, init, static_predicates):
            print(f"Removing unsatisfiable effect: {effect}")
            return None
        else:
            print(f"Keeping effect: {effect}")
            return effect
    else:
        return effect

def ground_action(domain: Domain, problem: Problem, action, grounding: tuple[Constant], static_predicates: set[Predicate]) -> Optional[Action]:
    if not isinstance(action, Action):
        action = [a for a in domain.actions if a.name == action][0]
    mapping = dict(zip(action.parameters, grounding))
    if not all(_check_types(c, v, domain.types) for v, c in mapping.items()):
        return None
    ground_precondition = _ground_formula(action.precondition, mapping)
    if check_formula_unsatisfiable(ground_precondition, problem.init, static_predicates):
        return None
    ground_effect = _ground_formula(action.effect, mapping, domain, problem)
    #print(f"cleaning up effect for action {action.name}")
    #cleanup_effect = cleanup_action_effect(ground_effect, problem.init, static_predicates)
    #print(f"new action effect for action {action.name}: {cleanup_effect}")
    #if cleanup_effect is None:
    #   return None
    #compiled_action_effect = compile_action_effect(cleanup_effect)
    return Action(
        action.name,
        parameters=grounding,
        precondition=ground_precondition,
        effect=ground_effect,
    )


def _matched_condition_literal(condition: Formula, predicate_name: str) -> Optional[Predicate]:
    if isinstance(condition, Predicate) and condition.name == predicate_name:
        return condition
    if isinstance(condition, And):
        return next(
            (
                cond
                for cond in condition.operands
                if isinstance(cond, Predicate) and cond.name == predicate_name
            ),
            None,
        )
    return None


def _inverse_condition_literals(condition: Formula) -> list[Predicate]:
    if not isinstance(condition, And):
        return []
    literals: list[Predicate] = []
    for cond in condition.operands:
        if isinstance(cond, Predicate) and (cond.name.startswith("K_pos_") or cond.name.startswith("K_neg_")):
            literals.append(inverse_literal(cond))
    return literals


def compile_action_effect(effect: Formula) -> Formula:
    print(f"Compiling action effects")
    if isinstance(effect, When):
        if not (isinstance(effect.effect, Predicate) and effect.effect.name.startswith("K_pos_")):
            return effect
        matched_literal = _matched_condition_literal(effect.condition, effect.effect.name)
        if matched_literal is None:
            return effect
        return And(effect, inverse_literal(matched_literal))

    if not isinstance(effect, And):
        return effect

    additions: list[Formula] = []
    for rule in effect.operands:
        if not isinstance(rule, When):
            continue
        if not (isinstance(rule.effect, Predicate) and rule.effect.name.startswith("K_pos_")):
            continue
        #print(f"Compiling rule with effect: {rule.effect}")
        predicate_name = rule.effect.name
        matched_literal = _matched_condition_literal(rule.condition, predicate_name)
        if matched_literal is None:
            continue
        competitor_rules = list(
                r
                for r in effect.operands
                if r is not rule
                and isinstance(r, When)
                and isinstance(r.effect, Predicate)
                and r.effect.name == matched_literal.name
                and r.effect.terms == matched_literal.terms
            )
        if len(competitor_rules) == 1:
            new_rule = When(
                inverse_literal(rule.effect),
                inverse_literal(matched_literal),
            )
            print("adding new rule: ", new_rule)
            additions.append(new_rule)
        if len(competitor_rules) > 0:
            for competitor_rule in competitor_rules:
                print(f"compiling competitor rule {competitor_rule}")
                inverse_literals = _inverse_condition_literals(competitor_rule.condition)
                if inverse_literals:
                    new_rule = When(
                        And(
                            *[cond for cond in rule.condition.operands if cond != matched_literal],
                            *inverse_literals,
                        ),
                        inverse_literal(matched_literal),
                    )
                    #print("adding new rule: ", new_rule)
                    additions.append(new_rule)
        #print("no competitor rule found, adding inverse literal: ", inverse_literal(matched_literal))
        additions.append(inverse_literal(matched_literal))

    if not additions:
        return effect
    return And(effect, *additions)

def ground(domain: Domain, problem: Problem, static_predicates: set[Predicate]) -> list[Action]:
    constants = domain.constants | problem.objects
    operators = []
    for action in domain.actions:
        for grounding in itertools.product(constants, repeat=len(action.parameters)):
            op = ground_action(domain, problem, action, grounding, static_predicates)
            if op:
                operators.append(op)
    return sorted(operators, key=lambda a: (a.name, a.parameters))


def ground_domain_predicates(domain: Domain, problem: Problem) -> set[Predicate]:
    constants = domain.constants | problem.objects
    ground_predicates = set()
    for predicate in domain.predicates:
        for grounding in itertools.product(constants, repeat=predicate.arity):
            mapping = dict(zip(predicate.terms, grounding))
            if not all(_check_types(c, v, domain.types) for v, c in mapping.items()):
                continue
            ground_predicate = _ground_formula(predicate, mapping)
            ground_predicates.add(ground_predicate)
    return ground_predicates

def ground_sensing_models(domain: Domain, problem: Problem) -> set[SensingModel]:
    constants = domain.constants | problem.objects
    ground_models = set()
    for model in domain.sensing_models:
        for grounding in itertools.product(constants, repeat=len(model.parameters)):
            mapping = dict(zip(model.parameters, grounding))
            if not all(_check_types(c, v, domain.types) for v, c in mapping.items()):
                continue
            ground_model = SensingModel(
                parameters=grounding,
                literal=_ground_formula(model.literal, mapping),
                condition=_ground_quantified_formula(model.condition, domain, problem, mapping) if isinstance(model.condition, QuantifiedCondition) else _ground_formula(model.condition, mapping, domain, problem),
                precondition=_ground_formula(model.precondition, mapping) if model.precondition else None,
            )
            ground_models.add(ground_model)
    return ground_models

def ground_state_variables(domain: Domain, problem: Problem, grounded_predicates: set[Predicate], is_observable: bool) -> dict[Predicate, set[Predicate]]:
    grounded_state_vars = dict()
    multivalued_variables = domain.state_variables if not is_observable else domain.observable_variables
    for var in multivalued_variables:
        if isinstance(var.formula, Predicate):
            if var.formula.arity != len(var.variable.terms):
                raise ValueError("state variable definition is not correct")
            for pred in grounded_predicates:
                if pred.name == var.formula.name:
                    mapping = dict(zip(var.variable.terms, pred.terms))
                    grounded_state_vars[_ground_formula(var.variable, mapping)] = {pred}
        elif isinstance(var.formula, ForallCondition) and isinstance(var.formula.condition, Predicate):
            if len(var.parameters) == 0:
                grounded_state_vars[var.variable] = set([pred for pred in grounded_predicates if pred.name == var.formula.condition.name])
                # Exclude exception predicates if their terms match
                if var.exception and isinstance(var.exception, Predicate):
                    possible_exceptions = set([pred for pred in grounded_predicates if pred.name == var.exception.name])
                    actual_exceptions = problem.init & possible_exceptions
                    bad_state_values = set()
                    for ex in actual_exceptions:
                        for pred in grounded_state_vars[var.variable]:
                            if ex.terms == pred.terms:
                                bad_state_values.add(pred)
                    grounded_state_vars[var.variable] -= bad_state_values
            else:
                constants = domain.constants | problem.objects
                for grounding in itertools.product(constants, repeat=var.variable.arity):
                    mapping = dict(zip(var.parameters, grounding))
                    if not all(_check_types(c, v, domain.types) for v, c in mapping.items()):
                        continue
                    grounded_var = _ground_formula(var.variable, mapping)
                    grounded_state_vars[grounded_var] = set([x for x in grounded_predicates 
                                                             if x.name == var.formula.condition.name 
                                                             and set(grounded_var.terms) <= set(x.terms)])                    
        else:
            raise ValueError("Unsupported formula type for state/observable variables")
    return grounded_state_vars

@functools.lru_cache(maxsize=None)
def inverse_literal(literal: Predicate) -> Predicate:
    # Cached: this is called for many literals on every applied effect, and constructing a Predicate is slow.
    if literal.name.startswith("K_pos_"):
        return Predicate(f"K_neg_{literal.name[6:]}", *(literal.terms))
    elif literal.name.startswith("K_neg_"):
        return Predicate(f"K_pos_{literal.name[6:]}", *(literal.terms))
    else:
        raise ValueError("Literal must be a K_pos_ or K_neg_ literal.")

def get_static_predicates(domain: Domain, problem: Problem) -> set[str]:
    static_predicates = set()
    changed_predicates = set()
    for action in domain.actions:
        changed = get_changed_predicates(action.effect)
        changed_predicates.update(changed)
    domain_predicate_names = {pred.name for pred in domain.predicates}
    static_predicates = {pred for pred in domain_predicate_names if pred not in changed_predicates}
    print(f"Static predicates: {static_predicates}")
    return static_predicates

def get_changed_predicates(effect: Formula) -> set[Predicate]:
    changed_predicates = set()
    if isinstance(effect, Predicate):
        changed_predicates.add(effect.name)
        changed_predicates.add(inverse_literal(effect).name)
    elif isinstance(effect, UnaryOp):
        changed_predicates.update(get_changed_predicates(effect.argument))
    elif isinstance(effect, When):
        changed_predicates.update(get_changed_predicates(effect.effect))
    elif isinstance(effect, And):
        for sub_effect in effect.operands:
            changed_predicates.update(get_changed_predicates(sub_effect))
    elif isinstance(effect, ForallCondition) or isinstance(effect, ExistsCondition):
        changed_predicates.update(get_changed_predicates(effect.condition))
    return changed_predicates

class Grounding:
    def __init__(self, domain: Domain, problem: PartiallyObservableProblem):
        self.domain = domain
        self.problem = problem
        self.static_predicates = get_static_predicates(domain, problem)
        self.grounded_predicates = ground_domain_predicates(domain, problem)
        self.grounded_actions = ground(domain, problem, self.static_predicates)
        self.grounded_sensing_models = ground_sensing_models(domain, problem)
        self.grounded_state_variables = ground_state_variables(domain, problem, self.grounded_predicates, False)
        self.grounded_observable_variables = ground_state_variables(domain, problem, self.grounded_predicates, True)

    @functools.cached_property
    def state_and_observable_variables(self) -> dict[Predicate, set[Predicate]]:
        """All state and observable variables; an observable variable replaces a state variable with the same key."""
        return self.grounded_state_variables | self.grounded_observable_variables

    @functools.cached_property
    def variables_by_literal(self) -> dict[Predicate, list[set[Predicate]]]:
        """For each literal, the values of all variables in state_and_observable_variables that contain it, in order."""
        index: dict[Predicate, list[set[Predicate]]] = {}
        for var in self.state_and_observable_variables.values():
            for literal in var:
                index.setdefault(literal, []).append(var)
        return index
