import logging
import random
from typing import Collection, Mapping, Optional

import dlplan.core
from dlplan.core import InstanceInfo, SyntacticElementFactory, VocabularyInfo
from pddl.action import Action
from pddl.core import Domain, Problem
from pddl.logic import Predicate
from pddl.logic.base import And, ForallCondition, Not
from pddl.logic.effects import When

from genfond.partially_observable_problem import PartiallyObservableProblem

from .feature_generator import (
    Feature,
    _get_state_from_goal,
    construct_instance_info,
    construct_vocabulary_info,
    get_action_augmented_state,
)
from .generate_rule_policy import feature_eval_to_cond
from .ground import Grounding, ground
from .policy import PolicyType
from .rule_policy import Cond, Effect, Policy
from .state_space_generator import State, apply_action_effect, apply_action_effect_with_observations, check_formula, convert_sensing_model_to_actions, observed_literal_to_action_name


log = logging.getLogger("genfond.rule_policy")


class PolicyExecutionError(RuntimeError):

    def __init__(self, message: str):
        super().__init__(message)


class NoActionError(PolicyExecutionError):

    def __init__(self, trace: dict[State, State], state: State):
        self.trace = trace
        self.state = state
        super().__init__(f"No action found for state: {', '.join([str(p) for p in state])}")


class CycleError(PolicyExecutionError):

    def __init__(self, trace: dict[State, State], cycle: list[State]):
        self.trace = trace
        self.cycle = cycle
        super().__init__("Cycle detected")


def _get_dlplan_state(
    instance: InstanceInfo,
    mapping: dict,
    problem: Problem,
    state: State,
    config: dict,
    action: Optional[Action] = None,
) -> dlplan.core.State:
    try:
        return dlplan.core.State(
            -1,
            instance,
            [mapping[predicate] for predicate in get_action_augmented_state(problem, state, config, action)],
        )
    except KeyError as e:
        #log.critical(f'Cannot find predicate in mapping {"\n".join(f"{k}: {v}" for k, v in mapping.items())}: {e}')
        raise


def eval_state(
    instance: InstanceInfo,
    mapping: dict,
    features: dict[str, Feature],
    problem: Problem,
    state: State,
    config: dict,
    action: Optional[Action] = None,
) -> dict[str, int]:
    fstate = _get_dlplan_state(instance, mapping, problem, state, config, action)
    feature_eval = dict()
    for fstring, feature in features.items():
        feature_eval[fstring] = feature.evaluate(fstate)
    return feature_eval


def bool_eval_state(
    instance: InstanceInfo,
    mapping: dict,
    features: dict[str, Feature],
    problem: Problem,
    state: State,
    config: dict,
    action: Optional[Action] = None,
) -> dict[str, Cond]:
    feature_eval = eval_state(instance, mapping, features, problem, state, config, action)
    log.debug("feature eval: %s", feature_eval)
    return bool_eval_from_eval(feature_eval)


def _effect_predicate_names(effect) -> set[str]:
    """The names of all predicates that the effect may add or delete."""
    if isinstance(effect, Predicate):
        return {effect.name}
    if isinstance(effect, Not):
        return _effect_predicate_names(effect.argument)
    if isinstance(effect, When):
        return _effect_predicate_names(effect.effect)
    if isinstance(effect, (And, ForallCondition)):
        operands = effect.operands if isinstance(effect, And) else [effect.condition]
        return set().union(*[_effect_predicate_names(op) for op in operands])
    return set()


def _changing_predicate_names(grounding: Grounding, problem: Problem) -> set[str]:
    """Names of the predicates whose atoms may change during execution, under-approximated.

    These are the predicates in the effects of the actions, the observed predicates, the hidden
    predicates, the inverse K predicates and the predicates sharing a variable with any of them. Sensing
    actions also have effects on the other literals in the conditions of sensing models, but these only
    derive knowledge about predicates that are hidden or already fully known; if they ever change an
    atom of another predicate, _FeatureEvaluator detects it and falls back to evaluating the full state.
    """
    names: set[str] = set()
    for action in grounding.grounded_actions:
        names |= _effect_predicate_names(action.effect)
    for model in grounding.grounded_sensing_models:
        names |= _effect_predicate_names(model.literal)
    for world in getattr(problem, "hidden_predicates", None) or []:
        for literal in world:
            names |= _effect_predicate_names(literal)
    # Applying a K literal also changes its inverse and the other values of its variables.
    for name in list(names):
        if name.startswith("K_pos_"):
            names.add(f"K_neg_{name[6:]}")
        elif name.startswith("K_neg_"):
            names.add(f"K_pos_{name[6:]}")
    for var in grounding.state_and_observable_variables.values():
        var_names = {literal.name for literal in var}
        if var_names & names:
            names |= var_names
            names |= {f"K_neg_{n[6:]}" for n in var_names if n.startswith("K_pos_")}
            names |= {f"K_pos_{n[6:]}" for n in var_names if n.startswith("K_neg_")}
    return names


class _FeatureEvaluator:
    """Evaluates the policy features on the states of one problem.

    Most atoms of a K-translated state never change (static predicates and their closed-world K_neg
    atoms). They and the goal atoms are registered once as static atoms of the dlplan instance, and
    only the remaining atoms of a state are passed to dlplan. If a state does not contain all static
    atoms, it is evaluated on an instance without static atoms instead.
    """

    def __init__(
        self,
        vocabulary: VocabularyInfo,
        domain: Domain,
        problem: Problem,
        features: dict[str, Feature],
        config: dict,
        grounding: Grounding,
    ):
        self.vocabulary = vocabulary
        self.domain = domain
        self.problem = problem
        self.features = features
        self.config = config
        self._full: Optional[tuple[InstanceInfo, dict]] = None
        self.num_fallbacks = 0
        self.static_atoms: frozenset = frozenset()
        self.static_instance: Optional[InstanceInfo] = None
        self.static_mapping: dict = {}
        if config["include_actions"]:
            return
        instance, mapping = construct_instance_info(
            vocabulary, domain, problem, 0, config, grounding.grounded_predicates
        )
        changing = _changing_predicate_names(grounding, problem)
        self.static_atoms = frozenset(
            atom
            for atom in problem.init
            if isinstance(atom, Predicate) and atom.name not in changing and atom in mapping
        )
        for atom in self.static_atoms | _get_state_from_goal(problem.goal, problem, problem.domain, grounding):
            instance.add_static_atom(atom.name, [str(t) for t in atom.terms])
        # Use the atoms of the initial state as keys, so that most lookups succeed by identity.
        for atom in problem.init:
            if atom in mapping and atom not in self.static_atoms:
                mapping[atom] = mapping.pop(atom)
        self.static_instance, self.static_mapping = instance, mapping
        log.debug("%d static atoms", len(self.static_atoms))

    def _full_instance(self) -> tuple[InstanceInfo, dict]:
        if self._full is None:
            self._full = construct_instance_info(self.vocabulary, self.domain, self.problem, 0, self.config)
        return self._full

    def dlplan_state(self, state: State) -> dlplan.core.State:
        if self.static_instance is not None:
            dynamic = state - self.static_atoms
            if len(state) - len(dynamic) == len(self.static_atoms):  # all static atoms are in the state
                return dlplan.core.State(-1, self.static_instance, [self.static_mapping[atom] for atom in dynamic])
            if self.num_fallbacks == 0:
                log.warning("A state does not contain all static atoms, evaluating features on the full state")
            self.num_fallbacks += 1
        instance, mapping = self._full_instance()
        return _get_dlplan_state(instance, mapping, self.problem, state, self.config)

    def evaluate(self, state: State) -> dict[str, int]:
        dlplan_state = self.dlplan_state(state)
        return {fstring: feature.evaluate(dlplan_state) for fstring, feature in self.features.items()}


def bool_eval_from_eval(feature_eval: dict[str, int]) -> dict[str, Cond]:
    return {feature: feature_eval_to_cond(feature, eval) for feature, eval in feature_eval.items()}


def eval_state_diff(state_eval: dict[str, int], succ_eval: dict[str, int]) -> frozenset[tuple[str, Effect]]:
    log.debug("eval state diff: %s -> %s", state_eval, succ_eval)
    diff = set()
    for feature in succ_eval:
        if state_eval[feature] == succ_eval[feature]:
            continue
        elif feature.startswith("b_"):
            if not state_eval[feature] and succ_eval[feature]:
                diff.add((feature, Effect.SET))
            elif state_eval[feature] and not succ_eval[feature]:
                diff.add((feature, Effect.UNSET))
            else:
                raise RuntimeError(f"Inconsistent state transition: {state_eval} -> {succ_eval}")
        elif feature.startswith("n_"):
            if state_eval[feature] < succ_eval[feature]:
                diff.add((feature, Effect.INCREASE))
            elif state_eval[feature] > succ_eval[feature]:
                diff.add((feature, Effect.DECREASE))
            else:
                raise RuntimeError(f"Inconsistent state transition: {state_eval} -> {succ_eval}")
        else:
            raise ValueError(f"Unknown feature type: {feature}")
    return frozenset(diff)


def state_satisfies_rule_conds(bool_feature_eval: dict[str, Cond], rule_conds: Mapping[str, Cond]) -> bool:
    for feature, cond in rule_conds.items():
        if cond != bool_feature_eval[feature]:
            return False
    return True


def get_next_state(states: Collection[State], _) -> State:
    return random.choice([state for state in states])


def action_string(action: Action) -> str:
    return f'{action.name}({",".join([str(p) for p in action.parameters])})'


def state_string(state: State) -> str:
    return ",".join([str(p) for p in state])


class _ExecutionContext:
    """Everything needed to execute a policy that only depends on the domain, the problem and the policy."""

    def __init__(self, domain: Domain, problem: Problem, policy: Policy, config: dict):
        vocabulary = construct_vocabulary_info(domain, config)
        factory = SyntacticElementFactory(vocabulary)
        features: dict[str, Feature] = dict()
        for feature in policy.features:
            if feature.startswith("b_"):
                features[feature] = factory.parse_boolean(feature)
            elif feature.startswith("n_"):
                features[feature] = factory.parse_numerical(feature)
            else:
                raise ValueError(f"Unknown feature type: {feature}")
        # Equal to the initial state of every problem this context is used for. Start from these atoms
        # so that set operations with the cached atoms can compare them by identity.
        self.init = problem.init
        log.debug("Grounding actions...")
        self.grounding = Grounding(domain, problem)
        self.sensing_actions = convert_sensing_model_to_actions(
            self.grounding.grounded_sensing_models, self.grounding.grounded_observable_variables
        )
        log.debug("Grounding actions done.")
        self.evaluator = _FeatureEvaluator(
            vocabulary,
            domain,
            problem,
            features,
            config,
            self.grounding,
        )


# The hidden worlds of a problem are separate problems that only differ in their hidden predicates.
# Keep the contexts of the last few problems so that executing a policy on all worlds of a problem
# grounds the problem only once.
_CONTEXT_CACHE_SIZE = 2
_context_cache: list[tuple[tuple, tuple, _ExecutionContext]] = []


def _get_execution_context(domain: Domain, problem: Problem, policy: Policy, config: dict) -> _ExecutionContext:
    identity = (domain, policy, config)
    key = (
        frozenset(problem.objects),
        frozenset(problem.init),
        problem.goal,
        config["include_actions"],
        config["include_action_params"],
    )
    for i, (cached_identity, cached_key, context) in enumerate(_context_cache):
        if all(a is b for a, b in zip(cached_identity, identity)) and cached_key == key:
            _context_cache.append(_context_cache.pop(i))
            return context
    context = _ExecutionContext(domain, problem, policy, config)
    _context_cache.append((identity, key, context))
    del _context_cache[:-_CONTEXT_CACHE_SIZE]
    return context


def execute_rule_policy(domain: Domain, problem: PartiallyObservableProblem, policy: Policy, config: dict) -> list[str]:
    plans = []
    log.info(
        f"Executing policy:\n{policy}\nin {domain.name} for problem {problem.name} with features {policy.features}"
    )
    context = _get_execution_context(domain, problem, policy, config)
    grounding = context.grounding
    grounded_actions = grounding.grounded_actions
    sensing_actions = context.sensing_actions
    evaluator = context.evaluator
    true_observations = problem.hidden_predicates.copy() if problem.hidden_predicates else []
    sensing_actions_by_name: dict[str, list[Action]] = {}
    for sensing_action in sensing_actions:
        sensing_actions_by_name.setdefault(sensing_action.name, []).append(sensing_action)

    for i in range(len(true_observations) if true_observations else 1):
        if true_observations:
            log.info(f"True observations for run {i}: {true_observations[i]}")
        state = context.init
        for fact in context.init:
            for sensing_action in sensing_actions_by_name.get(observed_literal_to_action_name(fact), []):
                state = apply_action_effect(state, sensing_action, grounding)
        trace: dict[State, State] = dict()
        num_steps = 0
        actions_taken = []
        max_steps = config["policy_steps"]
        while not check_formula(state, problem.goal) and (max_steps <= 0 or num_steps < max_steps):
            if config["abort_on_cycle"]:
                if state in trace:
                    log.error("Cycle detected!")
                    cycle = []
                    while state not in cycle:
                        cycle.append(state)
                        state = trace[state]
                    raise CycleError(trace, cycle)
            debug = log.isEnabledFor(logging.DEBUG)
            if debug:
                log.debug("New state: %s", state_string(state))
            feature_eval = evaluator.evaluate(state)
            bool_feature_eval = bool_eval_from_eval(feature_eval)
            enabled_rules = {rule for rule in policy.rules if state_satisfies_rule_conds(bool_feature_eval, rule.conds)}
            if debug:
                log.debug("Enabled rules: %s", ",  ".join([str(r) for r in enabled_rules]))
            enabled_constraints = {
                constraint
                for constraint in policy.constraints
                if state_satisfies_rule_conds(bool_feature_eval, constraint.conds)
            }
            if debug:
                log.debug("Enabled constraints: %s", ",  ".join([str(c) for c in enabled_constraints]))
            if not enabled_rules:
                log.error("No rule enabled!")
                raise RuntimeError("No rule enabled!")
            found_rule = False
            for action in sorted(grounded_actions, key=lambda _: random.random()):
                if not check_formula(state, action.precondition):
                    continue
                succs = apply_action_effect_with_observations(state, action, grounding, sensing_actions, None)
                if debug:
                    log.debug(
                        "Action %s has %d successors: %s",
                        action_string(action),
                        len(succs),
                        ";\n ".join([state_string(s) for s in succs]),
                    )
                succs_evals = [evaluator.evaluate(succ) for succ in succs]
                succs_diffs = {eval_state_diff(feature_eval, succ_eval) for succ_eval in succs_evals}
                if debug:
                    log.debug("succs_evals: %s", succs_evals)
                    log.debug("succs_diffs:\n%s", ";".join([", ".join([str(d) for d in ds]) for ds in succs_diffs]))
                ok = True
                for constraint in enabled_constraints:
                    if constraint.effs & succs_diffs:
                        log.info("Constraint %s violated!", constraint)
                        ok = False
                        break
                if policy.state_constraints:
                    for bool_succs_eval in map(bool_eval_from_eval, succs_evals):
                        for state_constraint in policy.state_constraints:
                            violated = True
                            for feature, cond in state_constraint.conds.items():
                                if cond != bool_succs_eval[feature]:
                                    violated = False
                                    break
                            if violated:
                                log.info("State constraint %s violated!", state_constraint)
                                ok = False
                                break
                        if not ok:
                            break
                if not ok:
                    continue
                for rule in enabled_rules:
                    if debug:
                        log.debug("Checking rule %s", rule)
                    if rule.effs == succs_diffs or policy.type == PolicyType.CONSTRAINED and rule.effs & succs_diffs:
                        found_rule = True
                        if debug:
                            log.debug("Found matching rule:\n%s", rule)
                        log.info("Applying action %s", action_string(action))
                        if not true_observations:
                            new_state = get_next_state(succs, action)
                        else:
                            result = apply_action_effect_with_observations(state, action, grounding, sensing_actions, true_observations[i])
                            new_states, updated_obs = result
                            true_observations[i] = updated_obs
                            new_state = next(iter(new_states), None)
                        trace[state] = new_state
                        state = new_state
                        num_steps += 1
                        actions_taken.append(action_string(action))
                        break
                if found_rule:
                    break
            if not found_rule:
                log.error(f"No matching rule found for diff {succs_diffs}!")
                log.error("Enabled rules:\n  {}".format("\n  ".join([str(r) for r in enabled_rules])))
                raise RuntimeError("No matching rule found!")
        if not check_formula(state, problem.goal):
            log.error("Goal not reached!")
            raise RuntimeError("Goal not reached!")
        log.info("Goal reached!")
        log.info(f"actions taken: {actions_taken}")
        plans.append(actions_taken)
    return plans
