"""Regression tests for the faster policy execution: results must equal the straightforward implementation."""

import contextlib
import io
import os.path
import random

import pddl
import pytest
from dlplan.core import SyntacticElementFactory
from pddl.logic import Predicate
from pddl.logic.base import And, Not
from pddl.logic.effects import When

from genfond.config_handler import ConfigHandler
from genfond.execute_rule_policy import _FeatureEvaluator, _get_dlplan_state
from genfond.feature_generator import construct_instance_info, construct_vocabulary_info
from genfond.ground import Grounding, inverse_literal
from genfond.state_space_generator import (
    apply_action_effect_with_observations,
    apply_effect,
    check_formula,
    convert_sensing_model_to_actions,
)
from genfond.translate_domain import K_Translator
from genfond.util import parse_hidden_state_predicates

POD = os.path.join(os.path.dirname(__file__), "..", "domains", "partially-observable-deterministic")

INSTANCES = [
    ("binary-search", "d.pddl", "p05.pddl", "p05_test.pddl"),
    ("colorballs", "d.pddl", "p2-1.pddl", "p2-1_test.pddl"),
    ("colorballs", "d2.pddl", "p2-2_d2.pddl", "p2-2_test.pddl"),
    ("localize", "d.pddl", "p3.pddl", "p3_test.pddl"),
    ("lightbulbs", "d.pddl", "p2.pddl", "p2_hidden.pddl"),
    ("k-wumpus", "d.pddl", "p3.pddl", "p3_hidden.pddl"),
    ("wumpus", "d_no_pit.pddl", "p2_no_pit.pddl", "p2_no_pit_hidden.pddl"),
    ("omelette", "d.pddl", "p3.pddl", "p3_hidden.pddl"),
]


def load(name, domain_file, problem_file, hidden_file):
    path = os.path.join(POD, name)
    domain = pddl.parse_domain(os.path.join(path, domain_file))
    problem = pddl.parse_problem(os.path.join(path, problem_file))
    translator = K_Translator(domain, [problem], parse_hidden_state_predicates([os.path.join(path, hidden_file)]))
    domain, problem = translator.translated_domain, translator.translated_problems[0]
    with contextlib.redirect_stdout(io.StringIO()):
        grounding = Grounding(domain, problem)
    sensing_actions = convert_sensing_model_to_actions(
        grounding.grounded_sensing_models, grounding.grounded_observable_variables
    )
    return domain, problem, grounding, sensing_actions


def random_walk_states(problem, grounding, sensing_actions, steps=8, seed=0):
    """All successors (all observation outcomes) of all applicable actions along a random walk."""
    rng = random.Random(seed)
    state = problem.init
    states = [state]
    for _ in range(steps):
        succs = []
        for action in grounding.grounded_actions:
            if check_formula(state, action.precondition):
                succs.extend(apply_action_effect_with_observations(state, action, grounding, sensing_actions, None))
        if not succs:
            break
        states.extend(succs)
        state = sorted(succs, key=lambda s: sorted(str(a) for a in s))[rng.randrange(len(succs))]
    return states


# The implementation of apply_effect and complement_literal before they were optimized.
def reference_complement_literal(literal, grounding, state):
    state_vars = grounding.grounded_state_variables | grounding.grounded_observable_variables
    if literal.name.startswith("K_pos_"):
        for key, var in state_vars.items():
            if literal in var:
                complements = var - {literal}
                return {inverse_literal(c) for c in complements}
        return set()
    elif literal.name.startswith("K_neg_") and state:
        for key, var in state_vars.items():
            if inverse_literal(literal) in var and literal not in var:
                complements = var - {inverse_literal(literal)}
                not_x_in_state = {c for c in complements if inverse_literal(c) in state}
                if len(complements) - len(not_x_in_state) == 1:
                    return complements - not_x_in_state
        return set()


def reference_apply_effect(state, effect, grounding):
    if isinstance(effect, And):
        new_state = state
        for sub_effect in effect.operands:
            if isinstance(sub_effect, When):
                if check_formula(state, sub_effect.condition):
                    new_state = reference_apply_effect(new_state, sub_effect.effect, grounding)
            else:
                new_state = reference_apply_effect(new_state, sub_effect, grounding)
        return new_state
    elif isinstance(effect, Predicate):
        if effect.name == "K_pos_EqualTo" and effect.terms[0] == effect.terms[1]:
            return state
        if effect in state:
            return state
        all_effects = {effect} | reference_complement_literal(effect, grounding, state)
        new_state = state
        for e in all_effects:
            if inverse_literal(e) in state:
                new_state = set(f for f in new_state if f != inverse_literal(e))
        return frozenset(new_state | all_effects)
    elif isinstance(effect, Not):
        return frozenset(f for f in state if f != effect.argument)
    elif isinstance(effect, When):
        if check_formula(state, effect.condition):
            return reference_apply_effect(state, effect.effect, grounding)
        return state
    raise ValueError(f"Unsupported effect {effect}")


@pytest.mark.parametrize("instance", INSTANCES, ids=lambda i: f"{i[0]}-{i[2]}")
def test_apply_effect_matches_reference(instance):
    _, problem, grounding, sensing_actions = load(*instance)
    states = random_walk_states(problem, grounding, sensing_actions, steps=5)
    checked = 0
    for state in states[:30]:
        for action in list(grounding.grounded_actions) + sensing_actions:
            if action in grounding.grounded_actions and not check_formula(state, action.precondition):
                continue
            assert apply_effect(state, action.effect, grounding) == reference_apply_effect(
                state, action.effect, grounding
            ), f"{action.name}{action.parameters}"
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("instance", INSTANCES, ids=lambda i: f"{i[0]}-{i[2]}")
def test_feature_evaluator_matches_full_state(instance):
    domain, problem, grounding, sensing_actions = load(*instance)
    config = ConfigHandler(None, "rule", {})
    vocabulary = construct_vocabulary_info(domain, config)
    factory = SyntacticElementFactory(vocabulary)
    features = {}
    for predicate in vocabulary.get_predicates():
        name, arity = predicate.get_name(), predicate.get_arity()
        if arity == 0:
            feature = f"b_nullary({name})"
            features[feature] = factory.parse_boolean(feature)
        else:
            feature = f"n_count(c_primitive({name},0))"
            features[feature] = factory.parse_numerical(feature)
        if arity == 2:
            feature = f"n_count(r_primitive({name},0,1))"
            features[feature] = factory.parse_numerical(feature)
    evaluator = _FeatureEvaluator(
        vocabulary, domain, problem, features, config, grounding, list(grounding.grounded_actions) + sensing_actions
    )
    assert evaluator.static_instance is not None
    instance, mapping = construct_instance_info(vocabulary, domain, problem, 0, config)
    for state in random_walk_states(problem, grounding, sensing_actions):
        dynamic = state - evaluator.static_atoms
        assert len(state) - len(dynamic) == len(evaluator.static_atoms), "static atom missing from a state"
        full_state = _get_dlplan_state(instance, mapping, problem, state, config)
        expected = {f: feature.evaluate(full_state) for f, feature in features.items()}
        assert evaluator.evaluate(state) == expected
