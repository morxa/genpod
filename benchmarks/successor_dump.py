"""Dump the successors seen on seeded random walks, to compare two versions of successor generation.

Usage (run once per checkout, then diff the outputs):
    PYTHONPATH=<checkout> python benchmarks/successor_dump.py DOMAIN PROBLEM TEST_SET [--steps N] [--seed S]

For every step of a random walk, it prints one line per applicable action with a digest of the set of
successor states (all observation outcomes) and of the successor under the true observations of the
first hidden world. The walk follows the true-observation successor of an action chosen at random, so
two versions produce the same walk as long as their successors agree.
"""

import argparse
import contextlib
import hashlib
import io
import logging
import os
import random
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import pddl  # noqa: E402

from genfond.ground import Grounding  # noqa: E402
from genfond.state_space_generator import (  # noqa: E402
    apply_action_effect,
    apply_action_effect_with_observations,
    check_formula,
    convert_sensing_model_to_actions,
    observed_literal_to_action_name,
)
from genfond.translate_domain import K_Translator  # noqa: E402
from genfond.util import parse_hidden_state_predicates  # noqa: E402


def digest_state(state) -> str:
    return hashlib.sha1("|".join(sorted(str(a) for a in state)).encode()).hexdigest()[:12]


def digest_states(states) -> str:
    return hashlib.sha1("|".join(sorted(digest_state(s) for s in states)).encode()).hexdigest()[:12]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("domain")
    parser.add_argument("problem")
    parser.add_argument("test_set")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.CRITICAL)

    domain = pddl.parse_domain(args.domain)
    problem = pddl.parse_problem(args.problem)
    translator = K_Translator(domain, [problem], parse_hidden_state_predicates([args.test_set]))
    domain, problem = translator.translated_domain, translator.translated_problems[0]
    with contextlib.redirect_stdout(io.StringIO()):
        grounding = Grounding(domain, problem)
    sensing_actions = convert_sensing_model_to_actions(
        grounding.grounded_sensing_models, grounding.grounded_observable_variables
    )
    true_obs = set(problem.hidden_predicates[0]) if problem.hidden_predicates else None

    state = problem.init
    for fact in problem.init:
        for sensing_action in sensing_actions:
            if observed_literal_to_action_name(fact) == sensing_action.name:
                state = apply_action_effect(state, sensing_action, grounding)
    print(f"init {digest_state(state)} atoms={len(state)}")

    rng = random.Random(args.seed)
    for step in range(args.steps):
        applicable = [a for a in grounding.grounded_actions if check_formula(state, a.precondition)]
        if not applicable:
            print(f"step {step}: no applicable action")
            break
        true_succs = {}
        for action in applicable:
            name = f'{action.name}({",".join(str(p) for p in action.parameters)})'
            all_succs = apply_action_effect_with_observations(state, action, grounding, sensing_actions, None)
            line = f"step {step} {name}: all={digest_states(all_succs)} n={len(all_succs)}"
            if true_obs is not None:
                succs, new_obs = apply_action_effect_with_observations(
                    state, action, grounding, sensing_actions, set(true_obs)
                )
                true_succs[name] = (succs, new_obs)
                line += f" true={digest_states(succs)} obs={digest_states([frozenset(new_obs)])}"
            print(line)
        chosen = sorted(true_succs or [f'{a.name}({",".join(str(p) for p in a.parameters)})' for a in applicable])
        name = chosen[rng.randrange(len(chosen))]
        if true_obs is None:
            break
        succs, true_obs = true_succs[name]
        if not succs:
            print(f"step {step}: no successor for {name}")
            break
        state = sorted(succs, key=digest_state)[0]
        print(f"step {step} -> {name} {digest_state(state)}")


if __name__ == "__main__":
    main()
