"""Benchmark rule-policy execution and check that it stays equivalent.

Runs execute_rule_policy on each instance of a suite with a fixed random seed and records,
for every hidden world of the test set, the plan or the error, plus the wall time.

Usage:
    python benchmark_execution.py SUITE.json -o RESULTS.json [--reference REF.json] [--profile]

SUITE.json is a list of objects with the keys
    name, domain, problem, test_set, policy
and optionally
    worlds  (only run the first N hidden worlds of the test set).

With --reference, the plans and errors are compared against a previous result file and the
script exits with status 1 if any of them differ.
"""

import argparse
import cProfile
import json
import logging
import os
import pickle
import pstats
import random
import sys
import time

HASH_SEED = "0"

if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
    # Set iteration order depends on string hashes; fix it so runs are comparable.
    os.environ["PYTHONHASHSEED"] = HASH_SEED
    os.execv(sys.executable, [sys.executable] + sys.argv)

import pddl  # noqa: E402

from genfond.config_handler import ConfigHandler  # noqa: E402
from genfond.execute_rule_policy import execute_rule_policy  # noqa: E402
from genfond.translate_domain import K_Translator  # noqa: E402
from genfond.util import parse_hidden_state_predicates  # noqa: E402


def run_instance(spec: dict, seed: int, profile: bool) -> dict:
    with open(spec["policy"], "rb") as f:
        policy = pickle.load(f)
    domain = pddl.parse_domain(spec["domain"])
    problem = pddl.parse_problem(spec["problem"])
    hidden = parse_hidden_state_predicates([spec["test_set"]])
    translator = K_Translator(domain, [problem], hidden)
    domain = translator.translated_domain
    problems = translator.translated_problems
    if spec.get("worlds"):
        problems = problems[: spec["worlds"]]
    config = ConfigHandler(None, "rule", {})
    worlds = []
    profiler = cProfile.Profile() if profile else None
    total_start = time.perf_counter()
    for translated in problems:
        random.seed(seed)
        start = time.perf_counter()
        if profiler:
            profiler.enable()
        try:
            plans = execute_rule_policy(domain, translated, policy, config)
            result = {"plans": plans, "error": None}
        except Exception as e:  # noqa: BLE001 - record every failure mode for comparison
            result = {"plans": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        if profiler:
            profiler.disable()
        result["time"] = time.perf_counter() - start
        result["steps"] = sum(len(p) for p in result["plans"]) if result["plans"] else None
        worlds.append(result)
    if profiler:
        stats = pstats.Stats(profiler, stream=sys.stderr)
        print(f"===== profile {spec['name']}", file=sys.stderr)
        stats.sort_stats("cumulative").print_stats(30)
    return {"worlds": worlds, "time": time.perf_counter() - total_start}


def compare(results: dict, reference: dict) -> list[str]:
    mismatches = []
    for name, ref in reference.items():
        if name not in results:
            continue
        got = results[name]
        for i, (r, g) in enumerate(zip(ref["worlds"], got["worlds"])):
            if r["plans"] != g["plans"] or r["error"] != g["error"]:
                mismatches.append(
                    f"{name} world {i}: expected plans={r['plans']} error={r['error']}, "
                    f"got plans={g['plans']} error={g['error']}"
                )
        if len(ref["worlds"]) != len(got["worlds"]):
            mismatches.append(f"{name}: {len(ref['worlds'])} worlds in reference, {len(got['worlds'])} now")
    return mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", help="JSON file listing the instances")
    parser.add_argument("-o", "--output", help="write results to this JSON file")
    parser.add_argument("--reference", help="compare plans and errors with this result file")
    parser.add_argument("--only", nargs="*", help="only run the instances with these names")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", action="store_true", help="print a cProfile summary per instance to stderr")
    args = parser.parse_args()
    logging.basicConfig(level=logging.CRITICAL)

    with open(args.suite) as f:
        suite = json.load(f)
    if args.only:
        suite = [s for s in suite if s["name"] in args.only]

    results = {}
    for spec in suite:
        res = run_instance(spec, args.seed, args.profile)
        results[spec["name"]] = res
        solved = sum(1 for w in res["worlds"] if w["error"] is None)
        steps = sum(w["steps"] or 0 for w in res["worlds"])
        per_step = res["time"] / steps if steps else float("nan")
        print(
            f"{spec['name']:30s} solved {solved}/{len(res['worlds'])}  "
            f"time {res['time']:8.2f}s  steps {steps:5d}  {per_step * 1000:9.1f} ms/step",
            flush=True,
        )

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=1)

    if args.reference:
        with open(args.reference) as f:
            reference = json.load(f)
        mismatches = compare(results, reference)
        if mismatches:
            print(f"{len(mismatches)} MISMATCHES:")
            for m in mismatches:
                print("  " + m)
            sys.exit(1)
        print("All plans and errors match the reference.")


if __name__ == "__main__":
    main()
