# Generalized FOND Planning

## Installation

There are two option to run `genfond`, in a local virtual env or in a container.

### Installing in a virtualenv

You can install all dependencies in a virtualenv managed by `poetry`:


1. Install `poetry`:
   ```
   pip install --user poetry
   ```
1. Install dependencies:
   ```
   poetry install --no-root
   ```
1. Activate a virtualenv shell (you will need to redo this every time you open a new terminal):
   ```
   poetry shell
   ```

You can then run all the scripts with the virtualenv python, e.g.:
```
python -m genfond -h
```

### Building a Container Image

Alternatively, you can build a container image with docker or podman:

```
docker build -t genfond .
```

You can then use a container to run all the scripts, e.g.:
```
docker run --rm -ti genfond python -m genfond -h
```

## Learning Policies

In the following, we assume you are using a local virtualenv, but all commands work similarly by prefixing `docker run --rm -ti genfond`, as shown above.

To learn a policy for a domain, run the following, e.g., for `acrobatics`:
```
python -m genfond domains/non-deterministic/acrobatics/{domain.pddl,p*.pddl}
```

There are multiple options, e.g., you can use the transition-based variant by specifing `--constraints trans`. See `python -m genfond -h` for a full list of options.

### One-shot solver

The main solver iteratively solves the given problems by incrementally adding problems to the training set and by iteratively increasing the maximal feature complexity. If you instead want to run the solver once for a given feature complexity on a set of problems, you can use the oneshot solver implemented in `genfond_oneshot.py`, e.g.,:
```
python genfond_oneshot.py --complexity 6 --max-cost 10 domains/non-deterministic/acrobatics/{domain.pddl,p0002*}
```

## Executing a policy

After learning a policy and writing it to a file (by writing a policy file with `--output <policyfile>`, both for the main solver and `genfond_oneshot.py`), you can execute the policy with `execute_policy.py`, e.g.,:
```
python execute_policy.py domains/non-deterministic/acrobatics/{domain.pddl,p0005.pddl} acrobatics.policy
```

### Benchmarking policy execution

`benchmark_execution.py` executes rule policies on the instances listed in a suite file, for every hidden world of their test sets, and reports the time per step. It fixes the random seed and the hash seed, so that the resulting plans can be compared between versions of the code:
```
python benchmark_execution.py benchmarks/execution_suite.json -o before.json
# change the code
python benchmark_execution.py benchmarks/execution_suite.json --reference before.json
```
With `--reference`, it exits with status 1 if any plan or error differs. `--profile` prints a cProfile summary per instance.
`benchmarks/reference_original.json` holds the results of the code before the execution speedups for `benchmarks/execution_suite.json` (plans must match, times are from one machine).

`benchmarks/successor_dump.py` prints digests of the successor states seen on a seeded random walk; run it on two checkouts and diff the outputs to check that successor generation is unchanged. `tests/test_execution_speedups.py` compares the optimized effect application and feature evaluation with straightforward implementations.

# Copyright

All rights reserved by the authors.

Upon publication, this project will be made publicly available and licensed under an open-source license.
