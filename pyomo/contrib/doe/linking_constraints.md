# Linking constraints and symmetry breaking in `optimize_experiments`

`DesignOfExperiments.optimize_experiments` designs several experiments at
once. This note describes the two features that act *across* those
experiments:

- **Linking constraints** couple the experiments, e.g., a resource budget
  over the whole campaign or a setting that must be the same in every
  experiment. They are part of the design problem and change its optimum.
- **Symmetry breaking** orders interchangeable experiments. It does not
  change the optimum; it removes equivalent copies of each design.

Both are supported with the finite-difference and `pynumero` gradient
methods.

## Linking constraints

### Interface

Pass a callable, or a list of callables, as `linking_constraints`:

```python
doe.optimize_experiments(linking_constraints=rule)
doe.optimize_experiments(n_exp=3, linking_constraints=[rule_1, rule_2])
```

Each callable has the signature `rule(block, experiments)`:

| Argument | Meaning |
|---|---|
| `block` | An empty Pyomo `Block`. Add `Constraint` components (and any `Var`, `Param`, or `Expression` they need) to it. |
| `experiments` | List with one model per experiment, in order. `experiments[k]` has the component names of the model returned by `get_labeled_model()`, so `experiments[k].hour` is the `hour` variable of experiment `k`. |

A callable may add any number of constraints, scalar or indexed. All
callables of a list write to the same block, so component names must be
unique across them.

### Example

Two experiments of the Rooney-Biegler model, with at most 8 hours in
total:

```python
import pyomo.environ as pyo
from pyomo.contrib.doe import DesignOfExperiments
from pyomo.contrib.parmest.examples.rooney_biegler.rooney_biegler import (
    RooneyBieglerExperiment,
)


def total_hours(b, exps):
    b.budget = pyo.Constraint(expr=sum(e.hour for e in exps) <= 8)


experiments = [
    RooneyBieglerExperiment(data={"hour": hour, "y": 10.0}, measure_error=0.1)
    for hour in (2.0, 5.0)
]
doe = DesignOfExperiments(
    experiment=experiments, objective_option="determinant", step=1e-2
)
doe.optimize_experiments(linking_constraints=total_hours)

scenario = doe.results["solution"]["param_scenarios"][0]
print([exp["design"] for exp in scenario["experiments"]])
# [[1.4820], [6.5180]]            (without the budget: [[1.9322], [10.0]])
print(scenario["linking_constraints"])
# [{'name': 'budget', 'lower_bound': None, 'upper_bound': 8, 'value': 8.0}]
```

### Common patterns

```python
def link(b, exps):
    n = len(exps)

    # total of an input over all experiments
    b.budget = pyo.Constraint(expr=sum(e.CA0 for e in exps) <= 100)

    # same value in every experiment
    b.same_T = pyo.Constraint(
        range(1, n), rule=lambda b, k: exps[k].T == exps[0].T
    )

    # minimum spacing between consecutive experiments
    b.min_gap = pyo.Constraint(
        range(1, n), rule=lambda b, k: exps[k].T - exps[k - 1].T >= 10
    )

    # total of a named Expression of the experiment model
    b.cost = pyo.Constraint(expr=sum(e.reagent_cost for e in exps) <= 50)
```

### Behavior

- **Location.** The constraints are on
  `model.param_scenario_blocks[s].linking_cons`.
- **Initialization solve.** The experiment inputs are fixed in the
  initialization solve, so the linking constraints are deactivated there
  and reactivated for the optimization.
- **Infeasible start.** A starting design that violates a linking
  constraint is not an error. A warning names the constraint and the
  violation, and the optimization starts from that point.
- **LHS initialization.** When the linking constraints involve experiment
  inputs only, the Latin hypercube screening keeps only combinations of
  candidates that satisfy them. If no combination does, a warning is issued
  and the best unconstrained combination is used. If the constraints
  involve other variables, they are not considered in the screening (with a
  warning).
- **State variables.** A linking constraint on state variables holds at the
  nominal parameter values only.
- **Empty callable.** A warning is issued if the callables add no
  constraint.

### Results

| Key | Content |
|---|---|
| `results["solution"]["param_scenarios"][s]["linking_constraints"]` | List with `name`, `lower_bound`, `upper_bound`, and `value` (constraint body at the solution) of each linking constraint. |
| `results["initialization"]["satisfies_linking_constraints"]` | LHS initialization only: whether the selected starting designs satisfy the linking constraints. |
| `results["warnings"]` | Includes the infeasible-start and LHS warnings above. |

## Symmetry breaking

`n_exp` interchangeable experiments give `n_exp!` equivalent copies of
every design. `optimize_experiments` removes them by ordering the
experiments by one experiment input:

```
exp[k-1].primary_var <= exp[k].primary_var,   k = 1, ..., n_exp - 1
```

### Interface

| What | How |
|---|---|
| Which input orders the experiments | Mark it in the `sym_break_cons` Suffix of the experiment model. Without a marker, the first experiment input is used (with a warning). |
| Whether to order the experiments | `symmetry_breaking` argument of `optimize_experiments`. Default `True`. |

```python
# in label_experiment()
m.sym_break_cons = pyo.Suffix(direction=pyo.Suffix.LOCAL)
m.sym_break_cons[m.T] = None

# turn the ordering off
doe.optimize_experiments(symmetry_breaking=False)
```

The choice is reported in `results["experiment_ordering"]` as `enabled`,
`design_variable`, and `chosen_by` (`"user"` or `"auto"`).

The ordering constraints stay active in the initialization solve. Give the
starting designs in ascending order of the primary variable; otherwise that
solve is infeasible.

### When to pass `symmetry_breaking=False`

The ordering is only valid when the experiments are interchangeable. Turn
it off when

- the `experiment` list holds different experiments (different models,
  measurements, or measurement errors), or
- a linking constraint does not treat all experiments alike, e.g., it
  involves only some of them or weights them differently.

In these cases the ordering can exclude the optimal design.

### Only one input orders the experiments

Ordering by one input keeps exactly one of the `n_exp!` copies of a design,
so there is nothing left for a second ordering to remove. Ordering a second
input as well excludes valid designs. For two experiments with inputs
`(1, 5)` and `(2, 3)`, sorting by the first input leaves the second as
5, 3; no relabeling satisfies both orderings, so this design would become
infeasible.

If several inputs are marked in `sym_break_cons`, the first is used and a
warning is issued.

The one case a single ordering does not resolve is a tie: two experiments
with the same value of the primary variable can still be swapped. This
leaves a duplicate solution, not a wrong one.

### Interaction with linking constraints

An input that a linking constraint sets equal in two experiments cannot
order them.

| Situation | Result |
|---|---|
| The input is marked in `sym_break_cons` | `ValueError`. Mark another input, or pass `symmetry_breaking=False`. |
| The input would have been chosen automatically | The next experiment input is used. |
| Every input is set equal | No ordering constraints are added (with a warning). |

The check recognizes a linking equality that reduces to
`a*x - a*y == 0`, with `x` and `y` the same input of two experiments,
however it is written (`x == y`, `3*x - 3*y == 0`, `x + 2 == y + 2`). It
does not recognize an equality imposed indirectly, e.g., through a third
variable or a nonlinear expression. Such a model is still correct; the
ordering constraint is only redundant.

## Limitations

- LHS screening assigns candidates to experiments in arbitrary order, so it
  is meant for linking constraints that are symmetric in the experiments
  (sums, equalities).
- Linking constraints have not been tested with the grey-box objectives.
- An equality on the primary variable between only some of the experiments
  is reported as above, but the remaining experiments are then no longer
  interchangeable; use `symmetry_breaking=False`.

## Tests

The tests compare against hardcoded optima of the Rooney-Biegler model
(D-optimality, `hour` in [1, 10]); each value is also checked against the
closed-form FIM in the test.

| Case | Hours | log10 det(FIM) | Test |
|---|---|---|---|
| No linking constraint | 1.9322, 10 | 6.02815 | `test_optimize_experiments_symmetry_breaking_false` |
| `sum(hour) <= 8` | 1.4820, 6.5180 | 5.82995 | `test_optimize_experiments_linking_callback_matches_grid_search` |
| `sum(hour) <= 8` and `hour[1] - hour[0] >= 6` | 1, 7 | 5.75881 | `test_optimize_experiments_linking_callback_list` |
| `hour[1] == hour[0]` (with prior FIM) | 10, 10 | 6.17394 | `test_optimize_experiments_linking_equality_moves_ordering_variable` |
| `hour[1] == hour[0] + 2` (with prior FIM) | 8, 10 | 6.14957 | `test_optimize_experiments_unrecognized_links_keep_ordering_variable` |

These are in `tests/test_doe_solve.py`. Argument checks, the `ValueError`
above, and the equality check are tested in `tests/test_doe_errors.py`.
