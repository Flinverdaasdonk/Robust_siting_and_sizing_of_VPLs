"""Monolithic-Daywise (Section 5): Monolithic-Coupled with a separate state of charge per day.

The only difference is that (5)-(6) become (30)-(31). A relaxation: an investment found with it
may be infeasible over the coupled horizon. Check it with `primitives.evaluation.operate`.
"""
from . import MonolithicCoupled


def build(instance, min_units=None, env=None):
    return MonolithicCoupled.build(instance, min_units, env, daywise=True)


def solve(instance, time_limit=None, n_workers=None, min_units=None, verbose=True):
    """Returns an `Investment`. `n_workers` is the number of threads Gurobi may use."""
    return MonolithicCoupled.solve(instance, time_limit, n_workers, min_units, verbose,
                                   daywise=True)
