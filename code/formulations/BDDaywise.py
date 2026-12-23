"""BD-Daywise (Section 5): Benders decomposition of Monolithic-Daywise.

BD-Coupled without the boundary states of charge: the subproblems of consecutive days no longer
share anything but the investment, and the main problem has one variable per candidate node.
A relaxation: check the investment with `primitives.evaluation.operate`.
"""
from . import BDCoupled


def build_main_problem(instance, env=None):
    return BDCoupled.build_main_problem(instance, env, coupled=False)


def solve(instance, time_limit=None, n_workers=None, verbose=True):
    """Returns an `Investment`. `n_workers` processes solve the subproblems (default: all cores)."""
    return BDCoupled.solve(instance, time_limit, n_workers, verbose, coupled=False)
