"""Benders decomposition by branch-and-cut (Section 4, Algorithm 1).

The main problem proposes x = [C | boundary states of charge]. Every subproblem, one per
configuration and day, returns its smallest possible violation phi and the duals of the
constraints that fix its copy of x. Where phi > 0, the main problem gets the feasibility cut

    0 >= phi + duals . (x - x^r).                                                         (29)

Gurobi solves the main problem ONCE; the cuts are added from its MIPSOL callback, which is
called for every proposal it wants to accept.
"""
import multiprocessing as mp
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .instance import HOURS_PER_DAY
from .operational_block import add_operational_block


# ---- main problem: boundary states of charge -------------------------------------------------
def add_boundary_soc(model, C, instance):
    """The state of charge at midnight between consecutive days. Equations (22)-(23).

    Returns E_b with shape (configurations * (days - 1), N): for each configuration, first the
    boundary between day 0 and 1, then the one between day 1 and 2, ...
    """
    n_boundaries, N = instance.n_days - 1, instance.n_nodes
    E_b = model.addMVar((len(instance.configurations) * n_boundaries, N), lb=0, name="E_b")
    model.addConstr(E_b <= C, name="boundary_soc_bounds")                                 # (22)
    for w in range(len(instance.configurations)):
        for b in range(1, n_boundaries):
            row = w * n_boundaries + b
            model.addConstr(E_b[row, :].sum() == E_b[row - 1, :].sum(),
                            name=f"boundary_soc_total[{w},{b}]")                          # (23)
    return E_b


# ---- subproblems -----------------------------------------------------------------------------
@dataclass
class SubproblemData:
    """What one subproblem needs. It is sent to a worker process, which builds the model."""
    configuration: object
    p: np.ndarray
    q: np.ndarray
    parameters: object
    columns: np.ndarray        # which entries of the main problem's x this subproblem depends on
    fix_start: bool            # does x hold this day's first state of charge?
    fix_end: bool              # does x hold the state of charge at the end of this day?
    warm_start_units: np.ndarray


def make_subproblem_data(instance, coupled):
    """One subproblem per (configuration, day). `coupled` includes the boundary SoC in x."""
    N, D = instance.n_nodes, instance.n_days
    warm_start = instance.candidates.astype(float)
    data = []
    for w, configuration in enumerate(instance.configurations):
        for d in range(D):
            hours = slice(d * HOURS_PER_DAY, (d + 1) * HOURS_PER_DAY)
            has_start, has_end = coupled and d > 0, coupled and d < D - 1

            def boundary(b):
                first = N + (w * (D - 1) + b) * N
                return np.arange(first, first + N)
            columns = [np.arange(N)]
            if has_start:
                columns.append(boundary(d - 1))
            if has_end:
                columns.append(boundary(d))
            data.append(SubproblemData(configuration, instance.p[hours], instance.q[hours],
                                       instance.parameters, np.concatenate(columns),
                                       has_start, has_end, warm_start))
    return data


class Subproblem:
    """Smallest violation of the grid limits on one day in one configuration, for a given x."""

    def __init__(self, data, env):
        N = data.p.shape[1]
        self.columns = data.columns
        self.model = model = gp.Model(env=env)
        model.Params.Threads = 1             # the subproblems run in parallel instead
        model.Params.Method = 1              # dual simplex: only the right-hand side changes
        model.Params.LPWarmStart = 1

        # Copies of the main problem's variables, fixed by (24) and (25). The duals of this one
        # constraint are pi (first N entries) and mu (the rest).
        x = model.addMVar(len(data.columns), lb=0, name="x")
        self.fixing = model.addConstr(x == np.zeros(len(data.columns)), name="fixing")

        C_hat = x[:N]
        block = add_operational_block(model, C_hat, data.configuration, data.p, data.q,
                                      data.parameters, soft_limits=True)
        if data.fix_start:
            model.addConstr(block.E[0, :] == x[N:2 * N], name="start_soc")
        if data.fix_end:
            model.addConstr(block.E[-1, :] == x[-N:], name="end_soc")
        model.setObjective(block.violation.current + block.violation.voltage, GRB.MINIMIZE)
        model.update()

        self.basis = None
        # Solve once at an arbitrary investment, so that the first real solve starts warm.
        boundaries = (len(data.columns) - N) // N
        units = data.warm_start_units
        self._solve(np.concatenate([units, np.tile(0.5 * units, boundaries)]))

    def _solve(self, x):
        model = self.model
        self.fixing.RHS = x
        if self.basis is not None:
            model.update()
            model.setAttr("VBasis", model.getVars(), self.basis[0])
            model.setAttr("CBasis", model.getConstrs(), self.basis[1])
        model.optimize()
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError(f"subproblem ended with Gurobi status {model.Status}")
        phi, duals = model.ObjVal, self.fixing.Pi.copy()
        # Keep only the basis for the next warm start: with thousands of subproblems in memory,
        # the rest of Gurobi's solution data would double the memory use.
        self.basis = (model.getAttr("VBasis", model.getVars()),
                      model.getAttr("CBasis", model.getConstrs()))
        model.reset(1)
        return phi, duals

    def solve(self, x):
        """(phi, duals) at the main problem's full proposal x."""
        return self._solve(x[self.columns])


@contextmanager
def subproblem_solver(data, n_workers):
    """Gives a function x -> [(phi, duals) per subproblem], backed by `n_workers` processes.

    Each worker builds its share of the models once and keeps them for the whole run.
    """
    n_workers = min(n_workers, len(data))
    if n_workers <= 1:
        with _silent_env() as env:
            subproblems = [Subproblem(d, env) for d in data]
            yield lambda x: [sp.solve(x) for sp in subproblems]
        return

    ctx = mp.get_context("spawn")
    shares = [range(w, len(data), n_workers) for w in range(n_workers)]
    workers, pipes = [], []

    def receive(pipe):
        try:
            answer = pipe.recv()
        except EOFError:
            raise RuntimeError("a worker process died (out of memory?)") from None
        if isinstance(answer, str):
            raise RuntimeError("a worker process failed:\n" + answer)
        return answer

    def solve_all(x):
        for pipe in pipes:
            pipe.send(x)
        results = [None] * len(data)
        for share, pipe in zip(shares, pipes):
            for i, result in zip(share, receive(pipe)):
                results[i] = result
        return results

    try:
        for share in shares:
            ours, theirs = ctx.Pipe()
            worker = ctx.Process(target=_worker, args=([data[i] for i in share], theirs),
                                 daemon=True)
            worker.start()
            theirs.close()
            workers.append(worker)
            pipes.append(ours)
        for pipe in pipes:
            receive(pipe)                    # every worker reports once its models are built
        yield solve_all
    finally:
        for pipe in pipes:
            pipe.close()                     # ends the worker's loop
        for worker in workers:
            worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()


def _worker(data, pipe):
    try:
        with _silent_env() as env:
            subproblems = [Subproblem(d, env) for d in data]
            pipe.send("".encode())           # ready
            while True:
                x = pipe.recv()
                pipe.send([sp.solve(x) for sp in subproblems])
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass                                 # the main process is done
    except Exception:
        pipe.send(traceback.format_exc())


@contextmanager
def _silent_env():
    with gp.Env(params={"OutputFlag": 0}) as env:
        yield env


# ---- branch-and-cut --------------------------------------------------------------------------
def solve_with_feasibility_cuts(model, instance, C, E_b, solve_subproblems, verbose=True):
    """Optimize the main problem, adding cuts (29) at every proposal.

    E_b is None for the daywise formulation. Returns a list with one record per proposal.
    """
    N = instance.n_nodes
    x_vars = C.tolist() + ([] if E_b is None else E_b.reshape(-1).tolist())
    data_columns = [d.columns for d in make_subproblem_data(instance, coupled=E_b is not None)]
    iterations, failure = [], []
    start = time.perf_counter()

    def callback(model, where):
        if where != GRB.Callback.MIPSOL or failure:
            return
        try:
            separate(model)
        except Exception as error:
            # Gurobi ignores exceptions in a callback and would go on without the cuts, that is,
            # accept an investment that was never checked. Stop instead.
            failure.append(error)
            model.terminate()

    def separate(model):
        proposal = np.array(model.cbGetSolution(x_vars))
        x = clean_proposal(proposal, instance)
        results = solve_subproblems(x)
        tolerance = model.Params.FeasibilityTol
        cuts = 0
        for columns, (phi, duals) in zip(data_columns, results):
            # Only submit a cut that the proposal violates by more than Gurobi's tolerance.
            # Handing over a satisfied one makes Gurobi reject the proposal anyway.
            if phi + duals @ (proposal[columns] - x[columns]) > tolerance:
                cut = gp.LinExpr(duals.tolist(), [x_vars[k] for k in columns])
                model.cbLazy(cut <= duals @ x[columns] - phi)                             # (29)
                cuts += 1
        iterations.append({
            "units": int(round(x[:N].sum() / instance.unit_size)),
            "violation": sum(phi for phi, _ in results), "cuts": cuts,
            "lower_bound": model.cbGet(GRB.Callback.MIPSOL_OBJBND),
            "seconds": time.perf_counter() - start})
        if verbose:
            it = iterations[-1]
            print(f"proposal {len(iterations):3d}: {it['units']:4d} units, "
                  f"violation {it['violation']:10.4g}, {cuts:4d} cuts, {it['seconds']:7.1f} s")

    model.Params.LazyConstraints = 1
    model.optimize(callback)
    if failure:
        raise failure[0]
    return iterations


def clean_proposal(proposal, instance):
    """Remove solver tolerances from the main problem's proposal before it fixes a subproblem.

    The main problem satisfies its constraints up to 1e-6. Passed on as is, that noise can make
    a subproblem infeasible, although the storage could simply stay idle. The cuts remain valid:
    a cut (29) is valid wherever it was generated.
    """
    N = instance.n_nodes
    unit = instance.unit_size
    C = np.maximum(np.rint(proposal[:N] / unit), 0) * unit          # whole units
    if len(proposal) == N:
        return C
    n_boundaries = instance.n_days - 1
    E_b = np.clip(proposal[N:].reshape(-1, n_boundaries, N), 0, C)  # (22) exactly
    E_b[E_b < 1e-6 * unit] = 0
    for w in range(len(E_b)):
        # (23) exactly. The storage units together can neither gain nor lose energy, so a day
        # whose two totals differ by even 1e-7 is infeasible. Spread the difference over the
        # nodes that have room for it.
        total = E_b[w].sum(axis=1).mean()
        for b in range(n_boundaries):
            missing = total - E_b[w, b].sum()
            room = C - E_b[w, b] if missing > 0 else E_b[w, b].copy()
            if missing != 0 and room.sum() >= abs(missing):
                E_b[w, b] = np.clip(E_b[w, b] + missing * room / room.sum(), 0, C)
    return np.concatenate([C, E_b.ravel()])
