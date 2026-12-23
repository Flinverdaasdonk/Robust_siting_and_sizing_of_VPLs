# Robust siting and sizing of virtual power lines

Code, data and results of the paper

*Robust Siting and Sizing of Virtual Power Lines for Congestion Management in Medium-Voltage Grids under Multiple Grid Configurations: A Benders > Decomposition Approach.*
by
F. Verdaasdonk, M. Walter, M. Vlasiou, J. Hurink, G. Hoogsteen.

The paper presents several formulations to solve the siting and sizing of storage devices used as virtual power lines, while considering multiple grid configurations.

The repo gives the various formulations (see /code and /examples), as well as the results of the experiments.

Note: This repo is an extract of the original research codebase. This extraction was necessary because, as research goes, the codebase was full of other formulations, experiments, unused configs, and variations. The extraction was done by Claude (by Anthropic). 

## Getting started

Python 3.11 or newer, and a [Gurobi licence](https://www.gurobi.com/academia/academic-program-and-licenses/)
(free for academics). The size-limited licence that comes with `pip install gurobipy` is too small for these models.

```bash
pip install -r requirements.txt
jupyter lab examples/01_monolithic_coupled.ipynb
```

On Windows, run `git config --global core.longpaths true` before cloning: some result paths are long.

Without a notebook, from the root of the repository:

```python
import sys; sys.path.insert(0, "code")
from primitives.instance import load_instance
from formulations import BDDaywise

if __name__ == "__main__":          # the Benders formulations start worker processes
    instance = load_instance("experiment_computational_scaling/data", ["w0", "w1"], case="1G7D", days=4)
    print(BDDaywise.solve(instance, time_limit=3600, n_workers=4))
```

## Where to find what

| | |
|---|---|
| `examples/` | two small notebooks: one configuration with Monolithic-Coupled, and four configurations with BD-Daywise |
| `code/formulations/` | the four formulations, each with a `solve(instance, ...)` |
| `code/primitives/` | what they are built from |
| `experiment_value_of_robust_siting/` | data, results and figures of Section 7 |
| `experiment_computational_scaling/` | data, results and tables of Section 8 |

Comments in the code give the equation numbers of the paper.

| paper | file |
|---|---|
| Monolithic formulation (Section 3) | `code/formulations/MonolithicCoupled.py` |
| — investment, (1)-(4) | `code/primitives/investment.py` |
| — storage, power flow and grid limits, (5)-(21) | `code/primitives/operational_block.py` |
| Benders decomposition (Section 4) | `code/formulations/BDCoupled.py` |
| — subproblems, cut (29) and callback | `code/primitives/benders.py` |
| Daywise relaxation (Section 5) | `code/formulations/MonolithicDaywise.py`, `BDDaywise.py` |
| Case study: limits, candidate nodes (Section 6) | `code/primitives/instance.py` |
| Evaluating and repairing an investment (Section 7) | `code/primitives/evaluation.py` |

## Data

**All grids and load profiles come from [SimBench](https://simbench.de), and the credit for them belongs to its authors.** This
repository only contains the subset that the paper uses, preprocessed and included for convenience. If you use the
data, please cite [Meinecke et al. (2020)](https://doi.org/10.3390/en13123290). `DATA_LICENSE.md` gives the full
reference, the licence and what we changed.

We use the present-day grids (SimBench stage 0) with the load profiles of the day after tomorrow (stage 2):

| experiment | grids | profiles |
|---|---|---|
| value of robust siting, all sub-experiments | `1-MV-semiurb--0-no_sw` (S0) | `1-MV-semiurb--2-no_sw` (S2) |
| computational scaling, `1G*` | S0 | S2 |
| computational scaling, `2G*` | S0 and `1-MV-rural--0-no_sw` (R0) | S2 and `1-MV-rural--2-no_sw` (R2) |
| computational scaling, `3G*` | S0, R0 and `1-MV-comm--0-no_sw` (C0) | S2, R2 and `1-MV-comm--2-no_sw` (C2) |

`simbench_reference_names.json` holds the same information, and `simbench_source.json` in each `data/` folder adds which
node ids belong to which grid.

- **Grid configurations** are named `w0`, `w1`, ... after ω₀, ω₁, ... in the paper. In `w0` all switchable cables are
  open, and in `wF` all are closed. `configurations*.csv` lists the closed cables of each, as pairs of node ids.
- **`grids/*.json`**: one grid per configuration, in the column layout of
  [power-grid-model](https://github.com/PowerGridModel/power-grid-model), in SI units. Open cables are left out,
  and cable capacitances are zero, as in the paper.
- **`p_profiles`, `q_profiles`**: hourly active and reactive load in kW and kvar, one column per node id, positive =
  consumption.
- **Scaling cases** are named by size: `2G14D` is 2 MV grids and 14 days. A case with *g* grids has 4^*g* configurations.
- The current limits in the files are the original ones. The halving described in Section 6 happens in `load_instance`.

In the code and in the results, a node is identified by its **position** in the sorted list of node ids, starting at 0.

## Results

Each experiment has a `summary.csv` with one row per run, and that is the place to start. Its `folder` column (value
of robust siting) or `case` and `formulation` columns (scaling) point to the run. A run folder holds `results.json`,
Gurobi's log where one was written, and the full configuration of the original run in `.hydra/`.

```bash
python experiment_value_of_robust_siting/make_figures.py
python experiment_computational_scaling/make_tables.py
```

rebuild the figures and tables from the summaries, without solving anything.

| `experiment_value_of_robust_siting/results/` | question | folders |
|---|---|---|
| `exp0a_no_storage_congestion` | how large are the violations without storage? | `<configuration>` |
| `exp0b_single_scenario_installed_units` | how many units are needed? For each single configuration, and for the seven robust sets such as `w21-36` | `<investment>` |
| `exp1_remaining_congestion` | which violations remain if an investment is used in another configuration? | `<investment>/<evaluated on>` |
| `exp2_repair_cost_permissive` | how many units must be added, at any candidate node? | `<investment>/<evaluated on>` |
| `exp3_repair_cost_restricted` | the same, but only at nodes that already have storage | `<investment>/<evaluated on>` |

### Reading the original files

The run folders are output of the original code. Only the path of its installation folder was replaced, by
`/path/to/original_codebase`. That code uses some other names:

- **`extensive` means monolithic**; `benders` means Benders decomposition.
- `c05` or `#05` is `w5`. `stochA`, `stochB`, `stochC` and `stochD` are `w21-24`, `w25-28`, `w29-32` and `w33-36`, and
  combinations such as `stochAB` are `w21-28`.
- `gamma_n` is the number of units per node. "Scenario" and "topology" both mean grid configuration.
- In `.hydra/`, *coupled* and *daywise* follow from two settings together:

  | | `uncouple_capacity_every_nth_timestep` | `benders_link_soc_across_days` |
  |---|---|---|
  | Monolithic-Coupled | 0 | not used |
  | Monolithic-Daywise | 24 | not used |
  | BD-Coupled | 0 | true |
  | BD-Daywise | 0 | false |

  BD-Daywise needs no uncoupling, because it has a separate subproblem for each day anyway.

### Good to know

- Exp2 and exp3 have no folder for a pair that is already feasible without a repair. `summary.csv` lists those pairs with
  status `FEASIBLE_ZERO` and 0 added units.
- Four robust investments were attempted with both the monolithic and the Benders formulation. The run used in the paper is
  the main folder, and the other is in `other_attempt/`.
- Two investments reached their time limit before optimality was proven: `w34` (4 hours; 153 units, lower bound 152) and `w21-36`
  (24 hours; 161 units, lower bound 160).
- Four scaling runs ran out of memory and left no folder: both monolithic formulations on `3G28D` and `3G42D`.
- BD-Coupled on `3G28D` and `3G42D` ran past 24 hours. `summary.csv` and the paper give their state at 24 hours, so
  their `results.json` differs.
- The results of Section 9 (validation) are not included.

### Differences from the text of the paper

- **Inverter limit, (7)-(10).** The results were computed with κ₈ = 1, which is an octagon *around* the inverter's circle.
  The paper's κ₈ = cos(π/8) is the octagon *inside* it. The code uses 1 to reproduce the results. Pass
  `Parameters(kappa_8=...)` to `load_instance` to change it.
- **Unit of the violation, (28).** The excess on a cable is divided by the largest limit in its MV grid. This sets the scale
  of the violations in exp0a and exp1. It does not affect which investments are feasible.

## Licence and citation
 - **Grids and load profiles** (`data/` folders): from [SimBench](https://simbench.de/), under the Open Database License. Not our work, and just copied here for your convinience. See `DATA_LICENSE.md`.

If you use this repository, please cite as

```
@unpublished{Verdaasdonk2026RobustVPL,
  author = {Verdaasdonk, Flin and Walter, Matthias and Vlasiou, Maria and Hurink, Johann and Hoogsteen, Gerwin},
  title  = {Robust Siting and Sizing of Virtual Power Lines for Congestion Management in Medium-Voltage Grids under Multiple Grid Configurations: A {Benders} Decomposition Approach},
  note   = {Manuscript under review at Sustainable Energy, Grids and Networks},
  year   = {2026}
}
```