# Licence and attribution of the data

The grids and load profiles in the two `data/` folders are **not our work**. They are a subset of the SimBench
database, preprocessed and included here for convenience:

> S. Meinecke, D. Sarajlić, S. R. Drauz, A. Klettke, L.-P. Lauven, C. Rehtanz, A. Moser, M. Braun. *SimBench — A Benchmark
> Dataset of Electric Power Systems to Compare Innovative Solutions Based on Power Flow Analysis.* Energies 13(12),
> 3290, 2020. https://doi.org/10.3390/en13123290

SimBench was created by the University of Kassel, Fraunhofer IEE, RWTH Aachen University and TU Dortmund University, and is
available at https://simbench.de. If you use these data, please credit and cite SimBench.

## Licence

SimBench is made available under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
Any rights in individual contents of the database are licensed under the
[Database Contents License (DbCL) 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

The adapted subset in the `data/` folders is made available under the same two licences. The licence of the code in this
repository does not apply to it.

## What we changed

`simbench_reference_names.json` lists the SimBench datasets that were used, and where.

- Selected the MV grids and the days that the experiments need.
- Combined the grids of development stage 0 with the load profiles of stage 2, matched by node. Stage-2 loads at nodes that
  do not exist in the stage-0 grid are left out.
- Summed load and generation into one net active and one net reactive load per node, and kept one 15-minute value per hour.
- Wrote one grid file per configuration, without the open cables, and set the cable capacitances to zero.
- Renumbered the nodes, and changed the file format.
