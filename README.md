# TSP

Optimization of the traveling salesman problem (TSP) using simulated annealing (SA) and parallel tempering (PT).

`N` cities are placed at random in the unit square. The "energy" is the length of the closed tour through all cities and the Monte Carlo move is to swap the order in which two randomly chosen cities are visited. Both algorithms use the Metropolis acceptance rule. The code is written in Python and accelerated with Numba.

This was the final project of SI2530 Computational Physics at KTH. The method, the parameter studies and the results are described in [`report.pdf`](report.pdf).

<table>
  <tr>
    <td><img src="images/init_best.png" alt="Initial and best tour" width="100%"></td>
    <td><img src="images/dist_temp.png" alt="Tour length against step" width="100%"></td>
  </tr>
  <tr>
    <td align="center">Initial tour (left) and best tour found (right).</td>
    <td align="center">Tour length during the run, colored by temperature.</td>
  </tr>
</table>

## Repository layout

```
.
├── README.md
│
├── report.pdf                      the report
│
└── code/
    ├── TSP_SA.py                   simulated annealing (+ data recording, + brute force)
    ├── TSP_PT.py                   parallel tempering (+ data recording, + brute force)
    │
    ├── analysis/                   plotting scripts
    │   ├── SA/                     SA sweeps, histograms and a recorded run
    │   └── PT/                     PT histograms and a recorded run
    │
    ├── data/
    │   ├── SA/
    │   │   ├── N10/                10-city check against brute force (one recorded run)
    │   │   ├── num_T_sweep/        sweep over the number of temperatures
    │   │   ├── T_length_sweep/     sweep over the temperature length (fixed total moves)
    │   │   ├── CR_sweep/           sweep over the cooling factor
    │   │   └── hist/               100 runs with the chosen SA parameters
    │   └── PT/
    │       └── hist/               100 runs with the PT parameters used for the comparison
    │
    ├── new_SA_data/                one recorded ("full") SA run: trajectory + tours
    └── new_PT_data/                one recorded ("full") PT run: trajectory + tours
```

## Requirements

Python 3 with

```
pip install numpy numba matplotlib pandas
```

(`pandas` is only needed by the scripts in `code/analysis/`.) The first call of a simulation includes the Numba compilation time, so `main` in both programs does a short warm-up run first.

## Running the simulations

Run the programs from the `code/` folder:

```
cd code
python TSP_SA.py
python TSP_PT.py
```

`main` at the bottom of each file sets up a layout, does a warm-up run, and then performs one recorded run and plots the best path. The parameter sweeps in the report are in `main` as commented-out loops: uncomment the one you want.

The plotting scripts in `code/analysis/` are run from the repository root, for example `python code/analysis/SA/hist.py`.

The simulations can also be used from Python:

```python
from TSP_SA import TSP

ts = TSP(num_cities=100, layout_seed=42)            # random cities, reproducible from the seed
ts.run(1000, 100, 0.15, 0.99, 43, record='none')    # warm-up (compiles the Numba code)

cities_final, cities_min = ts.run(
    num_T=253, T_length=100_000, T0=0.15, CR=0.99, SA_seed=1000,
    record='runs',                                  # 'none' | 'runs' | 'full'
)
```

```python
from TSP_PT import TSP

ts = TSP(num_replicas=10, cities_per_replica=100, layout_seed=42)
replicas_final, cities_min = ts.run(
    T_min=0.0015, T_max=0.015, num_swap=25_300, swap_length=100, PT_seed=1000,
    record='runs',
)
```

`brute_force()` (available on both `TSP` classes) checks every possible ordering of the cities and returns the shortest tour and its length. It is only practical for small `N`, since it tries `N!` orderings.

### Simulated annealing

The temperature starts at `T0` and is multiplied by the cooling factor `CR` after every block of `T_length` Metropolis moves. This is repeated for `num_T` blocks, so the temperature in block `i` is `T0 * CR**i` and the total number of moves is `num_T * T_length`.

### Parallel tempering

`M` replicas of the same layout run at `M` evenly spaced temperatures between `T_min` and `T_max`. One round consists of `swap_length` Metropolis moves for every replica, followed by one proposed exchange of configurations between a randomly chosen pair of neighbouring temperatures, accepted with probability `min(1, exp(dBeta * dE))`. The run has `num_swap` rounds, so the total number of moves is `num_swap * M * swap_length`.

## Recorded data

`record` controls what a run writes (to `out_dir`, by default `new_SA_data/` or `new_PT_data/`):

| `record` | writes |
|---|---|
| `'none'` | nothing |
| `'runs'` | one row appended to `<out_dir>/runs.csv` |
| `'full'` | the same row, plus `traj/<run_id>.csv` and `tours/<run_id>.npz` |

Every run has an id built from the layout seed, the run seed and all parameters that affect the result, so a run can be reproduced from its row in `runs.csv`. If a run with different columns is appended to an existing file, `record_run` stops with an error instead of mixing formats.

**`runs.csv`** has the parameters (`layout_seed`, `SA_seed`/`PT_seed`, `num_cities`, `num_T`, `T_length`, `T0`, `CR`, or `num_replicas`, `T_min`, `T_max`, `num_swap`, `swap_length`) and the results:

- `E_init`: length of the initial tour
- `E_final` (SA only): length at the end of the run
- `E_min`: shortest tour found during the run (the "shortest path length" in the report)
- `T_final` (SA only): temperature of the last block
- `T_at_min`, `swap_ratio` (PT only): temperature of the replica where `E_min` was found, and the fraction of accepted swaps
- `num_moves`: total number of Metropolis moves
- `E_err_max`: largest difference between the incrementally updated energy and the energy recomputed from scratch. It is of order 1e-12 or smaller in all the included data.
- `runtime`: seconds

**`traj/<run_id>.csv`** (`'full'` only): SA has the columns `step,T,E`. PT has `round,steps_per_replica,E_T0,...,E_T<M-1>`, the energy at each temperature, recorded every `rec_freq` rounds.

**`tours/<run_id>.npz`** (`'full'` only): the initial, final and best tours (`cities_init`, `cities_final`, `cities_min` for SA; `replicas_init`, `replicas_final`, `cities_min`, `Ts`, `swap_trials`, `swap_acc` for PT).

## AI use

See the AI Use Declaration in section 5 of the report.

This README was produced with AI: Claude Sonnet 5.5 (Anthropic, model id `claude-sonnet-5-5`).
