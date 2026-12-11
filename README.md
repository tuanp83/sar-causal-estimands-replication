# Replication code

*What Do Spatial Autoregressions Estimate under Randomly Assigned Shocks? Causal Interpretation and Shock-Level Inference* (Pham Anh Tuan)

| Folder | Content |
|---|---|
| `code/` | `sarlib.py` (two-stage least squares, shock-level inference, Anderson-Rubin sets, kernels), `models.py` (networks and the eight outcome models), simulation scripts, numerical checks, `make_tables.py` |
| `data/` | `elect80_queen.csv`: contiguity list of U.S. counties, from `e80_queen` in the R package `spData` |

The folders `results/` (output of the simulation scripts and checks) and `output/` (tables, numbers and the figure) are created when the scripts are run.

## Requirements

Python 3.9 or later with `numpy`, `scipy` and `matplotlib`. The versions used are listed in `requirements.txt`. All random seeds are fixed.

## Steps

```
cd code
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python mc1_estimands.py          # Table 1 (two-stage least squares)
python mc3_qml.py                # Table 1 (QML)
python mc2_inference.py rgg400 2200
python mc2_inference.py rgg1600 2200
python mc2_inference.py county 2200   # Tables 2, 3 and S.1 (J)
for g in rgg400 rgg1600 county; do python mc5_effects.py $g 2200; done   # Tables 4, 5 and S.1 (comparison)
python mc4_power.py              # Table S.2
python exact_effects.py > ../results/exact_effects.txt   # bound and corrected effects in Table 1, kernel norms
python check_theory.py           # numerical checks of the algebraic statements
python check_theory2.py
python check_theory3.py
python check_theory4.py          # Theorem 7: simulated and limit distributions
python check_theory5.py          # Propositions 3 and 8, variance bound for kernels
python make_tables.py            # tables, numbers and Figure S.1
```

The simulation scripts use up to 11 processes. `make_tables.py` reads the files in `results/` and has to be run after the simulation scripts.

## Data and licence

The county network is the only external data set. It comes from the R package `spData` (<https://jakubnowosad.com/spData/>), which is distributed under CC0. Treatments and outcomes are simulated. The code is released under the MIT licence (see `LICENSE`).
