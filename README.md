# Spare-parts estimator selection: replication code

Replication material for a study of which distribution estimator should set a
spare-part stock level, when the demand history is short and one past order may
be far larger than the rest.

A base-stock level is a quantile of demand at the target service level `rho`.
Fitting that distribution is normally a setting inside an inventory package,
chosen once and applied to every part. The study asks whether that setting
should depend on `rho`, and finds that it should: no single estimator is best
at every service level, and the ranking of two estimators can reverse as `rho`
rises. The reversal needs an extreme observation to occur at all — on clean
samples, standard asymptotics correctly predict that maximum likelihood wins
everywhere.

Seven estimators are compared on the same samples: L-moments, maximum
likelihood, penalised (shape-regularised) maximum likelihood, a Bayesian
predictive rule, an operational statistic, sample average approximation and a
Harrell–Davis quantile. The first five fit a family identified on the L-moment
ratio diagram; the last two assume none.

The evidence has three parts:

1. **Simulation.** 16,200 samples over nine parent families, `n` in
   {10, 20, 50}, up to two injected extremes, 15 service levels from 0.50 to
   0.995. Each decision is scored by exact regret against the best order
   quantity for that sample.
2. **Theory.** The difference in expected regret between two estimators is, to
   second order, a quadratic form in the gradient of the quantile. Its zeros
   are the crossover service levels, and influence functions locate them
   without simulation.
3. **Application.** 153 car-parts series with rolling origins, and the same
   series inside a periodic-review base-stock system at lead times of 1, 3 and
   6 months.

The L-moment estimators themselves live in a separate package,
[LMomFit](https://github.com/DeepanJayaraman/LMomFit), which this code imports
rather than reimplements.

---

## Requirements

```
pip install -r requirements.txt
```

Python 3.10 or later, with NumPy, SciPy, pandas, Matplotlib and `lmomfit`.
Nothing else is needed; the simulation parallelises over CPU cores through
`multiprocessing`.

## Data

`data/car_parts_dataset_without_missing_values.tsf` is the Monash archive copy
of the car-parts dataset, redistributed here under CC-BY-4.0:

> Godahewa R, Bergmeir C, Webb GI, Hyndman RJ, Montero-Manso P. Car Parts
> Dataset (without Missing Values). Zenodo, 2021.
> https://doi.org/10.5281/zenodo.4656021

A series is kept if it has at least twenty months with demand, six different
sizes, and a largest value at least three times its median — 153 series. The
selection is scripted, not hand-picked.

## Reproducing the results

Run from the `code/` directory. Each step writes into `results/`, which is
created on first use and is not tracked here.

| Step | Command | Writes |
|---|---|---|
| 1. Simulation | `python run_sim.py` | `results/sim_*.pkl` |
| 2. Car parts | `python application.py` | `results/app_carparts.pkl` |
| 3. Lead time | `python leadtime.py` | `results/leadtime.pkl` |
| 4. Tables and figures | `python analyse.py` | `results/*.csv`, `results/tables.tex`, `figures/*.pdf` |

Step 1 is the long one — it fits seven estimators to 16,200 samples at 15
service levels, and takes a few hours on a desktop machine. `--workers` sets
the pool size and `--reps` shortens a trial run. Steps 2 and 3 take minutes.

Sensitivity and robustness runs are optional and independent of each other:

| Run | Command | Question |
|---|---|---|
| Shape prior | `python run_sens.py` | Does the penalised advantage survive recentring the prior? |
| Optimiser | `python run_naive_ml.py` | Is the result an artefact of a particular maximum-likelihood implementation? |
| Sample selection | `python run_app_sens.py` | Do the car-parts conclusions depend on the selection thresholds? |
| Family robustness | `python robustness_family.py` | How much does the rule depend on identifying the right family? |
| Application robustness | `python robustness_app.py` | Three questions a referee is likely to ask of the application. |
| SAA reference | `python saa_reference.py` | The same comparison with sample average approximation as the baseline. |

## Checking the numbers

Every quantitative claim in the paper is asserted against the results files
rather than transcribed by hand:

```
python test_core.py                   # unit tests for the core machinery
python check_new_numbers.py           # claims in the theory and simulation sections
python check_application_numbers.py   # claims in the application section
```

All samples are generated from seeds derived by hashing
`(stream, family, n, k, replicate)`, so the main, known-family,
prior-sensitivity and optimiser-sensitivity runs use identical samples and the
comparisons between them are paired.

## What is here

| File | Purpose |
|---|---|
| `core.py` | Parents, sampling with injected extremes, the seven estimators, exact regret, the selection table. |
| `theory.py` | Second-order regret, influence functions, analytic crossover predictions. |
| `run_sim.py` | The simulation study: main, known-family and calibration runs. |
| `application.py` | Car-parts application with rolling origins. |
| `leadtime.py`, `leadtime_analyse.py` | Base-stock experiment and its analysis. |
| `analyse.py` | Every table and figure in the paper and the supplement. |
| `make_leadtime_fig.py`, `make_leadtime_table.py` | The lead-time figure and tables. |
| `robustness_app.py`, `robustness_family.py` | Robustness of the application and of family identification. |
| `run_sens.py`, `run_app_sens.py`, `run_naive_ml.py` | Prior, selection and optimiser sensitivity. |
| `saa_reference.py` | Results restated against sample average approximation. |
| `test_core.py` | Unit tests, including the estimator guards. |
| `check_new_numbers.py`, `check_application_numbers.py` | Assert the paper's numbers against the results. |

## Licence

Code: MIT, see `LICENSE`. Data: CC-BY-4.0, attributed above.
