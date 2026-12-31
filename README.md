# Joint conformal voltage bounds for distribution feeders with EV charging

Code and results for the paper *Joint conformal voltage bounds for distribution feeders with electric vehicle charging: simultaneous coverage, charging-level calibration and a test on measured data* by [Sujit Kumar, Anubhav Kumar Pandey, G. Manikanta, Nandini K. K., Nikita Gupta, Priyanshu Kumar and Yanxia Sun].

The code calibrates one voltage band for all buses of a feeder, separately by EV charging level if wanted, and tests it on simulated feeders of 33, 69, 141 and 533 buses and on measured voltages.

## Run the study in MATLAB

Open the `matlab` folder as the Current Folder.

```matlab
cpdt_run_all(true)                 % quick test, 33 buses
cpdt_run_all                       % simulation study, four feeders, 10 seeds
get_socal_data                     % download the measured data (see below)
cpdt_real('socal_15min.zip')       % test on measured voltages
cpdt_extra('socal_15min.zip')      % confidence levels, charging levels, number of buses, step size
```

`cpdt_run_all` keeps finished seeds, so a stopped run can be started again. The Gaussian-process comparison needs `fitrgp` from the Statistics and Machine Learning Toolbox and is skipped without it.

## Where each result comes from

| Paper | Script | Result file in `results/matlab` |
|---|---|---|
| Tables 4, 7 and 8 | `cpdt_study.m`, `cpdt_gp.m` | `all_results.csv` |
| Table 9 | `cpdt_ablation.m` | `ablation.csv` |
| Computing times, Section 5.7 | `cpdt_timing.m` | `timing.csv` |
| Tables 5, 6 and 11 | `cpdt_extra.m` | `extra.csv` |
| Table 10 | `cpdt_real.m` | `real_results.csv` |
| Figs. 1 and 2 | `python/draw_figures.py` | none (drawing and feeder data) |
| Fig. 3 | `cpdt_figures.m` (writes `Fig2`) | none (drawn from the first 33-bus seed) |
| Figs. 4, 8 and 9 | `cpdt_figures.m` (writes `Fig3`, `Fig4` and `Fig5`) | `all_results.csv` |
| Fig. 7 | `cpdt_figures.m` (writes `Fig6`) | `day.csv` |
| Figs. 5, 6 and 11 | `cpdt_extra.m`, `python/draw_figures.py` | `extra.csv`, `corr33.csv`, `week.csv` |
| Fig. 10 | `cpdt_real.m` (writes `Fig7`) | none (drawn during the run) |

The `figures` folder uses the numbers of the paper. `results/tables.md` holds Tables 2 to 11 as built from these files.

## Python

```
cd python
pip install -r requirements.txt
python make_tables.py        # rebuilds results/tables.md
python draw_figures.py       # redraws Figs. 1, 2, 5, 6 and 11
python study.py 33 10        # independent check of the simulation study (also 69, 141, 533)
```

`study.py` was written separately with its own random numbers and network training. Its results are in `results/python`. New runs are written to `python/results`.

## Data

- **Measured voltages.** SoCal 28-Bus dataset, Y. Xie et al., arXiv:2504.06588, <https://github.com/caltech-netlab/digital-twin-dataset>, CC BY 4.0. The full data are not copied here. Access needs a free registration with its authors; `get_socal_data.m` then downloads the channels used, with a sign-in in the browser. `results/matlab/week.csv` contains one week of one measured voltage from this dataset.
- **Feeders.** 33 buses: Baran and Wu, 1989. 69 buses: Baran and Wu, 1989. 141 buses: Khodr et al., 2008. The last two were taken from [MATPOWER](https://matpower.org).
- **533 buses.** Malmer and Thorin, 2023, distributed with MATPOWER under CC BY 4.0. `matlab/data` holds the same data converted to CSV, with EV stations added by us.
- **Test plan.** `matlab/REAL_DATA_PLAN.txt` was written after checking data quality and before any result on the measured data was computed.

## Licence

The code is under the MIT licence (see `LICENSE`). The feeder and measured data keep the licences of their sources.
