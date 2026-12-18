# Intermittent time series forecasting: local vs global models
[Authors]

## Overview

This is the official repository of the paper "Intermittent time series forecasting: local vs global models", authored by [Authors], currently under review at the Journal of the Operational Research Society.

It holds everything needed to rerun the experiments of the paper from scratch, and the scripts that turn the results into the figures and tables of the manuscript. The repository is organised as follows:

```text
.
├── README.md
├── Dockerfile
├── environment.yml
├── main.py                 launch one experiment with the paper's settings
├── data
│   ├── datasets.R          download the raw data sets
│   ├── datasets.ipynb      preprocess them into a common format
│   └── m5_levels.py        aggregate M5 to Levels 11 and 10 of its hierarchy
├── packages                modified versions of gluonts, transformers, lightgbmlss and tweediegp
├── src
│   ├── dataloader.py
│   ├── global.py           train and forecast one global model
│   ├── local.py            forecast with one local model
│   ├── measures.py
│   ├── model_comparison.py statistical comparison of the models (MCS over series)
│   ├── models.py
│   ├── results.ipynb
│   └── visual.py
├── rebuttal                the studies added in the revision, and the scripts of the figures and tables
├── cluster                 tooling to run the experiments on a Slurm cluster
└── trained_models/         where the experiments are saved (not included, for size)
```

## Reproducibility

### Environment

Create a conda environment with the provided `environment.yml` file:
```bash
conda env create -f environment.yml
conda activate ilocglob
```

This installs all the required packages, including the versions of `gluonts`, `transformers` and `lightgbmlss` that we modified for our experiments, and `tweediegp` as a package. The `Dockerfile` builds an image with the same environment (and the data, but not the code).

### Data

Run `data/datasets.R` in R to download the raw files of some data sets, and then `data/datasets.ipynb` to preprocess all of them into a common format. The paper uses Auto, carparts, RAF, UCI and M5. For Appendix D, build the two aggregated levels of M5 (`M5_L11`, item x state, and `M5_L10`, item) from the bottom level:
```bash
python data/m5_levels.py
```

### Source code

- `dataloader.py`: loads the data sets and samples training windows from them.
- `measures.py`: the scaled quantile loss, the RMSSE, and the weighted measures of the M5 competition (wRMSSE, wSPL).
- `models.py`: builds all the models under a common interface.
- `local.py` / `global.py`: run one experiment with a local / global model.
- `model_comparison.py`: the Model Confidence Set over series and the per-series score cache used by the figures.
- `visual.py`: helpers to log and check training loops.
- `results.ipynb`: exploratory tables and figures from the saved runs.

### Launching experiments

`main.py` launches one experiment with the settings of the paper:
```bash
python main.py --dataset_name {DATASET} --model {LOCALMODEL}
python main.py --dataset_name {DATASET} --model {GLOBALMODEL} --distribution_head {HEAD} --seed {SEED}
```
with local models `ISQ`, `iETS`, `tweedieGP`, `MW`, `gasNB`, global models `feedforward`, `dlinear`, `tide`, `deepAR`, `patchTST`, `autoformer`, `transformer`, `informer`, `lightgbm`, and heads `negbin`, `hsnb`, `tweedie`. It prints and runs the full command line of `src/local.py` or `src/global.py`, which accept more options (see their `--help`), e.g. `--out_root` to save a study outside `trained_models/`. The autoregressive models (DeepAR and the transformers) draw 2,000 forecast paths, the others 10,000.

Each experiment creates a folder in `trained_models/`, named after its configuration and start time, holding:

- `experiment.json`: the configuration of the experiment and the training outcome;
- `model_params.json`, `model_state.model`: hyperparameters and weights (global models only);
- `forecasts/`: the test actuals, the mean forecasts and one array per quantile level;
- `metrics.json`: the scores on the whole data set and on its intermittent subsets (with wRMSSE and wSPL on M5);
- `log.txt`: the log of the run.

All the experiments together are demanding: running them on the CPU of a single machine may take weeks. The `cluster/` folder runs them on a Slurm cluster with GPUs, from a Singularity image of the `Dockerfile`; see below.

### Rerunning the paper from scratch

1. **Local models**: each of the five local models on each of the five data sets (`main.py`, no seed).
2. **Global models, 20 training runs**: every global model x head x data set with seeds 0-9 into `trained_models/` (`main.py`), and ten more runs with the same seeds into `trained_models_replicas/`:
   ```bash
   python rebuttal/replicas.py --list                        # what is still to run, and its cost
   python rebuttal/replicas.py --write_queue queue.json      # freeze it
   python rebuttal/replicas.py --queue_file queue.json --index 0 --n_tasks 1   # run it all, in order
   ```
   GPU runs are not deterministic, so the same seed gives a different run. The replicas draw 50,000 paths for the one-shot models. `rebuttal/pooled_tree.py` links both trees into one, with 20 runs per cell, and `rebuttal/replica_consistency.py` checks that the two sets of runs agree.
3. **Per-series scores** for the Model Confidence Set, into `cache/per_series/`:
   ```bash
   python rebuttal/per_series_cache.py --root trained_models --out cache/per_series \
       --models ISQ iETS gasNB tweedieGP MW feedforward dlinear tide deepAR patchTST
   ```
   and the same with `--root trained_models_replicas` for the global models.
4. **Studies of the revision**, each in a tree of its own:
   - `rebuttal/lag_experiments.py`: TiDE at 90 context lengths x 3 heads x 10 seeds (Appendix B);
   - `rebuttal/sensitivity.py --preset full`: one-factor-at-a-time sensitivity to the hyperparameters (Appendix B);
   - `rebuttal/replicas.py --datasets M5_L11 M5_L10 --out_root trained_models_m5levels`, and the local models on the same levels (Appendix D, `cluster/jobs/m5levels_*.slurm`);
   - `rebuttal/subsets.py`: DeepAR and TiDE trained on random subsets of the M5 series;
   - the timings of Fig. 2: one run per model and data set with the NegBin head, all on the same machine one after the other, saved in `trained_models/computational_times/` (`--out_root`).

### On a Slurm cluster

Copy `cluster/config.env.example` to `cluster/config.env` and fill it in. `cluster/build_image.sh` builds the image (environment, packages and data) and converts it on the cluster; code is never in the image. `cluster/deploy.sh cluster/jobs/<job>.slurm` uploads a snapshot of `src/` and `rebuttal/` with the job file, `cluster/submit.sh <run_id>` submits it, `cluster/status.sh` follows it and `cluster/fetch.sh <tree>` brings the results back. The jobs in `cluster/jobs/` cover the replicas, the per-series cache, both studies of Appendix B, the M5 levels and the M5 subsets; the comment at the top of each states what it runs, its cost and, for the arrays, the command that writes its queue before deploying. All of them are resumable: resubmitting skips the runs already finished.

### Figures and tables of the manuscript

| Output | Script |
|---|---|
| All figures, into `figures/overleaf/images/` | `rebuttal/overleaf_figures.py`, which calls the scripts below |
| Fig. 1, the three distribution heads | `rebuttal/distributions_figure.py` |
| Fig. 2, training and prediction times | `rebuttal/global_times.py` |
| Fig. 3 and Appendix C, the scores of every training run | `rebuttal/overleaf_figures.py` (`rebuttal/seed_points.py`: one marker per run) |
| Figs. 4-6, architectures and heads against the quantile level | `rebuttal/quantile_curves.py` |
| Fig. 7, local against global models | `rebuttal/overleaf_figures.py` |
| Local models, and the best local and global methods | `rebuttal/local_global_curves.py` |
| Table 3 and the MCS of the local models | `rebuttal/local_tables.py` |
| Appendix B, context length | `rebuttal/lag_curves.py` |
| Appendix B, hyperparameter sensitivity | `rebuttal/sensitivity_report.py` |
| Appendix D, the M5 hierarchy | `rebuttal/m5_levels_table.py`, `rebuttal/m5_levels_curves.py` |
| Sample budget of the forecast paths | `rebuttal/sample_size.py`, then `rebuttal/sample_size_figure.py` |
| Training on subsets of M5 | `rebuttal/subsets_curves.py` |
| GAS-NB on the series where it diverges | `rebuttal/gasnb_failures.py` |

Each script describes its inputs and options in its docstring (`--help`). Global runs count only if they were forecast from a context that ends before the test period, which is the case for every run of the current `src/global.py`.

## Contacts

To acknowledge our work, please cite the following preprint:

```
#HIDDEN
```

For any questions, contact #HIDDEN.
For bug and issues reporting, use the GitHub issue tracker of the repository.
