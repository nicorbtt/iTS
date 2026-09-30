---
name: run-experiment
description: Run an experiment of this project on the Slurm cluster. Writes a job file, uploads an immutable snapshot of the current code (src/, rebuttal/) with it, and after the user confirms, submits it with sbatch. Also covers checking on and fetching results of runs. Use whenever the user asks to run, launch, submit, re-run, or sweep experiments/training/forecasting "on the cluster", or asks how a submitted run is doing.
---

# Run an experiment on the cluster

The image (`its.sif` on the cluster) holds only the environment, the patched `packages/`
and `data/`. **Code is never in the image**: every submission uploads a snapshot of
`src/` and `rebuttal/` to its own folder, and the job mounts that snapshot. So a code
change needs no rebuild, and a job that is already queued never sees code uploaded
after it.

All cluster settings (host, paths, mail) are in `cluster/config.env`, which is
gitignored. Never hard-code them into committed files. Job files use the placeholders
`__ITS_ROOT__`, `__RUN_DIR__`, `__MAIL_USER__` and `__SINGULARITY__`, which
`deploy.sh` fills in.

## Workflow

1. **Pin down the experiment.** Before writing anything, resolve the entry point,
   datasets, models, heads, seeds and output tree. If the request is ambiguous (for
   example, "run the M5 ones" when it isn't clear which), ask the user. Don't guess
   an experiment that burns GPU-hours.

2. **Check the local state.**
   - `git status --short -- src rebuttal`: uncommitted code is allowed and gets
     recorded (the run id ends in `-dirty` and `provenance/uncommitted.diff` is
     saved). Tell the user it will be included. Never commit on their behalf just to
     make a run clean.
   - If the experiment needs a change to `environment.yml`, `packages/` or `data/`, the
     image is stale and must be rebuilt first (use the `rebuild-image` skill). `deploy.sh`
     warns about this too, so don't ignore that warning.
   - Quick sanity check of the code path you will run, e.g.
     `python -c "import ast,sys; ast.parse(open('src/global.py').read())"`, or
     `--help` / `--list` / `--dry-run` locally if the environment is available.

3. **Write the job file** at `cluster/jobs/<name>.slurm`, starting from
   `cluster/jobs/_template.slurm` (`cluster/jobs/sensitivity_smoke.slurm` is a complete
   example). Rules:
   - Keep the header lines that contain placeholders (`--output`, `--error`,
     `--chdir`, `--mail-user`) and the `ITS_ROOT` / `ITS_RUN_DIR` / `ITS_SINGULARITY`
     block, then `source "$ITS_RUN_DIR/runtime.sh"` and `its_provenance`.
   - Run everything through `its_exec python3 <repo-relative path> ...`. The working
     directory inside the container is `/usr`, where `src/`, `rebuttal/` and `data/` sit.
   - For a non-array job, use `%x_%j` in `--output`/`--error`. For an array, use `%x_%A_%a`.
   - Put a comment block at the top covering what the job does, why, the expected
     cost, and what to check afterwards, in the style of the existing files.
   - Name it descriptively (`[A-Za-z0-9._-]`), e.g. `tide_lag_m5`, `resample_s2000`.

4. **Deploy (upload, no submission):**
   ```bash
   cluster/deploy.sh cluster/jobs/<name>.slurm
   ```
   The last line of stdout is the run id. `ITS_DRY_RUN=1` stages locally without
   uploading, which is useful for inspecting what would be sent.

5. **Ask before submitting.** Show the user:
   - the run id, and whether it is `-dirty`,
   - the resources (partition, gres, cpus, time, array size) and a rough total cost,
   - the exact command(s) the job runs,
   - any warning `deploy.sh` printed.

   Then ask whether to submit. For large arrays, suggest a one-task smoke run first
   (`--array=0-0`). **Never run `submit.sh` or `sbatch` without an explicit yes.**
   Approval covers the run it was given for, not later ones.

6. **Submit:**
   ```bash
   cluster/submit.sh <run_id>                  # as written
   cluster/submit.sh <run_id> --array=0-0      # extra args override #SBATCH lines
   ```
   Resubmitting the same run id re-runs the same frozen code, which is how to resume
   jobs killed on `--time`.

7. **Report** the job id, how to follow it, and where results will land.

## Following up

```bash
cluster/status.sh [run_id] [lines]    # sacct summary + tail of newest logs; default: last run
cluster/fetch.sh [tree] [glob]        # rsync results back, e.g. fetch.sh trained_models 'tide__M5*'
```
To read logs directly, run `ssh <ITS_HOST> tail -n 50 <ITS_ROOT>/runs/<run_id>/logs/...`
(the host and root are in `cluster/config.env`). Only use read-only remote commands
(squeue, sacct, ls, tail, cat) without asking. `scancel`, deleting files, or anything
that touches `trained_models/` on the cluster needs the user's go-ahead.

## Cluster layout

```
$ITS_ROOT/
├── its.sif                      image (environment + packages + data); its.sif.prev = previous
├── trained_models/              main result tree, bound to /opt/trained_models
├── trained_models_sensitivity/  sibling tree for the sensitivity study
└── runs/<YYYYmmdd-HHMMSS>_<name>_<sha>[-dirty]/
    ├── code/src, code/rebuttal  snapshot, bound to /usr/src, /usr/rebuttal
    ├── job.slurm, runtime.sh
    ├── provenance/              git_sha, git_status.txt, uncommitted.diff, deployed.txt
    ├── logs/                    slurm stdout/stderr
    └── jobids                   every submission of this run
```

The runtime knobs are set in the job file before `source ... runtime.sh`:
- `ITS_EXTRA_BINDS="trained_models_sensitivity:/opt/trained_models_sensitivity"` for any
  result tree other than `trained_models/`. The host side is relative to `ITS_ROOT` and
  gets created if missing. Pass the **container** path to `--out_root`.
- `ITS_GPU=0` for CPU jobs (drops `--nv`). See "GPU or CPU" below.
- `ITS_BIND_DATA=1` mounts `$ITS_ROOT/data` over the image's data. This is only a stopgap
  for data newer than the image, and needs `rsync data/` to the cluster first. Prefer
  rebuilding.

## Project facts

Entry points, all run from `/usr`:

| script | purpose | key args |
|---|---|---|
| `src/global.py` | train + forecast one global model | `--dataset_name`, `--model` (deepAR transformer informer autoformer patchTST tide feedforward dlinear lightgbm), `--distribution_head` (poisson negbin tweedie hsnb quantile isqf iqn), `--scaling mean-demand`, `--seed`, `-log`, `--lr`, `--patience`, `--batch_size`, `--num_epochs`, `--out_root`, `--tag` |
| `src/local.py` | local models | `--dataset_name`, `--model` (ISQ iETS tweedieGP MW gasNB), `-log` |
| `src/resample.py` | re-draw forecasts of trained runs | `--samples`, `--chunk`, `--models`, `--datasets`, `--shard/--n_shards`, `--list`, `--out_root` |
| `src/reforecast_m5.py` | add M5 quantile levels to trained runs | `--models`, `--shard/--n_shards`, `--list`, `--rescore-only` |
| `rebuttal/sensitivity.py` | one-factor-at-a-time HP sensitivity | `--datasets`, `--models`, `--factors`, `--preset core/full`, `--seeds`, `--head`, `--shard/--n_shards`, `--list`, `--dry-run`, `--out_root` |

Datasets: OnlineRetail, Auto, RAF, carparts, syph, M5, crime, VN1, UCI. The paper's main
set is Auto, carparts, RAF, UCI and M5.

### GPU or CPU

| what | where | job file |
|---|---|---|
| deep global models (`global.py` with deepAR, transformer, informer, autoformer, patchTST, tide, feedforward, dlinear), plus `resample.py`, `reforecast_m5.py` and `rebuttal/sensitivity.py`, which rebuild or train deep models | **GPU** | `--partition=gpu`, `--gres=mps:N`, no `--cpu` flag |
| local models (`local.py`: ISQ, iETS, tweedieGP, MW, gasNB) | **CPU** | no `--partition` (default partition), no `--gres`, `ITS_GPU=0` |
| `global.py --model lightgbm` (global but not deep) | **CPU** | as for local models, plus `--cpu True` |

- **On GPU, never pass `--cpu` to `global.py`.** It is declared `type=bool`, so even
  `--cpu False` turns CPU mode on. CUDA is picked up automatically on the NVIDIA GPUs.
  Note that `--cpu` also switches on `torch.use_deterministic_algorithms`.
- **CPU jobs run one process per core.** `global.py` and `models.py` call
  `torch.set_num_threads(1)`, and the R-based local models are single-threaded too.
  Asking for many CPUs for one process wastes them. Parallelise with an array instead
  (one dataset × model × seed per task, or shards) at `--cpus-per-task=1` (2 for
  lightgbm). If one task has to run several processes, launch them with
  `srun -n1 --exclusive --cpus-per-task=1 ... &` followed by `wait`, and request a
  matching `--ntasks`.
- If a model's placement isn't covered by this table, ask the user rather than guessing.

### Conventions and pitfalls
- Paper runs go to `trained_models/`. Any side study goes to its own sibling tree via
  `--out_root` plus `ITS_EXTRA_BINDS`. `results.ipynb` and `model_comparison.run_table`
  aggregate every folder under their root, so a study mixed into `trained_models/` would
  contaminate the paper's tables.
- Sharded arrays: use `N_SHARDS=${SLURM_ARRAY_TASK_COUNT}` and `SHARD=${SLURM_ARRAY_TASK_ID}`
  so the sharding follows `--array`. Each task must write only folders it owns.
- The scripts above are resumable (finished work is skipped). Prefer resubmitting over
  `--overwrite`.
- For resources, the GPU partition is `gpu` with MPS sharing (`--gres=mps:25..100`). As a
  rough cost, one run is about 5 min on the small datasets and about 5 h on M5 (DeepAR at a
  long context is about 7.5 h). The autoregressive transformer family is the slowest at
  prediction. Set `--time` with margin, since killed tasks can simply be resubmitted.
- The old `slurm/*.slurm` files predate this setup (they bind a mutable `./src`). Use them
  as a reference for experiment content, not for structure.
