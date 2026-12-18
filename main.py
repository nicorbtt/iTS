"""Launch one experiment of the paper, with the paper's settings.

A thin wrapper around src/local.py and src/global.py, which take many more options (see
their --help). It runs, from the repository root,

    local models:  src/local.py -log --dataset_name D --model M
    deep models:   src/global.py -log --dataset_name D --model M --distribution_head H
                   --seed S --scaling mean-demand
    lightgbm:      src/global.py -log --dataset_name D --model lightgbm
                   --distribution_head H --seed S --cpu True --num_epochs 100

and the run is saved in trained_models/. The paper runs every global model with the
three heads and seeds 0-9; local models have no seed.

    python main.py --dataset_name Auto --model tweedieGP
    python main.py --dataset_name Auto --model tide --distribution_head negbin --seed 0
"""
import argparse
import os
import subprocess
import sys

DATASETS = ['Auto', 'carparts', 'RAF', 'UCI', 'M5', 'M5_L11', 'M5_L10']
LOCAL = ['ISQ', 'iETS', 'tweedieGP', 'MW', 'gasNB']
DEEP = ['deepAR', 'transformer', 'informer', 'autoformer', 'patchTST', 'tide', 'feedforward', 'dlinear']
HEADS = ['negbin', 'hsnb', 'tweedie']

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset_name', choices=DATASETS, required=True)
    parser.add_argument('--model', choices=LOCAL + DEEP + ['lightgbm'], required=True)
    parser.add_argument('--distribution_head', choices=HEADS, default=None,
                        help='global models only, required for them')
    parser.add_argument('--seed', type=int, default=0, help='global models only')
    parser.add_argument('--cpu', action='store_true',
                        help='deep models: run on CPU even if a GPU is available')
    args = parser.parse_args()

    if args.model in LOCAL:
        cmd = [sys.executable, os.path.join('src', 'local.py'), '-log',
               '--dataset_name', args.dataset_name, '--model', args.model]
    else:
        if args.distribution_head is None:
            parser.error('--distribution_head is required for the global models')
        cmd = [sys.executable, os.path.join('src', 'global.py'), '-log',
               '--dataset_name', args.dataset_name, '--model', args.model,
               '--distribution_head', args.distribution_head, '--seed', str(args.seed)]
        if args.model == 'lightgbm':
            # CPU, no scaling (LightGBMLSS rejects it), 100 sampled configurations
            cmd += ['--cpu', 'True', '--num_epochs', '100']
        else:
            cmd += ['--scaling', 'mean-demand']
            if args.cpu:
                cmd += ['--cpu', 'True']     # global.py's --cpu is type=bool: pass it only to set it
    print(' '.join(cmd), flush=True)
    sys.exit(subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__))).returncode)
