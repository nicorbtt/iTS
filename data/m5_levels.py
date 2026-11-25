"""Build the aggregated M5 data sets M5_L11 (item x state) and M5_L10 (item).

Run from the repository root, after data/M5 exists (data/datasets.R):

    python data/m5_levels.py

Both levels are sums of the bottom-level (item x store) series in data/M5/data.csv, whose
rows are labelled by data/M5/ItemDeptCatStoreState.csv. The rows of each aggregate are
ordered as the corresponding block of data/M5/WeightsM5.csv, which stores the 42,840
weights of the M5 hierarchy bottom-up (L12, L11, L10, ..., L1):

    M5_L11  9,147 series  groupby (state_id, item_id), sorted  rows 30490 - 39636
    M5_L10  3,049 series  groupby (item_id), sorted             rows 39637 - 42685

Each output folder gets data.csv (same columns as data/M5/data.csv), ids.csv (the keys of
each row) and WeightsM5.csv holding only that level's block, so that
measures.M5Weighting reads the first N rows of WeightsM5.csv at every level. The ordering
is checked by re-aggregating the bottom-level weights and comparing with the block.
"""
import os
import numpy as np
import pandas as pd

SRC = os.path.join("data", "M5")
N_BOTTOM = 30490
LEVELS = {                     # name: (keys, offset of the block in WeightsM5.csv)
    'M5_L11': (['state_id', 'item_id'], N_BOTTOM),
    'M5_L10': (['item_id'], N_BOTTOM + 9147),
}


def main():
    data = pd.read_csv(os.path.join(SRC, "data.csv"))
    ids = pd.read_csv(os.path.join(SRC, "ItemDeptCatStoreState.csv"), index_col=0)
    weights = pd.read_csv(os.path.join(SRC, "WeightsM5.csv"))["weight"].values
    assert len(data) == len(ids) == N_BOTTOM and len(weights) == 42840
    ids = ids.reset_index(drop=True)

    for name, (keys, offset) in LEVELS.items():
        agg = data.groupby([ids[k] for k in keys], sort=True).sum()
        n = len(agg)
        block = weights[offset:offset + n]

        # the block must be the re-aggregated bottom-level weights, in the same order
        w_agg = pd.Series(weights[:N_BOTTOM]).groupby([ids[k] for k in keys], sort=True).sum()
        assert w_agg.index.equals(agg.index)
        err = np.abs(w_agg.values - block).max()
        assert err < 1e-5, f"{name}: WeightsM5.csv block not aligned (max err {err})"

        out = os.path.join("data", name)
        os.makedirs(out, exist_ok=True)
        agg.to_csv(os.path.join(out, "data.csv"), index=False)
        agg.index.to_frame(index=False).to_csv(os.path.join(out, "ids.csv"), index=False)
        pd.DataFrame({"weight": block}).to_csv(os.path.join(out, "WeightsM5.csv"), index=False)
        print(f"{name}: {n} series x {agg.shape[1]} days, weights max err {err:.1e}")


if __name__ == "__main__":
    main()
