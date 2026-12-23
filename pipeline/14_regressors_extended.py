"""Amendment: rerun Ridge and PLS on grids that do not stop at the selected boundary."""
from concurrent.futures import ProcessPoolExecutor
import importlib

from common import ORGANS, RESULTS
import numpy as np
import pandas as pd

reg = importlib.import_module("13_regressors")
reg.OUT = RESULTS / "05_regressors_extended"
reg.GRIDS = {"Ridge": [dict(alpha=float(a)) for a in np.logspace(-6, 6, 13)],
             "PLS": [dict(n_components=n) for n in (1, 2, 3, 4, 6, 8, 10, 12, 15)]}

if __name__ == "__main__":
    reg.OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=10) as pool:
        print(list(pool.map(reg.run_organ, ORGANS)), flush=True)
    reg.summarize()
    p = pd.concat(pd.read_csv(reg.OUT / f"{o}.params.csv") for o in ORGANS)
    for model, group in p.groupby("model"):
        print(model, group.params.value_counts().to_dict())
