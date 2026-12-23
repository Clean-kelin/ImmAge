"""Paired summary for amendment 1: D versus matched-random and age-correlation genes."""
from common import ORGANS, RESULTS, ages
import numpy as np
import pandas as pd

FIRST = RESULTS / "01_bridge_ablation"
OUT = RESULTS / "01_bridge_retuned"
DRAWS = 10000
SEED = 1102

new = pd.concat([pd.read_csv(OUT / f"{o}.csv.gz", dtype={"mouse_id": str}) for o in ORGANS], ignore_index=True)
old = pd.concat([pd.read_csv(FIRST / f"{o}.csv.gz", dtype={"mouse_id": str}) for o in ORGANS], ignore_index=True)
old = old[old.arm.isin(["remove_D", "remove_random"])]
assert new.converged.all() and old.converged.all()
d = pd.concat([new, old], ignore_index=True)
d["ae"] = (d.predicted_age - d.true_age).abs()
cell = d.groupby(["organ", "mouse_id", "k", "arm"]).ae.mean().unstack("arm")
mice = sorted(d.mouse_id.unique())
age = ages().reindex(mice).to_numpy()
rng = np.random.default_rng(SEED)
draws = np.zeros((DRAWS, len(mice)), dtype=int)
for value in np.unique(age):
    where = np.flatnonzero(age == value)
    draws[:, where] = rng.choice(where, size=(DRAWS, len(where)), replace=True)

rows = []
for k in sorted(d.k.unique()):
    part = cell.xs(k, level="k")
    for a, b in [("keep_D", "keep_random"), ("keep_D", "keep_age"), ("remove_D", "remove_random"), ("remove_D", "remove_age")]:
        delta = (part[a] - part[b]).unstack("organ").loc[mice, ORGANS].to_numpy()
        boot = delta[draws].mean(1)
        macro = boot.mean(1)
        rows.append(dict(k=k, contrast=f"{a} - {b}", organ="macro", mae_a=part[a].groupby("organ").mean().mean(),
                         mae_b=part[b].groupby("organ").mean().mean(), delta=delta.mean(),
                         low=np.quantile(macro, .025), high=np.quantile(macro, .975)))
        for j, organ in enumerate(ORGANS):
            rows.append(dict(k=k, contrast=f"{a} - {b}", organ=organ, mae_a=part.loc[organ, a].mean(), mae_b=part.loc[organ, b].mean(),
                             delta=delta[:, j].mean(), low=np.quantile(boot[:, j], .025), high=np.quantile(boot[:, j], .975)))
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "summary.csv", index=False)
print(summary[summary.organ == "macro"].drop(columns="organ").round(3).to_string(index=False))
organs = summary[summary.organ != "macro"]
print(organs.assign(D_better=organs.high < 0, D_worse=organs.low > 0).groupby(["contrast", "k"])[["D_better", "D_worse"]].sum().to_string())
