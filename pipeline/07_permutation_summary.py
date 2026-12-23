"""Empirical candidate FDR and cross-organ sharing from completed age permutations."""
from common import ORGANS, RESULTS
import numpy as np
import pandas as pd

SOURCE = RESULTS / "02_candidate_pipeline_v2"
OUT = RESULTS / "02_permutation_summary"


def stats(frame):
    any_call = frame[frame.strict | frame.expanded]
    multi = any_call.groupby("gene_id").organ.nunique()
    same = any_call.groupby(["cell_type", "gene_id"]).organ.nunique().reset_index()
    return dict(candidates=len(any_call), strict=int(any_call.strict.sum()), genes=any_call.gene_id.nunique(),
                multi_organ_genes=int((multi >= 2).sum()), same_type_genes=same.loc[same.organ >= 2, "gene_id"].nunique())


def read(folder):
    return pd.concat([pd.read_csv(folder / f"{o}.csv.gz") for o in ORGANS], ignore_index=True)


true = read(SOURCE / "perm_0000")
observed = stats(true)
rows, organ_rows = [], []
for folder in sorted(SOURCE.glob("perm_*")):
    perm = int(folder.name.split("_")[1])
    if perm == 0 or not all((folder / f"{o}.csv.gz").exists() for o in ORGANS):
        continue
    frame = read(folder)
    meta = pd.concat([pd.read_csv(folder / f"{o}.meta.csv") for o in ORGANS])
    rows.append(dict(perm=perm, macro_d_mae=meta.d_mae.mean(), **stats(frame)))
    calls = frame[frame.strict | frame.expanded].groupby("organ").size().reindex(ORGANS, fill_value=0)
    organ_rows.extend(dict(perm=perm, organ=o, candidates=int(n)) for o, n in calls.items())
null = pd.DataFrame(rows)
OUT.mkdir(exist_ok=True)
null.to_csv(OUT / "permutation_null.csv", index=False)
pd.DataFrame(organ_rows).to_csv(OUT / "permutation_null_by_organ.csv", index=False)
summary = []
for name, value in observed.items():
    x = null[name].to_numpy()
    summary.append(dict(statistic=name, observed=value, null_mean=x.mean(), null_median=np.median(x), null_max=x.max(),
                        empirical_fdr=min(1, x.mean() / value) if value else np.nan,
                        p=(1 + int((x >= value).sum())) / (len(x) + 1), n_permutations=len(x)))
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "summary.csv", index=False)
print(summary.round(4).to_string(index=False))
print("null macro D MAE: %.3f" % null.macro_d_mae.mean())
